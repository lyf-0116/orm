import typing

import databases
import sqlalchemy
import typesystem
from sqlalchemy.ext.asyncio import create_async_engine

from orm.exceptions import MultipleMatches, NoMatch
from orm.fields import Date, DateTime, ForeignKey, String, Text

FILTER_OPERATORS = {
    "exact": "__eq__",
    "iexact": "ilike",
    "contains": "like",
    "icontains": "ilike",
    "in": "in_",
    "gt": "__gt__",
    "gte": "__ge__",
    "lt": "__lt__",
    "lte": "__le__",
}


def _update_auto_now_fields(values, fields):
    for key, value in fields.items():
        if isinstance(value, (DateTime, Date)) and value.auto_now:
            values[key] = value.validator.get_default_value()
    return values


class _RelatedNode:
    """
    A node in a resolved relationship path.

    ``table`` is the table (or unique alias) used in the query's FROM
    clause, and ``columns`` are the exact column objects selected for
    the node. Keeping the same column objects for query construction and
    row extraction allows aliased sibling relationships to be read back
    independently.
    """

    def __init__(self, name, model_cls, field, table, parent=None):
        self.name = name
        self.model_cls = model_cls
        self.field = field
        self.table = table
        self.parent = parent
        self.children = {}
        self.columns = list(table.columns)


class _RowNode:
    """
    A scoped view of a join tree used to materialize one result row.
    """

    def __init__(self, model_cls, columns):
        self.model_cls = model_cls
        self.columns = columns
        self.children = {}


class _JoinPlan:
    """
    Resolves ``select_related`` paths into an accumulated join tree.

    Shared path prefixes reuse the same node (and alias), while each
    distinct relationship occurrence -- including sibling paths that
    target the same table -- gets its own unique table alias. The plan
    is the single source of truth for the aliased columns used both by
    filter clauses and by the SELECT expression.
    """

    def __init__(self, model_cls):
        self.model_cls = model_cls
        self.root = _RelatedNode(
            name=None,
            model_cls=model_cls,
            field=None,
            table=model_cls.table,
        )
        self._used_alias_names = {model_cls.table.name}

    def ensure_path(self, path):
        """
        Create (or reuse) the nodes for a ``__``-separated path and
        return the ordered chain of nodes from the root to the leaf.
        """
        parts = path.split("__") if isinstance(path, str) else list(path)
        chain = [self.root]
        node = self.root
        for index, part in enumerate(parts):
            child = node.children.get(part)
            if child is None:
                relationship_fields, _ = ForeignKey.resolve_path(node.model_cls, [part])
                field = relationship_fields[0]
                target_model = field.target
                alias_name = self._unique_alias_name(parts[: index + 1])
                aliased_table = target_model.table.alias(alias_name)
                child = _RelatedNode(
                    name=part,
                    model_cls=target_model,
                    field=field,
                    table=aliased_table,
                    parent=node,
                )
                node.children[part] = child
            node = child
            chain.append(node)
        return chain

    def column_for_path(self, path, field_name):
        """Return the selected column for ``field_name`` on a path leaf."""
        chain = self.ensure_path(path)
        return chain[-1].table.columns[field_name]

    def build_from(self, paths):
        """
        Build the accumulated FROM clause for the given paths and return
        ``(from_clause, ordered_nodes)`` where ``ordered_nodes`` is the
        parent-first list of nodes whose columns should be selected.
        """
        ordered_nodes = [self.root]
        seen_nodes = {id(self.root)}
        for path in paths:
            for node in self.ensure_path(path):
                if id(node) not in seen_nodes:
                    seen_nodes.add(id(node))
                    ordered_nodes.append(node)

        from_clause = ordered_nodes[0].table
        for node in ordered_nodes[1:]:
            parent_column = node.parent.table.columns[node.name]
            target_column = node.table.columns[node.model_cls.pkname]
            on_clause = parent_column == target_column
            from_clause = sqlalchemy.sql.join(
                from_clause, node.table, onclause=on_clause
            )
        return from_clause, ordered_nodes

    def build_row_root(self, paths):
        """Build a path-scoped column tree for ``Model._from_row``."""
        row_root = _RowNode(self.model_cls, self.root.columns)
        for path in paths:
            parts = path.split("__") if isinstance(path, str) else list(path)
            chain = self.ensure_path(parts)
            row_parent = row_root
            for part, plan_node in zip(parts, chain[1:]):
                row_child = row_parent.children.get(part)
                if row_child is None:
                    row_child = _RowNode(plan_node.model_cls, plan_node.columns)
                    row_parent.children[part] = row_child
                row_parent = row_child
        return row_root

    def _unique_alias_name(self, path_parts):
        base_name = "_".join(path_parts)
        alias_name = base_name
        suffix = 2
        while alias_name in self._used_alias_names:
            alias_name = f"{base_name}_{suffix}"
            suffix += 1
        self._used_alias_names.add(alias_name)
        return alias_name


class ModelRegistry:
    def __init__(self, database: databases.Database) -> None:
        self.database = database
        self.models = {}
        self._metadata = sqlalchemy.MetaData()

    @property
    def metadata(self):
        for model_cls in self.models.values():
            model_cls.build_table()
        return self._metadata

    async def create_all(self):
        url = self._get_database_url()
        engine = create_async_engine(url)

        async with self.database:
            async with engine.begin() as conn:
                await conn.run_sync(self.metadata.create_all)

        await engine.dispose()

    async def drop_all(self):
        url = self._get_database_url()
        engine = create_async_engine(url)

        async with self.database:
            async with engine.begin() as conn:
                await conn.run_sync(self.metadata.drop_all)

        await engine.dispose()

    def _get_database_url(self) -> str:
        url = self.database.url
        if not url.driver:
            if url.dialect == "postgresql":
                url = url.replace(driver="asyncpg")
            elif url.dialect == "mysql":
                url = url.replace(driver="aiomysql")
            elif url.dialect == "sqlite":
                url = url.replace(driver="aiosqlite")
        return str(url)


class ModelMeta(type):
    def __new__(cls, name, bases, attrs):
        model_class = super().__new__(cls, name, bases, attrs)

        if "registry" in attrs:
            model_class.database = attrs["registry"].database
            attrs["registry"].models[name] = model_class

            if "tablename" not in attrs:
                setattr(model_class, "tablename", name.lower())

        for name, field in attrs.get("fields", {}).items():
            setattr(field, "registry", attrs.get("registry"))
            if field.primary_key:
                model_class.pkname = name

        return model_class

    @property
    def table(cls):
        if not hasattr(cls, "_table"):
            cls._table = cls.build_table()
        return cls._table

    @property
    def columns(cls) -> sqlalchemy.sql.ColumnCollection:
        return cls._table.columns


class QuerySet:
    ESCAPE_CHARACTERS = ["%", "_"]

    def __init__(
        self,
        model_cls=None,
        filter_clauses=None,
        select_related=None,
        limit_count=None,
        offset=None,
        order_by=None,
        join_plan=None,
    ):
        self.model_cls = model_cls
        self.filter_clauses = [] if filter_clauses is None else list(filter_clauses)
        self._select_related = [] if select_related is None else list(select_related)
        self.limit_count = limit_count
        self.query_offset = offset
        self._order_by = [] if order_by is None else list(order_by)
        self._join_plan = join_plan

    def __get__(self, instance, owner):
        return self.__class__(model_cls=owner)

    @property
    def database(self):
        return self.model_cls.registry.database

    @property
    def table(self) -> sqlalchemy.Table:
        return self.model_cls.table

    @property
    def schema(self):
        fields = {key: field.validator for key, field in self.model_cls.fields.items()}
        return typesystem.Schema(fields=fields)

    @property
    def pkname(self):
        return self.model_cls.pkname

    def _get_join_plan(self):
        if self._join_plan is not None:
            return self._join_plan
        return _JoinPlan(self.model_cls)

    def _build_query(self):
        plan = self._get_join_plan()
        paths = [item.split("__") for item in self._select_related]
        select_from, related_nodes = plan.build_from(paths)

        select_columns = []
        for node in related_nodes:
            select_columns.extend(node.columns)

        expr = sqlalchemy.sql.select(*select_columns)
        expr = expr.select_from(select_from)

        if self.filter_clauses:
            if len(self.filter_clauses) == 1:
                clause = self.filter_clauses[0]
            else:
                clause = sqlalchemy.sql.and_(*self.filter_clauses)
            expr = expr.where(clause)

        if self._order_by:
            order_by = list(map(self._prepare_order_by, self._order_by))
            expr = expr.order_by(*order_by)

        if self.limit_count:
            expr = expr.limit(self.limit_count)

        if self.query_offset:
            expr = expr.offset(self.query_offset)

        return expr, plan

    def _build_select_expression(self):
        expr, _ = self._build_query()
        return expr

    def filter(
        self,
        clause: typing.Optional[sqlalchemy.sql.expression.BinaryExpression] = None,
        **kwargs: typing.Any,
    ):
        if clause is not None:
            return self.__class__(
                model_cls=self.model_cls,
                filter_clauses=[*self.filter_clauses, clause],
                select_related=self._select_related,
                limit_count=self.limit_count,
                offset=self.query_offset,
                order_by=self._order_by,
                join_plan=self._join_plan,
            )
        else:
            return self._filter_query(**kwargs)

    def exclude(
        self,
        clause: typing.Optional[sqlalchemy.sql.expression.BinaryExpression] = None,
        **kwargs: typing.Any,
    ):
        if clause is not None:
            return self.__class__(
                model_cls=self.model_cls,
                filter_clauses=[*self.filter_clauses, clause],
                select_related=self._select_related,
                limit_count=self.limit_count,
                offset=self.query_offset,
                order_by=self._order_by,
                join_plan=self._join_plan,
            )
        else:
            return self._filter_query(_exclude=True, **kwargs)

    def _filter_query(self, _exclude: bool = False, **kwargs):
        clauses = []
        # Always work on a private copy so deriving a queryset never mutates
        # the clause list shared with the queryset it was derived from.
        filter_clauses = list(self.filter_clauses)
        select_related = list(self._select_related)
        plan = (
            self._join_plan
            if self._join_plan is not None
            else _JoinPlan(self.model_cls)
        )

        if kwargs.get("pk"):
            pk_name = self.model_cls.pkname
            kwargs[pk_name] = kwargs.pop("pk")

        for key, value in kwargs.items():
            if "__" in key:
                parts = key.split("__")

                # Determine if we should treat the final part as a
                # filter operator or as a related field.
                if parts[-1] in FILTER_OPERATORS:
                    op = parts[-1]
                    field_name = parts[-2]
                    related_parts = parts[:-2]
                else:
                    op = "exact"
                    field_name = parts[-1]
                    related_parts = parts[:-1]

                if related_parts:
                    # Add any implied select_related
                    related_str = "__".join(related_parts)
                    if related_str not in select_related:
                        select_related.append(related_str)

                    # Resolve the column through the join plan so the clause
                    # references the same aliased table as the SELECT.
                    column = plan.column_for_path(related_parts, field_name)
                else:
                    column = self.table.columns[field_name]

            else:
                op = "exact"
                column = self.table.columns[key]

            # Map the operation code onto SQLAlchemy's ColumnElement
            # https://docs.sqlalchemy.org/en/latest/core/sqlelement.html#sqlalchemy.sql.expression.ColumnElement
            op_attr = FILTER_OPERATORS[op]
            has_escaped_character = False

            if op in ["contains", "icontains"]:
                has_escaped_character = any(
                    c for c in self.ESCAPE_CHARACTERS if c in value
                )
                if has_escaped_character:
                    # enable escape modifier
                    for char in self.ESCAPE_CHARACTERS:
                        value = value.replace(char, f"\\{char}")
                value = f"%{value}%"

            if isinstance(value, Model):
                value = value.pk

            clause = getattr(column, op_attr)(value)
            clause.modifiers["escape"] = "\\" if has_escaped_character else None

            clauses.append(clause)

        if _exclude:
            filter_clauses.append(sqlalchemy.not_(sqlalchemy.sql.and_(*clauses)))
        else:
            filter_clauses += clauses

        return self.__class__(
            model_cls=self.model_cls,
            filter_clauses=filter_clauses,
            select_related=select_related,
            limit_count=self.limit_count,
            offset=self.query_offset,
            order_by=self._order_by,
            join_plan=plan,
        )

    def search(self, term: typing.Any):
        if not term:
            return self

        filter_clauses = list(self.filter_clauses)
        value = f"%{term}%"

        # has_escaped_character = any(c for c in self.ESCAPE_CHARACTERS if c in term)
        # if has_escaped_character:
        #     # enable escape modifier
        #     for char in self.ESCAPE_CHARACTERS:
        #         term = term.replace(char, f'\\{char}')
        #     term = f"%{value}%"
        #
        # clause.modifiers['escape'] = '\\' if has_escaped_character else None

        search_fields = [
            name
            for name, field in self.model_cls.fields.items()
            if isinstance(field, (String, Text))
        ]
        search_clauses = [
            self.table.columns[name].ilike(value) for name in search_fields
        ]

        if len(search_clauses) > 1:
            filter_clauses.append(sqlalchemy.sql.or_(*search_clauses))
        else:
            filter_clauses.extend(search_clauses)

        return self.__class__(
            model_cls=self.model_cls,
            filter_clauses=filter_clauses,
            select_related=self._select_related,
            limit_count=self.limit_count,
            offset=self.query_offset,
            order_by=self._order_by,
            join_plan=self._join_plan,
        )

    def order_by(self, *order_by):
        return self.__class__(
            model_cls=self.model_cls,
            filter_clauses=self.filter_clauses,
            select_related=self._select_related,
            limit_count=self.limit_count,
            offset=self.query_offset,
            order_by=order_by,
            join_plan=self._join_plan,
        )

    def select_related(self, related):
        if not isinstance(related, (list, tuple)):
            related = [related]

        related = list(self._select_related) + related
        return self.__class__(
            model_cls=self.model_cls,
            filter_clauses=self.filter_clauses,
            select_related=related,
            limit_count=self.limit_count,
            offset=self.query_offset,
            order_by=self._order_by,
            join_plan=self._join_plan,
        )

    async def exists(self) -> bool:
        expr = self._build_select_expression()
        expr = sqlalchemy.exists(expr).select()
        return await self.database.fetch_val(expr)

    def limit(self, limit_count: int):
        return self.__class__(
            model_cls=self.model_cls,
            filter_clauses=self.filter_clauses,
            select_related=self._select_related,
            limit_count=limit_count,
            offset=self.query_offset,
            order_by=self._order_by,
            join_plan=self._join_plan,
        )

    def offset(self, offset: int):
        return self.__class__(
            model_cls=self.model_cls,
            filter_clauses=self.filter_clauses,
            select_related=self._select_related,
            limit_count=self.limit_count,
            offset=offset,
            order_by=self._order_by,
            join_plan=self._join_plan,
        )

    async def count(self) -> int:
        expr = self._build_select_expression().alias("subquery_for_count")
        expr = sqlalchemy.func.count().select().select_from(expr)
        return await self.database.fetch_val(expr)

    async def all(self, **kwargs):
        if kwargs:
            return await self.filter(**kwargs).all()

        expr, plan = self._build_query()
        row_node = (
            plan.build_row_root(self._select_related) if self._select_related else None
        )
        rows = await self.database.fetch_all(expr)
        return [
            self.model_cls._from_row(
                row,
                select_related=self._select_related,
                row_node=row_node,
            )
            for row in rows
        ]

    async def get(self, **kwargs):
        if kwargs:
            return await self.filter(**kwargs).get()

        expr, plan = self._build_query()
        expr = expr.limit(2)
        row_node = (
            plan.build_row_root(self._select_related) if self._select_related else None
        )
        rows = await self.database.fetch_all(expr)

        if not rows:
            raise NoMatch()
        if len(rows) > 1:
            raise MultipleMatches()
        return self.model_cls._from_row(
            rows[0],
            select_related=self._select_related,
            row_node=row_node,
        )

    async def first(self, **kwargs):
        if kwargs:
            return await self.filter(**kwargs).first()

        rows = await self.limit(1).all()
        if rows:
            return rows[0]

    def _validate_kwargs(self, **kwargs):
        fields = self.model_cls.fields
        validator = typesystem.Schema(
            fields={key: value.validator for key, value in fields.items()}
        )
        kwargs = validator.validate(kwargs)
        for key, value in fields.items():
            if value.validator.read_only and value.validator.has_default():
                kwargs[key] = value.validator.get_default_value()
        return kwargs

    async def create(self, **kwargs):
        kwargs = self._validate_kwargs(**kwargs)
        instance = self.model_cls(**kwargs)
        expr = self.table.insert().values(**kwargs)

        if self.pkname not in kwargs:
            instance.pk = await self.database.execute(expr)
        else:
            await self.database.execute(expr)

        return instance

    async def bulk_create(self, objs: typing.List[typing.Dict]) -> None:
        new_objs = [self._validate_kwargs(**obj) for obj in objs]

        expr = self.table.insert().values(new_objs)
        await self.database.execute(expr)

    async def delete(self) -> None:
        expr = self.table.delete()
        for filter_clause in self.filter_clauses:
            expr = expr.where(filter_clause)

        await self.database.execute(expr)

    async def update(self, **kwargs) -> None:
        fields = {
            key: field.validator
            for key, field in self.model_cls.fields.items()
            if key in kwargs
        }
        validator = typesystem.Schema(fields=fields)
        kwargs = _update_auto_now_fields(
            validator.validate(kwargs), self.model_cls.fields
        )
        expr = self.table.update().values(**kwargs)

        for filter_clause in self.filter_clauses:
            expr = expr.where(filter_clause)

        await self.database.execute(expr)

    async def get_or_create(
        self, defaults: typing.Dict[str, typing.Any], **kwargs
    ) -> typing.Tuple[typing.Any, bool]:
        try:
            instance = await self.get(**kwargs)
            return instance, False
        except NoMatch:
            kwargs.update(defaults)
            instance = await self.create(**kwargs)
            return instance, True

    async def update_or_create(
        self, defaults: typing.Dict[str, typing.Any], **kwargs
    ) -> typing.Tuple[typing.Any, bool]:
        try:
            instance = await self.get(**kwargs)
            await instance.update(**defaults)
            return instance, False
        except NoMatch:
            kwargs.update(defaults)
            instance = await self.create(**kwargs)
            return instance, True

    def _prepare_order_by(self, order_by: str):
        reverse = order_by.startswith("-")
        order_by = order_by.lstrip("-")
        order_col = self.table.columns[order_by]
        return order_col.desc() if reverse else order_col


class Model(metaclass=ModelMeta):
    objects = QuerySet()

    def __init__(self, **kwargs):
        if "pk" in kwargs:
            kwargs[self.pkname] = kwargs.pop("pk")
        for key, value in kwargs.items():
            if key not in self.fields:
                raise ValueError(
                    f"Invalid keyword {key} for class {self.__class__.__name__}"
                )
            setattr(self, key, value)

    @property
    def pk(self):
        return getattr(self, self.pkname)

    @pk.setter
    def pk(self, value):
        setattr(self, self.pkname, value)

    def __repr__(self):
        return f"<{self.__class__.__name__}: {self}>"

    def __str__(self):
        return f"{self.__class__.__name__}({self.pkname}={self.pk})"

    @classmethod
    def build_table(cls):
        tablename = cls.tablename
        metadata = cls.registry._metadata
        columns = []
        for name, field in cls.fields.items():
            columns.append(field.get_column(name))
        return sqlalchemy.Table(tablename, metadata, *columns, extend_existing=True)

    @property
    def table(self) -> sqlalchemy.Table:
        return self.__class__.table

    async def update(self, **kwargs):
        fields = {
            key: field.validator for key, field in self.fields.items() if key in kwargs
        }
        validator = typesystem.Schema(fields=fields)
        kwargs = _update_auto_now_fields(validator.validate(kwargs), self.fields)
        pk_column = getattr(self.table.c, self.pkname)
        expr = self.table.update().values(**kwargs).where(pk_column == self.pk)
        await self.database.execute(expr)

        # Update the model instance.
        for key, value in kwargs.items():
            setattr(self, key, value)

    async def delete(self) -> None:
        pk_column = getattr(self.table.c, self.pkname)
        expr = self.table.delete().where(pk_column == self.pk)

        await self.database.execute(expr)

    async def load(self):
        # Build the select expression.
        pk_column = getattr(self.table.c, self.pkname)
        expr = self.table.select().where(pk_column == self.pk)

        # Perform the fetch.
        row = await self.database.fetch_one(expr)

        # Update the instance.
        for key, value in dict(row._mapping).items():
            setattr(self, key, value)

    @classmethod
    def _from_row(cls, row, select_related=None, row_node=None):
        """
        Instantiate a model instance, given a database row.

        When ``row_node`` is provided it carries the exact (possibly
        aliased) column objects selected for each relationship level, so
        values are located by column object rather than by column name.
        """
        if select_related is None:
            select_related = []
        item = {}

        # Instantiate any child instances first.
        if row_node is not None:
            for related_name, child_node in row_node.children.items():
                item[related_name] = child_node.model_cls._from_row(
                    row, row_node=child_node
                )
            columns = row_node.columns
        else:
            for related in select_related:
                if "__" in related:
                    first_part, remainder = related.split("__", 1)
                    relationship_fields, _ = ForeignKey.resolve_path(cls, [first_part])
                    field = relationship_fields[0]
                    item[first_part] = field.target._from_row(
                        row, select_related=[remainder]
                    )
                else:
                    relationship_fields, target_model = ForeignKey.resolve_path(
                        cls, [related]
                    )
                    item[related] = target_model._from_row(row)

            # Pull out the regular column values.
            columns = cls.table.columns

        for column in columns:
            if column.name not in item:
                item[column.name] = row[column]

        return cls(**item)

    def __setattr__(self, key, value):
        if key in self.fields:
            # Setting a relationship to a raw pk value should set a
            # fully-fledged relationship instance, with just the pk loaded.
            value = self.fields[key].expand_relationship(value)
        super().__setattr__(key, value)

    def __eq__(self, other):
        if self.__class__ != other.__class__:
            return False
        for key in self.fields.keys():
            if getattr(self, key, None) != getattr(other, key, None):
                return False
        return True
