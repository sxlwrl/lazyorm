from __future__ import annotations

from typing import Any, Optional


class Field:
    sql_type = "TEXT"
    python_type: type = object

    def __init__(self, *, primary_key: bool = False, null: bool = False,
                 default: Any = None, unique: bool = False, index: bool = False,
                 column: Optional[str] = None):
        self.primary_key = primary_key
        self.null = null
        self.default = default
        self.unique = unique
        self.index = index
        self._column = column
        self.name: str = ""
        self.model = None

    # викликає метаклас
    def contribute_to_class(self, model, name: str):
        self.name = name
        self.model = model

    @property
    def column(self) -> str:
        return self._column or self.name

    def to_db(self, value):
        return value

    def from_db(self, value):
        return value

    def get_default(self):
        return self.default() if callable(self.default) else self.default

    def ddl(self, dialect) -> str:
        parts = [dialect.quote(self.column), dialect.type_for(self)]
        if self.primary_key:
            parts.append(dialect.primary_key_clause())
        elif not self.null:
            parts.append("NOT NULL")
        if self.unique and not self.primary_key:
            parts.append("UNIQUE")
        return " ".join(parts)

    def __repr__(self):
        owner = self.model.__name__ if self.model else "?"
        return f"<{type(self).__name__} {owner}.{self.name}>"


class IntegerField(Field):
    sql_type = "INTEGER"
    python_type = int


class AutoField(IntegerField):
    def __init__(self, **kw):
        kw.setdefault("primary_key", True)
        super().__init__(**kw)


class FloatField(Field):
    sql_type = "REAL"
    python_type = float


class TextField(Field):
    sql_type = "TEXT"
    python_type = str


class BooleanField(Field):
    sql_type = "INTEGER"
    python_type = bool

    def to_db(self, value):
        return None if value is None else int(bool(value))

    def from_db(self, value):
        return None if value is None else bool(value)


class ForeignKey(Field):
    sql_type = "INTEGER"
    python_type = int

    def __init__(self, to, *, related_name: Optional[str] = None,
                 on_delete: str = "CASCADE", **kw):
        kw.setdefault("index", True)
        super().__init__(**kw)
        self._to = to
        self.related_name = related_name
        self.on_delete = on_delete

    @property
    def column(self) -> str:
        return self._column or f"{self.name}_id"

    @property
    def attname(self) -> str:
        return f"{self.name}_id"

    @property
    def target(self):
        from .model import registry
        if isinstance(self._to, str):
            return registry[self._to]
        return self._to

    def ddl(self, dialect) -> str:
        base = super().ddl(dialect)
        tgt = self.target
        return (f"{base} REFERENCES {dialect.quote(tgt._meta.table)}"
                f"({dialect.quote(tgt._meta.pk.column)}) ON DELETE {self.on_delete}")
