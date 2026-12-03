from __future__ import annotations

from typing import Dict, Iterable, Optional

from ..database import Database
from ..fields import BooleanField, Field, FloatField, ForeignKey, IntegerField, TextField
from ..model import Model, registry

DIALECT_MAP = {"sqlite": "sqlite", "postgresql": "postgresql", "mysql": "mysql", "mariadb": "mysql"}


def _field_class(column) -> type:
    try:
        py = column.type.python_type
    except (NotImplementedError, AttributeError):
        return TextField
    if py is bool:
        return BooleanField
    if py is int:
        return IntegerField
    if py is float or getattr(py, "__name__", "") == "Decimal":
        return FloatField
    return TextField


class SQLAlchemyAdapter:
    def __init__(self, source, *, suffix: str = ""):
        self.suffix = suffix
        self.sa_classes = self._collect(source)
        self.models: Dict[type, type] = {}
        self._names = {cls: self._unique_name(cls.__name__) for cls in self.sa_classes}
        for cls in self.sa_classes:
            self._build(cls)

    @staticmethod
    def _collect(source) -> list:
        if isinstance(source, (list, tuple, set)):
            return list(source)
        reg = getattr(source, "registry", None)             # DeclarativeBase
        if reg is not None and hasattr(reg, "mappers"):
            return [m.class_ for m in reg.mappers]
        raise TypeError("Очікується декларативна база SQLAlchemy або список класів")

    def _unique_name(self, base: str) -> str:
        name = base + self.suffix
        i = 1
        while name in registry and getattr(registry[name], "_sa_source", None) is None:
            name = f"{base}{self.suffix}_{i}"
            i += 1
        return name

    def _relationships(self, cls):
        from sqlalchemy import inspect
        from sqlalchemy.orm import interfaces
        many_to_one, one_to_many = {}, {}
        for rel in inspect(cls).relationships:
            if rel.direction is interfaces.MANYTOONE:
                cols = list(rel.local_columns)
                if len(cols) == 1:
                    many_to_one[cols[0].name] = rel
            elif rel.direction is interfaces.ONETOMANY:
                remote = list(rel.remote_side)
                if len(remote) == 1:
                    one_to_many[(rel.mapper.class_, remote[0].name)] = rel.key
        return many_to_one, one_to_many

    def _build(self, cls):
        table = cls.__table__
        many_to_one, _ = self._relationships(cls)
        attrs = {"__tablename__": table.name}
        by_table = {c.__table__.name: c for c in self.sa_classes}
        for col in table.columns:
            fks = list(col.foreign_keys)
            if fks and fks[0].column.table.name in by_table:
                target_cls = by_table[fks[0].column.table.name]
                rel = many_to_one.get(col.name)
                name = rel.key if rel is not None else (col.name[:-3] if col.name.endswith("_id") else col.name + "_ref")
                related = self._reverse_name(target_cls, cls, col.name)
                attrs[name] = ForeignKey(self._names[target_cls], related_name=related,
                                         null=bool(col.nullable), column=col.name)
            else:
                fcls = _field_class(col)
                attrs[col.key] = fcls(primary_key=bool(col.primary_key), null=bool(col.nullable),
                                      column=col.name)
        model = type(self._names[cls], (Model,), attrs)
        model._sa_source = cls
        self.models[cls] = model
        return model

    def _reverse_name(self, target_cls, child_cls, fk_column: str) -> Optional[str]:
        _, one_to_many = self._relationships(target_cls)
        return one_to_many.get((child_cls, fk_column))

    def model(self, sa_class) -> type:
        return self.models[sa_class]

    def __getitem__(self, sa_class):
        return self.models[sa_class]

    def database(self, engine, **kwargs) -> Database:
        dialect = DIALECT_MAP.get(engine.dialect.name)
        if dialect is None:
            raise ValueError(f"Діалект {engine.dialect.name} не підтримується")
        raw = engine.raw_connection()
        conn = getattr(raw, "driver_connection", None) or getattr(raw, "dbapi_connection", raw)
        db = Database(dialect=dialect, connection=conn, **kwargs)
        db._sa_raw = raw              # з'єднання пулу живе разом з підключенням
        return db.bind(*self.models.values())


def to_lazyorm(sa_classes: Iterable[type]) -> Dict[type, type]:
    return SQLAlchemyAdapter(list(sa_classes)).models
