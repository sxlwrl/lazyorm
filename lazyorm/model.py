from __future__ import annotations

import weakref
from typing import Dict, List, Optional

from .fields import AutoField, Field, ForeignKey

registry: Dict[str, type] = {}
_default_db = None


def set_default_database(db):
    global _default_db
    _default_db = db


def get_default_database():
    return _default_db


class Options:
    def __init__(self, model, table: str):
        self.model = model
        self.table = table
        self.fields: List[Field] = []
        self.pk: Optional[Field] = None
        self.foreign_keys: Dict[str, ForeignKey] = {}
        self.reverse_relations: Dict[str, "ReverseRelation"] = {}
        self.db = None

    def add_field(self, field: Field):
        self.fields.append(field)
        if field.primary_key:
            self.pk = field
        if isinstance(field, ForeignKey):
            self.foreign_keys[field.name] = field

    def get_field(self, name: str) -> Field:
        for f in self.fields:
            if f.name == name or (isinstance(f, ForeignKey) and f.attname == name):
                return f
        raise AttributeError(f"{self.model.__name__} has no field '{name}'")

    @property
    def concrete_fields(self):
        return self.fields

    @property
    def columns(self):
        return [f.column for f in self.fields]


class ReverseRelation:
    def __init__(self, name: str, fk: ForeignKey):
        self.name = name
        self.fk = fk

    @property
    def related_model(self):
        return self.fk.model


class ResultGroup:
    __slots__ = ("_refs", "origin", "__weakref__")

    def __init__(self, instances=(), origin=None):
        self._refs = [weakref.ref(i) for i in instances]
        # ключ плану і шлях зв'язку для статистики
        self.origin = origin

    def add(self, inst):
        self._refs.append(weakref.ref(inst))

    def members(self):
        out = []
        for r in self._refs:
            obj = r()
            if obj is not None:
                out.append(obj)
        return out

    def __len__(self):
        return len(self._refs)


class InstanceState:
    __slots__ = ("db", "group", "cache", "deferred", "persisted")

    def __init__(self, db=None):
        self.db = db
        self.group: Optional[ResultGroup] = None
        self.cache: Dict[str, object] = {}
        self.deferred: frozenset = frozenset()
        self.persisted = False


class ForwardRelationDescriptor:
    def __init__(self, fk: ForeignKey):
        self.fk = fk

    def __get__(self, inst, owner):
        if inst is None:
            return self
        name = self.fk.name
        cache = inst._state.cache
        if name in cache:
            return cache[name]
        key = inst.__dict__.get(self.fk.attname)
        if key is None:
            return None
        db = inst._state.db or self.fk.target._meta.db or _default_db
        from . import loader
        if db.auto_batch and inst._state.group is not None:
            loader.batch_load_forward(db, inst._state.group.members(), self.fk,
                                      origin=inst._state.group.origin)
            if name in cache:
                return cache[name]
        imap = db.identity_map
        if imap is not None:            # режим з картою ідентичності
            obj = imap.get((self.fk.target, key))
            if obj is not None:
                cache[name] = obj
                return obj
        obj = self.fk.target.objects.using(db).get(**{self.fk.target._meta.pk.name: key})
        cache[name] = obj
        return obj

    def __set__(self, inst, value):
        inst._state.cache[self.fk.name] = value
        pk_name = value._meta.pk.name if value is not None else None
        inst.__dict__[self.fk.attname] = getattr(value, pk_name) if value is not None else None


class ReverseRelationDescriptor:
    def __init__(self, rel: ReverseRelation):
        self.rel = rel

    def __get__(self, inst, owner):
        if inst is None:
            return self
        from .query import RelatedQuerySet
        return RelatedQuerySet.for_instance(inst, self.rel)


class Manager:
    def __get__(self, inst, owner):
        if inst is not None:
            raise AttributeError("Manager is accessible only via model class")
        from .query import QuerySet
        return QuerySet(owner, owner._meta.db or _default_db)


# метаклас
class ModelMeta(type):
    def __new__(mcs, name, bases, attrs):
        if name == "Model" and not bases:
            return super().__new__(mcs, name, bases, attrs)
        fields = {k: v for k, v in list(attrs.items()) if isinstance(v, Field)}
        for k in fields:
            attrs.pop(k)
        table = attrs.pop("__tablename__", None) or name.lower() + "s"
        cls = super().__new__(mcs, name, bases, attrs)
        meta = Options(cls, table)
        cls._meta = meta
        if not any(f.primary_key for f in fields.values()):
            pk = AutoField()
            pk.contribute_to_class(cls, "id")
            meta.add_field(pk)
        for fname, field in fields.items():
            field.contribute_to_class(cls, fname)
            meta.add_field(field)
            if isinstance(field, ForeignKey):
                setattr(cls, fname, ForwardRelationDescriptor(field))
        cls.objects = Manager()
        registry[name] = cls
        mcs._resolve_reverse()
        return cls

    @staticmethod
    def _resolve_reverse():
        for model in list(registry.values()):
            for fk in model._meta.foreign_keys.values():
                try:
                    target = fk.target
                except KeyError:
                    continue
                rname = fk.related_name or model.__name__.lower() + "_set"
                if rname not in target._meta.reverse_relations:
                    rel = ReverseRelation(rname, fk)
                    target._meta.reverse_relations[rname] = rel
                    setattr(target, rname, ReverseRelationDescriptor(rel))


class Model(metaclass=ModelMeta):
    _meta: Options

    def __init__(self, **kwargs):
        self._state = InstanceState()
        for f in self._meta.fields:
            if isinstance(f, ForeignKey):
                if f.name in kwargs:
                    setattr(self, f.name, kwargs.pop(f.name))
                    continue
                self.__dict__[f.attname] = kwargs.pop(f.attname, f.get_default())
            else:
                self.__dict__[f.name] = kwargs.pop(f.name, f.get_default())
        if kwargs:
            raise TypeError(f"Unknown fields for {type(self).__name__}: {sorted(kwargs)}")

    @classmethod
    def _from_row(cls, db, values: dict, deferred=frozenset()):
        inst = cls.__new__(cls)
        state = InstanceState(db)
        state.persisted = True
        state.deferred = deferred
        inst._state = state
        inst.__dict__.update(values)
        return inst

    def __getattr__(self, name):
        # лише для відкладених полів
        state = self.__dict__.get("_state")
        if state is not None and name in state.deferred:
            from . import loader
            loader.load_deferred(self, name)
            return self.__dict__[name]
        raise AttributeError(name)

    @property
    def pk(self):
        return self.__dict__.get(self._meta.pk.name)

    def save(self, db=None):
        db = db or self._state.db or self._meta.db or _default_db
        db.save(self)
        return self

    def delete(self, db=None):
        db = db or self._state.db or self._meta.db or _default_db
        db.delete(self)

    def __eq__(self, other):
        return type(self) is type(other) and self.pk is not None and self.pk == other.pk

    def __hash__(self):
        return hash((type(self).__name__, self.pk))

    def __repr__(self):
        return f"<{type(self).__name__} pk={self.pk}>"
