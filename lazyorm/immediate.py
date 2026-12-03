from __future__ import annotations

from .expressions import F, Q, split_lookup


def _get_path(obj, parts):
    for p in parts:
        if p == "pk":
            p = obj._meta.pk.name
        obj = getattr(obj, p)
        if obj is None:
            return None
    return obj


def _match(obj, key, value) -> bool:
    parts, op = split_lookup(key)
    v = _get_path(obj, parts)
    if hasattr(v, "_meta"):
        v = v.pk
    if isinstance(value, F):
        value = _get_path(obj, value.path.split("__"))
    if hasattr(value, "_meta"):
        value = value.pk
    if op == "isnull":
        return (v is None) == bool(value)
    if op in ("in", "notin"):
        vals = {x.pk if hasattr(x, "_meta") else x for x in value}
        return (v in vals) == (op == "in")
    if v is None:
        return op == "exact" and value is None
    if op == "exact":
        return v == value
    if op == "ne":
        return v != value
    if op == "gt":
        return v > value
    if op == "gte":
        return v >= value
    if op == "lt":
        return v < value
    if op == "lte":
        return v <= value
    if op == "between":
        return value[0] <= v <= value[1]
    if op == "contains":
        return str(value) in str(v)
    if op == "icontains":
        return str(value).lower() in str(v).lower()
    if op == "startswith":
        return str(v).startswith(str(value))
    if op == "endswith":
        return str(v).endswith(str(value))
    raise ValueError(op)


def _eval_q(obj, q: Q) -> bool:
    results = []
    for child in q.children:
        results.append(_eval_q(obj, child) if isinstance(child, Q) else _match(obj, *child))
    res = all(results) if q.connector == Q.AND else any(results)
    return not res if q.negated else res


class ImmediateQuerySet:
    def __init__(self, model, db, items=None):
        self.model, self.db = model, db
        self._items = items

    def _load(self, q: Q = None):
        from .query import QuerySet
        qs = QuerySet(self.model, self.db)
        if q is not None:
            qs = qs.filter(q)
        return list(qs)                 # запит виконується негайно

    def _materialized(self):
        return self._items if self._items is not None else self._load()

    def all(self):
        return ImmediateQuerySet(self.model, self.db, self._materialized())

    def filter(self, *args, **kwargs):
        q = Q(*args, **kwargs)
        if self._items is None:
            return ImmediateQuerySet(self.model, self.db, self._load(q))
        return ImmediateQuerySet(self.model, self.db, [o for o in self._items if _eval_q(o, q)])

    def exclude(self, *args, **kwargs):
        q = ~Q(*args, **kwargs)
        if self._items is None:
            return ImmediateQuerySet(self.model, self.db, self._load(q))
        return ImmediateQuerySet(self.model, self.db, [o for o in self._items if _eval_q(o, q)])

    def order_by(self, *fields):
        items = list(self._materialized())
        for spec in reversed(fields):
            desc = spec.startswith("-")
            parts = spec.lstrip("-").split("__")
            items.sort(key=lambda o: (_get_path(o, parts) is None, _get_path(o, parts)), reverse=desc)
        return ImmediateQuerySet(self.model, self.db, items)

    def __getitem__(self, k):
        items = self._materialized()
        if isinstance(k, slice):
            return ImmediateQuerySet(self.model, self.db, items[k])
        return items[k]

    def count(self) -> int:
        return len(self._materialized())

    def exists(self) -> bool:
        return bool(self._materialized())

    def first(self):
        items = self._materialized()
        return items[0] if items else None

    def __iter__(self):
        return iter(self._materialized())

    def __len__(self):
        return len(self._materialized())
