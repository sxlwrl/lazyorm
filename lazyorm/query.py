from __future__ import annotations

from typing import Dict, Iterator, List, Optional, Tuple

from . import ast as A
from . import loader
from . import optimizer
from .expressions import F, Q, split_lookup
from .fields import Field, ForeignKey

PARAM_CHUNK = 500  # ліміт параметрів в одному IN


class Agg:
    func = ""

    def __init__(self, path: Optional[str] = None):
        self.path = path


class Count(Agg):
    func = "COUNT"


class Sum(Agg):
    func = "SUM"


class Avg(Agg):
    func = "AVG"


class Min(Agg):
    func = "MIN"


class Max(Agg):
    func = "MAX"


LIKE_OPS = ("contains", "icontains", "startswith", "endswith")


def _key_of(v):
    return v.pk if hasattr(v, "_meta") else v


def lookup_params(field, op: str, value) -> list:
    conv = field.to_db
    if op == "isnull":
        return []
    if op in ("in", "notin"):
        return [conv(_key_of(v)) for v in value]
    if op == "between":
        lo, hi = value
        return [conv(lo), conv(hi)]
    if op in LIKE_OPS:
        v = str(value)
        return [{"contains": f"%{v}%", "icontains": f"%{v.lower()}%",
                 "startswith": f"{v}%", "endswith": f"%{v}"}[op]]
    if value is None or isinstance(value, F):
        return []
    return [conv(_key_of(value))]


def _value_kind(v):
    if v is None:
        return "N"
    if isinstance(v, F):
        return ("F", v.path)
    if isinstance(v, (list, tuple, set, frozenset)):
        return ("L", len(v))
    return "V"


def _q_signature(q: Q):
    items = []
    for child in q.children:
        if isinstance(child, Q):
            items.append(_q_signature(child))
        else:
            key, value = child
            kind = bool(value) if key.endswith("__isnull") else _value_kind(value)
            items.append((key, kind))
    return (q.connector, q.negated, tuple(items))


def op_signature(op):
    kind, arg = op
    if kind == "filter":
        return (kind, _q_signature(arg))
    return op


_FIELD_CACHE: Dict[tuple, object] = {}


def field_for_path(model, key: str):
    ck = (model, key)
    hit = _FIELD_CACHE.get(ck)
    if hit is not None:
        return hit
    parts, op = split_lookup(key)
    m = model
    field = None
    for i, part in enumerate(parts):
        meta = m._meta
        if part == "pk":
            part = meta.pk.name
        last = i == len(parts) - 1
        if last:
            field = meta.get_field(part)
        elif part in meta.foreign_keys:
            m = meta.foreign_keys[part].target
        else:
            m = meta.reverse_relations[part].related_model
    if field is None or (not last):
        field = m._meta.pk
    _FIELD_CACHE[ck] = (field, op)
    return field, op


class Plan:
    __slots__ = ("sql", "layouts", "mode", "mode_args", "prefetch", "names", "empty", "nparams",
                 "auto")

    def __init__(self, sql, layouts, mode, mode_args, prefetch, names, empty, nparams, auto=()):
        self.sql, self.layouts, self.mode, self.mode_args = sql, layouts, mode, mode_args
        self.prefetch, self.names, self.empty, self.nparams = prefetch, names, empty, nparams
        self.auto = auto      # шляхи, приєднані за моделлю вартості


# побудовник AST
class RowLayout:
    __slots__ = ("path", "model", "attrs", "converters", "start", "pk_index", "fk",
                 "parent", "deferred", "has_converters")

    def __init__(self, path, model, attrs, converters, start, pk_index, fk=None, parent=None):
        self.path, self.model, self.attrs = path, model, attrs
        self.converters, self.start, self.pk_index = converters, start, pk_index
        self.fk, self.parent = fk, parent
        self.has_converters = any(c is not None for c in converters)
        # відкладені поля спільні для шару
        loaded = set(attrs)
        self.deferred = frozenset(
            (f.attname if isinstance(f, ForeignKey) else f.name) for f in model._meta.fields
            if (f.attname if isinstance(f, ForeignKey) else f.name) not in loaded)


class QueryBuilder:
    def __init__(self, model):
        self.model = model
        self.alias_counter = 0
        self.root_alias = "t0"
        self.joins: Dict[str, A.Join] = {}            # шлях -> з'єднання
        self.join_models: Dict[str, type] = {"": model}
        self.distinct = False

    def _new_alias(self) -> str:
        self.alias_counter += 1
        return f"t{self.alias_counter}"

    def alias_for(self, path: str) -> str:
        return self.root_alias if path == "" else self.joins[path].alias

    def ensure_join(self, parent_path: str, rel_name: str, kind: str) -> Tuple[str, type]:
        parent_model = self.join_models[parent_path]
        path = f"{parent_path}__{rel_name}" if parent_path else rel_name
        meta = parent_model._meta
        if path in self.joins:
            j = self.joins[path]
            if kind == "INNER" and j.kind == "LEFT":   # фільтр посилює з'єднання
                self.joins[path] = A.Join("INNER", j.table, j.alias, j.on, j.path)
            return path, self.join_models[path]
        parent_alias = self.alias_for(parent_path)
        alias = self._new_alias()
        if rel_name in meta.foreign_keys:
            fk = meta.foreign_keys[rel_name]
            target = fk.target
            on = A.Comparison("=", A.Column(parent_alias, fk.column),
                              A.Column(alias, target._meta.pk.column))
        elif rel_name in meta.reverse_relations:
            rel = meta.reverse_relations[rel_name]
            target = rel.related_model
            on = A.Comparison("=", A.Column(alias, rel.fk.column),
                              A.Column(parent_alias, meta.pk.column))
            kind = "INNER"
            self.distinct = True       # «один-до-багатьох» розмножує рядки
        else:
            raise AttributeError(f"{parent_model.__name__} has no relation '{rel_name}'")
        self.joins[path] = A.Join(kind, target._meta.table, alias, on, path)
        self.join_models[path] = target
        return path, target

    def resolve_column(self, parts: List[str], kind: str = "INNER"):
        path, model = "", self.model
        for i, part in enumerate(parts):
            meta = model._meta
            last = i == len(parts) - 1
            if part == "pk":
                part = meta.pk.name
            if last:
                field = meta.get_field(part)
                return A.Column(self.alias_for(path), field.column), field
            path, model = self.ensure_join(path, part, kind)
        # зв'язок без поля: порівняння за первинним ключем
        field = model._meta.pk
        return A.Column(self.alias_for(path), field.column), field

    def _value(self, value):
        if isinstance(value, F):
            col, _ = self.resolve_column(value.path.split("__"))
            return col
        if hasattr(value, "_meta"):      # екземпляр моделі -> його ключ
            value = value.pk
        return A.Param(value)

    def lookup(self, key: str, value) -> A.Node:
        parts, op = split_lookup(key)
        col, field = self.resolve_column(parts)
        params = tuple(A.Param(v) for v in lookup_params(field, op, value))
        if op == "isnull":
            return A.IsNull(col, negated=not value)
        if op in ("in", "notin"):
            return A.In(col, params, negated=(op == "notin"))
        if op == "between":
            return A.Between(col, params[0], params[1])
        if op in LIKE_OPS:
            left = A.Func("LOWER", (col,)) if op == "icontains" else col
            return A.Comparison("LIKE", left, params[0])
        sql_op = {"exact": "=", "ne": "<>", "gt": ">", "gte": ">=", "lt": "<", "lte": "<="}[op]
        if value is None and op in ("exact", "ne"):
            return A.IsNull(col, negated=(op == "ne"))
        right = self._value(value) if isinstance(value, F) else params[0]
        return A.Comparison(sql_op, col, right)

    def q_to_node(self, q: Q) -> A.Node:
        items = []
        for child in q.children:
            if isinstance(child, Q):
                items.append(self.q_to_node(child))
            else:
                items.append(self.lookup(*child))
        node = A.And(tuple(items)) if q.connector == Q.AND else A.Or(tuple(items))
        return A.Not(node) if q.negated else node

    def order_item(self, spec: str) -> A.OrderBy:
        desc = spec.startswith("-")
        col, _ = self.resolve_column(spec.lstrip("-").split("__"), kind="LEFT")
        return A.OrderBy(col, desc)


# QuerySet
class QuerySet:
    def __init__(self, model, db, ops: Tuple = ()):
        self.model = model
        self.db = db
        self._ops: Tuple = ops
        self._result_cache: Optional[list] = None
        self._compiled = None   # (Select, layouts, values_fields)

    # накопичення операцій
    def _chain(self, op) -> "QuerySet":
        return QuerySet(self.model, self.db, self._ops + (op,))

    def immediate(self):
        from .immediate import ImmediateQuerySet
        return ImmediateQuerySet(self.model, self.db)

    def using(self, db) -> "QuerySet":
        return QuerySet(self.model, db, self._ops)

    def all(self) -> "QuerySet":
        return self._chain(("noop", None))

    def filter(self, *args, **kwargs) -> "QuerySet":
        return self._chain(("filter", Q(*args, **kwargs)))

    def exclude(self, *args, **kwargs) -> "QuerySet":
        return self._chain(("filter", ~Q(*args, **kwargs)))

    def order_by(self, *fields) -> "QuerySet":
        return self._chain(("order_by", fields))

    def select_related(self, *paths) -> "QuerySet":
        return self._chain(("select_related", paths))

    def prefetch_related(self, *paths) -> "QuerySet":
        return self._chain(("prefetch", paths))

    def only(self, *fields) -> "QuerySet":
        return self._chain(("only", fields))

    def distinct(self) -> "QuerySet":
        return self._chain(("distinct", True))

    def values(self, *fields) -> "QuerySet":
        return self._chain(("values", fields))

    def values_list(self, *fields, flat: bool = False) -> "QuerySet":
        return self._chain(("values_list", (fields, flat)))

    def __getitem__(self, k):
        if self._result_cache is not None:
            return self._result_cache[k]
        if isinstance(k, slice):
            if (k.start or 0) < 0 or (k.stop is not None and k.stop < 0) or k.step not in (None, 1):
                return list(self)[k]
            return self._chain(("slice", (k.start or 0, k.stop)))
        if k < 0:
            return list(self)[k]
        rows = list(self._chain(("slice", (k, k + 1))))
        if not rows:
            raise IndexError("QuerySet index out of range")
        return rows[0]

    # побудова запиту
    def _build(self):
        if self._compiled is not None:
            return self._compiled
        b = QueryBuilder(self.model)
        where: List[A.Node] = []
        order: Tuple[A.OrderBy, ...] = ()
        limit = offset = None
        only_fields = None
        related_paths: List[str] = []
        prefetch: List[str] = []
        mode, mode_args = "models", None
        for kind, arg in self._ops:
            if kind == "filter":
                where.append(b.q_to_node(arg))
            elif kind == "order_by":
                order = tuple(b.order_item(s) for s in arg)
            elif kind == "select_related":
                related_paths += list(arg)
            elif kind == "prefetch":
                prefetch += list(arg)
            elif kind == "only":
                only_fields = set(arg)
            elif kind == "distinct":
                b.distinct = True
            elif kind in ("values", "values_list"):
                mode, mode_args = kind, arg
            elif kind == "slice":
                start, stop = arg
                offset = (offset or 0) + start
                if stop is not None:
                    new_lim = stop - start
                    limit = new_lim if limit is None else min(limit, new_lim)
                elif limit is not None:
                    limit = max(limit - start, 0)
        columns, layouts = [], []
        if mode == "models":
            columns, layouts = self._model_columns(b, only_fields, related_paths)
        else:
            fields = mode_args[0] if mode == "values_list" else mode_args
            if not fields:
                fields = tuple(f.attname if isinstance(f, ForeignKey) else f.name
                               for f in self.model._meta.fields)
            for name in fields:
                col, _ = b.resolve_column(name.split("__"), kind="LEFT")
                columns.append(A.SelectItem(col, name.replace("__", "_")))
        select = A.Select(
            table=self.model._meta.table, alias=b.root_alias,
            columns=tuple(columns), joins=tuple(b.joins.values()),
            where=A.And(tuple(where)) if where else None,
            order_by=order, limit=limit, offset=offset, distinct=b.distinct)
        self._compiled = (select, layouts, mode, mode_args, prefetch)
        self._builder = b
        return self._compiled

    def _model_columns(self, b: QueryBuilder, only_fields, related_paths):
        columns, layouts = [], []

        def add_model(path, model, alias, fk=None, parent=None, keep=None):
            attrs, convs, start = [], [], len(columns)
            pk_index = None
            for f in model._meta.fields:
                attr = f.attname if isinstance(f, ForeignKey) else f.name
                if keep is not None and not f.primary_key and attr not in keep \
                        and f.name not in keep:
                    continue      # відкладене поле
                if f.primary_key:
                    pk_index = len(attrs)
                columns.append(A.SelectItem(A.Column(alias, f.column),
                                            f"{alias}__{f.column}" if path else None))
                attrs.append(attr)
                convs.append(None if type(f).from_db is Field.from_db else f.from_db)
            lay = RowLayout(path, model, attrs, convs, start, pk_index, fk, parent)
            layouts.append(lay)
            return lay

        root = add_model("", self.model, b.root_alias, keep=only_fields)
        by_path = {"": root}
        for full in related_paths:
            parent_path = ""
            for part in full.split("__"):
                pmodel = b.join_models[parent_path]
                fk = pmodel._meta.foreign_keys.get(part)
                if fk is None:
                    raise ValueError(f"select_related supports only foreign keys: '{part}'")
                path, model = b.ensure_join(parent_path, part, "LEFT")
                if path not in by_path:
                    by_path[path] = add_model(path, model, b.alias_for(path), fk, by_path[parent_path])
                parent_path = path
        return columns, layouts

    def query(self) -> A.Select:
        return optimizer.optimize(self._build()[0])

    # план запиту і кеш планів
    def _extract_params(self) -> list:
        out: list = []

        def walk(q: Q):
            for child in q.children:
                if isinstance(child, Q):
                    walk(child)
                else:
                    key, value = child
                    field, op = field_for_path(self.model, key)
                    out.extend(lookup_params(field, op, value))

        for kind, arg in self._ops:
            if kind == "filter":
                walk(arg)
        return out

    def _plan(self):
        plans = self.db.plans
        key = (self.model, tuple(op_signature(o) for o in self._ops))
        self._plan_key = key
        auto = self._adaptive_joins(key)
        if plans is not None:
            plan = plans.get(key)
            if plan is not None and plan.auto == auto:
                plans.move_to_end(key)
                self.db.plan_hits += 1
                return plan, ([] if plan.empty else self._extract_params())
        source = self if not auto else QuerySet(self.model, self.db,
                                                self._ops + (("select_related", auto),))
        select, layouts, mode, mode_args, prefetch = source._build()
        collector = A.ParamCollector()
        select.accept(collector)
        opt = optimizer.optimize(select)
        empty = opt.limit == 0
        sql, params = (None, []) if empty else self.db.compile(opt)
        plan = Plan(sql, layouts, mode, mode_args, prefetch,
                    [c.alias for c in opt.columns], empty, len(params), auto)
        # кешується, лише якщо параметри не змінились
        if plans is not None and (empty or len(params) == len(collector.params)):
            plans[key] = plan
            if len(plans) > self.db.plan_cache_size:
                plans.popitem(last=False)
        return plan, params

    def _adaptive_joins(self, key) -> tuple:
        cost = self.db.cost
        if cost is None or any(k in ("values", "values_list") for k, _ in self._ops):
            return ()
        stats = self.db.stats.get(key)
        if stats is None:
            return ()
        valid = [p for p in stats.rels if self._is_fk_chain(p)]
        return cost.choose_joins(stats, valid)

    def _is_fk_chain(self, path: str) -> bool:
        model = self.model
        for part in path.split("__"):
            fk = model._meta.foreign_keys.get(part)
            if fk is None:
                return False
            model = fk.target
        return True

    def sql(self) -> Tuple[str, list]:
        plan, params = self._plan()
        return plan.sql, params

    # виконання
    def _execute(self, select: A.Select):
        sql, params = self.db.compile(select)
        return self.db.execute(sql, params)

    def _fetch_all(self):
        if self._result_cache is None:
            self._result_cache = list(self._iter_rows(chunk_size=None))
        return self._result_cache

    def _iter_rows(self, chunk_size: Optional[int]):
        plan, params = self._plan()
        if plan.empty:
            return
        cur = self.db.execute(plan.sql, params)
        while True:
            rows = cur.fetchall() if chunk_size is None else cur.fetchmany(chunk_size)
            if not rows:
                break
            self.db.log.rows += len(rows)
            if plan.mode == "models":
                objs = loader.hydrate(self.db, rows, plan.layouts, self._plan_key)
                if plan.prefetch:
                    loader.prefetch(self.db, objs, plan.prefetch)
                yield from objs
                del objs
            elif plan.mode == "values":
                names = plan.names
                for r in rows:
                    yield dict(zip(names, r))
            else:
                flat = plan.mode_args[1]
                for r in rows:
                    yield r[0] if flat else tuple(r)
            del rows
            if chunk_size is None:
                break

    def iterator(self, chunk_size: int = 1000) -> Iterator:
        return self._iter_rows(chunk_size)

    def __iter__(self):
        return iter(self._fetch_all())

    def __len__(self):
        return len(self._fetch_all())

    def __bool__(self):
        if self._result_cache is not None:
            return bool(self._result_cache)
        return self.exists()

    def count(self) -> int:
        if self._result_cache is not None:
            return len(self._result_cache)
        select = self._build()[0]
        if select.limit is not None or select.offset or select.distinct:
            pk = self.model._meta.pk
            q = optimizer.optimize(select.with_(
                columns=(A.SelectItem(A.Column("t0", pk.column)),), order_by=()))
            rows = self._execute(q).fetchall()
            self.db.log.rows += len(rows)
            return len(rows)
        self.db.log.rows += 1
        return self._execute(optimizer.for_count(select)).fetchone()[0]

    def exists(self) -> bool:
        if self._result_cache is not None:
            return bool(self._result_cache)
        q = optimizer.for_exists(self._build()[0])
        if q.limit == 0 and q.where == A.BoolConst(False):
            return False
        row = self._execute(q).fetchone()
        self.db.log.rows += row is not None
        return row is not None

    def aggregate(self, **aggs) -> dict:
        select = self._build()[0]
        b = self._builder
        cols = []
        for alias, agg in aggs.items():
            expr = None
            if agg.path:
                expr, _ = b.resolve_column(agg.path.split("__"))
            cols.append(A.SelectItem(A.Aggregate(agg.func, expr, alias), alias))
        q = optimizer.optimize(select.with_(columns=tuple(cols), order_by=(),
                                            joins=tuple(b.joins.values())))
        row = self._execute(q).fetchone()
        return dict(zip(aggs.keys(), row))

    def first(self):
        rows = list(self[:1]) if self._result_cache is None else self._result_cache[:1]
        return rows[0] if rows else None

    def get(self, *args, **kwargs):
        rows = list(self.filter(*args, **kwargs)[:2])
        if not rows:
            raise LookupError(f"{self.model.__name__} matching query does not exist")
        if len(rows) > 1:
            raise LookupError(f"get() returned more than one {self.model.__name__}")
        return rows[0]

    def create(self, **kwargs):
        obj = self.model(**kwargs)
        self.db.save(obj)
        return obj

    def bulk_create(self, objs):
        return self.db.bulk_create(objs)

    def __repr__(self):
        state = "evaluated" if self._result_cache is not None else "deferred"
        return f"<QuerySet {self.model.__name__} [{state}, ops={len(self._ops)}]>"


class RelatedQuerySet(QuerySet):
    @classmethod
    def for_instance(cls, inst, rel):
        db = inst._state.db or rel.related_model._meta.db
        qs = cls(rel.related_model, db, (("filter", Q(**{rel.fk.attname: inst.pk})),))
        qs._owner, qs._rel = inst, rel
        cached = inst._state.cache.get(rel.name)
        if cached is not None:
            qs._result_cache = cached
        return qs

    def _fetch_all(self):
        if self._result_cache is None:
            inst, rel = self._owner, self._rel
            if self.db.auto_batch and inst._state.group is not None:
                loader.batch_load_reverse(self.db, inst._state.group.members(), rel,
                                          origin=inst._state.group.origin)
            else:
                loader.batch_load_reverse(self.db, [inst], rel)
            self._result_cache = inst._state.cache[rel.name]
        return self._result_cache
