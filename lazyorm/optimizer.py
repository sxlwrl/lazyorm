from __future__ import annotations

from typing import Optional

from . import ast as A


def _simplify(node: Optional[A.Node]) -> Optional[A.Node]:
    if node is None:
        return None
    if isinstance(node, (A.And, A.Or)):
        cls = type(node)
        is_and = isinstance(node, A.And)
        absorbing = A.BoolConst(not is_and)   # FALSE для AND, TRUE для OR
        neutral = A.BoolConst(is_and)         # TRUE для AND, FALSE для OR
        flat, seen = [], set()
        for item in node.items:
            item = _simplify(item)
            if item is None or item == neutral:
                continue
            if item == absorbing:
                return absorbing
            sub = item.items if isinstance(item, cls) else (item,)
            for s in sub:
                key = repr(s)
                if key not in seen:
                    seen.add(key)
                    flat.append(s)
        if not flat:
            return neutral
        return flat[0] if len(flat) == 1 else cls(tuple(flat))
    if isinstance(node, A.Not):
        inner = _simplify(node.item)
        if isinstance(inner, A.Not):
            return inner.item
        if isinstance(inner, A.BoolConst):
            return A.BoolConst(not inner.value)
        return A.Not(inner)
    if isinstance(node, A.In) and not node.values:
        return A.BoolConst(node.negated)
    return node


def simplify_where(q: A.Select) -> A.Select:
    where = _simplify(q.where)
    if where == A.BoolConst(True):
        where = None
    return q.with_(where=where)


def prune_joins(q: A.Select) -> A.Select:
    used = set()
    for c in q.columns:
        used |= A.referenced_aliases(c)
    used |= A.referenced_aliases(q.where)
    for o in q.order_by:
        used |= A.referenced_aliases(o)
    for g in q.group_by:
        used |= A.referenced_aliases(g)
    # залежності між з'єднаннями
    changed = True
    joins = list(q.joins)
    while changed:
        changed = False
        for j in joins:
            if j.alias in used:
                deps = A.referenced_aliases(j.on) - {j.alias}
                if not deps <= used:
                    used |= deps
                    changed = True
    kept = tuple(j for j in joins if j.kind != "LEFT" or j.alias in used)
    return q.with_(joins=kept)


def short_circuit(q: A.Select) -> A.Select:
    if q.where == A.BoolConst(False):
        return q.with_(limit=0)
    return q


DEFAULT_PASSES = (simplify_where, prune_joins, short_circuit)


def optimize(q: A.Select, passes=DEFAULT_PASSES) -> A.Select:
    for p in passes:
        q = p(q)
    return q


def for_count(q: A.Select) -> A.Select:
    q = q.with_(columns=(A.SelectItem(A.Aggregate("COUNT", None, "c"), "c"),), order_by=())
    return optimize(q)


def for_exists(q: A.Select) -> A.Select:
    q = q.with_(columns=(A.SelectItem(A.Raw("1")),), order_by=(), limit=1, offset=None)
    return optimize(q)
