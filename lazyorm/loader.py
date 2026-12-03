from __future__ import annotations

from collections import defaultdict
from typing import Iterable, List

from .fields import ForeignKey
from .model import ResultGroup

CHUNK = 500


def _chunks(seq: List, size: int = CHUNK):
    for i in range(0, len(seq), size):
        yield seq[i:i + size]


def _materialize(db, layout, row):
    start, n = layout.start, len(layout.attrs)
    raw = row[start:start + n]
    pk = raw[layout.pk_index]
    if pk is None:
        return None
    model = layout.model
    imap = db.identity_map
    if imap is not None:
        existing = imap.get((model, pk))
        if existing is not None:
            return existing
    values = dict(zip(layout.attrs, raw))
    if layout.has_converters:
        for attr, conv in zip(layout.attrs, layout.converters):
            if conv is not None and values[attr] is not None:
                values[attr] = conv(values[attr])
    obj = model._from_row(db, values, layout.deferred)
    if imap is not None:
        imap[(model, pk)] = obj
    return obj


def _chunk_size(db, k: int) -> int:
    return db.cost.batch_size(k) if db.cost is not None else CHUNK


def _record(db, origin, rel_name, k, width):
    if db.cost is None or origin is None or origin[0] is None:
        return
    key, path = origin
    st = db.stats.get(key)
    if st is not None:
        st.update_rel(f"{path}__{rel_name}" if path else rel_name, k, width)


def hydrate(db, rows, layouts, plan_key=None) -> list:
    root = layouts[0]
    groups = {lay.path: ResultGroup(origin=(plan_key, lay.path)) for lay in layouts}
    result = []
    for row in rows:
        objs = {}
        for lay in layouts:
            obj = _materialize(db, lay, row)
            objs[lay.path] = obj
            if obj is not None and obj._state.group is None:
                obj._state.group = groups[lay.path]
                groups[lay.path].add(obj)
            if lay.fk is not None:
                parent = objs.get(lay.parent.path)
                if parent is not None:
                    parent._state.cache[lay.fk.name] = obj
        result.append(objs[root.path])
    if db.cost is not None and plan_key is not None:
        from .cost import PlanStats
        st = db.stats.setdefault(plan_key, PlanStats())
        st.update_rows(len(rows))
        for lay in layouts[1:]:        # рівні, завантажені з'єднанням
            k = len({row[lay.start + lay.pk_index] for row in rows} - {None})
            st.update_rel(lay.path, k, len(lay.attrs))
    return result


def batch_load_forward(db, instances: Iterable, fk: ForeignKey, origin=None, size=None):
    name, attname = fk.name, fk.attname
    target = fk.target
    pending = [i for i in instances if name not in i._state.cache]
    keys = {i.__dict__.get(attname) for i in pending} - {None}
    _record(db, origin, name, len(keys), len(target._meta.fields))
    found = {}
    imap = db.identity_map
    if imap is not None:
        for k in list(keys):
            obj = imap.get((target, k))
            if obj is not None:
                found[k] = obj
                keys.discard(k)
    pk_name = target._meta.pk.name
    size = size or _chunk_size(db, len(keys))
    loaded_group = ResultGroup(origin=(origin[0], f"{origin[1]}__{name}" if origin[1] else name)
                               if origin else None)
    for chunk in _chunks(sorted(keys), size):
        for obj in target.objects.using(db).filter(**{f"{pk_name}__in": chunk}):
            found[obj.pk] = obj
            # усі порції утворюють одну групу
            obj._state.group = loaded_group
            loaded_group.add(obj)
    for inst in pending:
        inst._state.cache[name] = found.get(inst.__dict__.get(attname))


def batch_load_reverse(db, instances: Iterable, rel, origin=None):
    owners = [i for i in instances if rel.name not in i._state.cache]
    if not owners:
        return
    fk = rel.fk
    buckets = defaultdict(list)
    pks = sorted({o.pk for o in owners})
    child_group = ResultGroup(origin=(origin[0], f"{origin[1]}__{rel.name}" if origin[1] else rel.name)
                              if origin else None)
    for chunk in _chunks(pks, _chunk_size(db, len(pks))):
        qs = rel.related_model.objects.using(db).filter(**{f"{fk.attname}__in": chunk})
        for child in qs.order_by(rel.related_model._meta.pk.name):
            buckets[child.__dict__[fk.attname]].append(child)
            child_group.add(child)
            child._state.group = child_group     # спільна група для вкладених зв'язків
    by_pk = {o.pk: o for o in owners}
    for o in owners:
        o._state.cache[rel.name] = buckets.get(o.pk, [])
    for key, children in buckets.items():        # зворотне посилання без запиту
        owner = by_pk.get(key)
        for c in children:
            c._state.cache.setdefault(fk.name, owner)


def prefetch(db, instances: list, paths: Iterable[str]):
    for path in paths:
        level = [i for i in instances if i is not None]
        for part in path.split("__"):
            if not level:
                break
            model = type(level[0])
            meta = model._meta
            nxt = []
            if part in meta.foreign_keys:
                fk = meta.foreign_keys[part]
                batch_load_forward(db, level, fk)
                nxt = [i._state.cache[part] for i in level if i._state.cache.get(part) is not None]
            elif part in meta.reverse_relations:
                rel = meta.reverse_relations[part]
                batch_load_reverse(db, level, rel)
                for i in level:
                    nxt.extend(i._state.cache[part])
            else:
                raise ValueError(f"Unknown relation '{part}' on {model.__name__}")
            level = list({id(x): x for x in nxt}.values())


def load_deferred(inst, name: str):
    state = inst._state
    db = state.db
    group = state.group.members() if (state.group is not None and db.auto_batch) else [inst]
    targets = [i for i in group if name in i._state.deferred]
    model = type(inst)
    pk_name = model._meta.pk.name
    fields = sorted(state.deferred)
    rows = {}
    for chunk in _chunks([t.pk for t in targets], _chunk_size(db, len(targets))):
        qs = model.objects.using(db).filter(**{f"{pk_name}__in": chunk}).values_list(pk_name, *fields)
        for row in qs:
            rows[row[0]] = row[1:]
    for t in targets:
        vals = rows.get(t.pk)
        if vals is None:
            continue
        for fname, v in zip(fields, vals):
            field = model._meta.get_field(fname)
            t.__dict__[fname] = field.from_db(v) if v is not None else None
        t._state.deferred = frozenset()
