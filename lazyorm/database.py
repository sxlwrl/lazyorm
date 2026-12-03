from __future__ import annotations

import sqlite3
import time
import weakref
from collections import OrderedDict
from contextlib import contextmanager
from typing import List, Optional

from .compiler import DIALECTS, CompileCache, SQLCompiler
from .fields import ForeignKey
from .model import set_default_database, get_default_database


class QueryLog:
    def __init__(self, keep: int = 200):
        self.count = 0
        self.rows = 0          # рядки, передані з СКБД
        self.total_time = 0.0
        self.keep = keep
        self.entries: List[tuple] = []

    def record(self, sql, params, elapsed):
        self.count += 1
        self.total_time += elapsed
        self.entries.append((sql, tuple(params) if params else (), elapsed))
        if len(self.entries) > self.keep:
            del self.entries[: len(self.entries) - self.keep]

    def reset(self):
        self.count, self.rows, self.total_time, self.entries = 0, 0, 0.0, []


class QueryCounter:
    def __init__(self, log: QueryLog):
        self._log = log
        self._start = log.count
        self.count = 0

    def stop(self):
        self.count = self._log.count - self._start


class Database:
    def __init__(self, path: str = ":memory:", dialect: str = "sqlite", *,
                 auto_batch: bool = True, identity_map: bool = True,
                 compile_cache: bool = True, plan_cache: bool = True,
                 latency_ms: float = 0.0, adaptive: bool = False, cost_model=None,
                 echo: bool = False, connection=None):
        self.dialect = DIALECTS[dialect]
        self.conn = connection or sqlite3.connect(path)
        self.auto_batch = auto_batch
        self.identity_map: Optional[weakref.WeakValueDictionary] = \
            weakref.WeakValueDictionary() if identity_map else None
        self.cache = CompileCache() if compile_cache else None
        self.plans: Optional[OrderedDict] = OrderedDict() if plan_cache else None
        self.plan_cache_size = 1024
        self.plan_hits = 0
        self.latency = latency_ms / 1000.0
        self.cost = None
        self.stats = {}
        if adaptive or cost_model is not None:
            from .cost import CostModel
            self.cost = cost_model or CostModel()
        self.echo = echo
        self.log = QueryLog()
        if get_default_database() is None:
            set_default_database(self)

    def compile(self, select):
        if self.cache is not None:
            return self.cache.compile(select, self.dialect)
        return SQLCompiler(self.dialect).compile(select)

    def execute(self, sql: str, params=()):
        t0 = time.perf_counter()
        if self.latency:
            # активне очікування, sleep() на Windows неточний
            deadline = t0 + self.latency
            while time.perf_counter() < deadline:
                pass
        if hasattr(self.conn, "execute"):          # sqlite3, psycopg 3
            cur = self.conn.execute(sql, params)
        else:                                      # інші драйвери DB-API 2.0
            cur = self.conn.cursor()
            cur.execute(sql, params)
        elapsed = time.perf_counter() - t0
        self.log.record(sql, params, elapsed)
        if self.cost is not None:
            self.cost.observe(elapsed * 1000.0)
        if self.echo:
            print(f"[SQL] {sql}  {list(params)}")
        return cur

    @contextmanager
    def count_queries(self):
        counter = QueryCounter(self.log)
        try:
            yield counter
        finally:
            counter.stop()

    @contextmanager
    def transaction(self):
        try:
            yield self
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise

    def clear_identity_map(self):
        if self.identity_map is not None:
            self.identity_map.clear()

    def bind(self, *models):
        for m in models:
            m._meta.db = self
        return self

    def create_tables(self, *models):
        q = self.dialect.quote
        for m in models:
            m._meta.db = m._meta.db or self
            cols = ", ".join(f.ddl(self.dialect) for f in m._meta.fields)
            self.execute(f"CREATE TABLE IF NOT EXISTS {q(m._meta.table)} ({cols})")
            for f in m._meta.fields:
                if f.index and not f.primary_key:
                    idx = f"ix_{m._meta.table}_{f.column}"
                    self.execute(f"CREATE INDEX IF NOT EXISTS {q(idx)} "
                                 f"ON {q(m._meta.table)} ({q(f.column)})")
        self.conn.commit()

    def _row_values(self, obj, include_pk: bool):
        cols, vals = [], []
        for f in obj._meta.fields:
            if f.primary_key and not include_pk:
                continue
            attr = f.attname if isinstance(f, ForeignKey) else f.name
            cols.append(f.column)
            vals.append(f.to_db(obj.__dict__.get(attr)))
        return cols, vals

    def save(self, obj):
        meta, q, ph = obj._meta, self.dialect.quote, self.dialect.placeholder
        obj._state.db = self
        if obj.pk is None or not obj._state.persisted:
            cols, vals = self._row_values(obj, include_pk=obj.pk is not None)
            sql = (f"INSERT INTO {q(meta.table)} ({', '.join(map(q, cols))}) "
                   f"VALUES ({', '.join([ph] * len(cols))})")
            cur = self.execute(sql, vals)
            if obj.pk is None:
                obj.__dict__[meta.pk.name] = cur.lastrowid
            obj._state.persisted = True
        else:
            cols, vals = self._row_values(obj, include_pk=False)
            sets = ", ".join(f"{q(c)} = {ph}" for c in cols)
            self.execute(f"UPDATE {q(meta.table)} SET {sets} WHERE {q(meta.pk.column)} = {ph}",
                         vals + [obj.pk])
        if self.identity_map is not None:
            self.identity_map[(type(obj), obj.pk)] = obj
        return obj

    def bulk_create(self, objs):
        with self.transaction():
            for o in objs:
                self.save(o)
        return objs

    def delete(self, obj):
        meta, q, ph = obj._meta, self.dialect.quote, self.dialect.placeholder
        self.execute(f"DELETE FROM {q(meta.table)} WHERE {q(meta.pk.column)} = {ph}", [obj.pk])
        if self.identity_map is not None:
            self.identity_map.pop((type(obj), obj.pk), None)
        obj._state.persisted = False

    def close(self):
        self.conn.close()
