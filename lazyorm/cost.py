from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Dict, Iterable, Optional


@dataclass
class Coefficients:
    a: float = 0.033
    v0: float = 0.0021
    v1: float = 0.00023
    c: float = 0.00013
    u0: float = 0.0008
    u1: float = 0.00017
    h0: float = 0.0012
    h1: float = 0.00015
    e0: float = 0.0025    # тривалість execute() без затримки

    def as_dict(self):
        return {k: round(v, 7) for k, v in asdict(self).items()}


@dataclass
class RelStats:
    k: float = 0.0
    w: int = 0
    samples: int = 0

    def update(self, k: int, w: int, alpha: float = 0.5):
        self.k = k if self.samples == 0 else (1 - alpha) * self.k + alpha * k
        self.w = w
        self.samples += 1


@dataclass
class PlanStats:
    rows: float = 0.0
    rels: Dict[str, RelStats] = field(default_factory=dict)
    version: int = 0
    joined: tuple = ()          # попереднє рішення для гістерезису

    def update_rows(self, n: int, alpha: float = 0.5):
        self.rows = n if self.rows == 0 else (1 - alpha) * self.rows + alpha * n

    def update_rel(self, path: str, k: int, w: int):
        rs = self.rels.setdefault(path, RelStats())
        rs.update(k, w)
        self.version += 1


class CostModel:
    def __init__(self, coef: Optional[Coefficients] = None, *, b_min: int = 16,
                 b_max: int = 30000, window: int = 64, tau_ms: Optional[float] = None,
                 hysteresis: float = 0.10):
        self.coef = coef or Coefficients()
        self.b_min, self.b_max = b_min, b_max
        self._samples: deque = deque(maxlen=window)
        self.fixed_tau = tau_ms
        self.eps = hysteresis
        self.decisions = 0

    # оцінка затримки
    def observe(self, elapsed_ms: float):
        self._samples.append(elapsed_ms)

    @property
    def tau(self) -> float:
        if self.fixed_tau is not None:
            return self.fixed_tau
        if len(self._samples) < 4:
            return 0.0
        s = sorted(self._samples)
        q25 = s[len(s) // 4]
        return max(0.0, q25 - self.coef.e0)

    # формули моделі
    def batch_size(self, k: int) -> int:
        b = (self.tau + self.coef.a) / self.coef.c
        b = int(min(max(b, self.b_min), self.b_max))
        return max(1, min(b, k)) if k else b

    def t_batch(self, k: float, w: int, b: Optional[int] = None) -> float:
        c = self.coef
        if k <= 0:
            return 0.0
        b = b or self.batch_size(int(math.ceil(k)))
        return math.ceil(k / b) * (self.tau + c.a) + k * (c.v0 + c.v1 * w + c.c * math.log(max(b, 1)))

    def t_join(self, n: float, k: float, w: int) -> float:
        c = self.coef
        return n * (c.u0 + c.u1 * w) + k * (c.h0 + c.h1 * w)

    def choose_joins(self, stats: Optional[PlanStats], fk_paths: Iterable[str]) -> tuple:
        if stats is None or stats.rows <= 0:
            return ()
        chosen = []
        for path in sorted(fk_paths, key=lambda p: p.count("__")):
            rs = stats.rels.get(path)
            if rs is None:
                continue
            parent = path.rsplit("__", 1)[0] if "__" in path else ""
            if parent and parent not in chosen:
                continue
            tj, tb = self.t_join(stats.rows, rs.k, rs.w), self.t_batch(rs.k, rs.w)
            if path in stats.joined:                       # гістерезис (3.10)
                use_join = not (tb < (1 - self.eps) * tj)
            else:
                use_join = tj < (1 - self.eps) * tb
            if use_join:
                chosen.append(path)
        self.decisions += 1
        stats.joined = tuple(chosen)
        return tuple(chosen)


# калібрування
def calibrate(repeat: int = 5, verbose: bool = False) -> Coefficients:
    from .database import Database
    from .fields import ForeignKey, IntegerField, TextField
    from .model import Model, registry
    from .query import QuerySet  # ініціалізація модулів

    widths = (2, 4, 6, 9, 12)
    n_parent, n_child = 3000, 3000
    db = Database(":memory:", auto_batch=False, plan_cache=True)
    parents = {}
    for w in widths:
        name = f"_CalibParent{w}"
        attrs = {"__tablename__": f"calib_parent_{w}"}
        for i in range(w - 1):
            attrs[f"f{i}"] = TextField(null=True)
        parents[w] = registry.get(name) or type(name, (Model,), attrs)
        cname = f"_CalibChild{w}"
        children_attrs = {"__tablename__": f"calib_child_{w}", "x": IntegerField(),
                          "parent": ForeignKey(name, null=True)}
        parents[(w, "c")] = registry.get(cname) or type(cname, (Model,), children_attrs)
    q = db.dialect.quote
    with db.transaction():
        for w in widths:
            P, C = parents[w], parents[(w, "c")]
            db.create_tables(P, C)
            cols = ", ".join(q(f"f{i}") for i in range(w - 1))
            ph = ", ".join("?" * (w - 1))
            db.conn.executemany(f"INSERT INTO {q(P._meta.table)} ({cols}) VALUES ({ph})",
                                [tuple("x" * 20 for _ in range(w - 1))] * n_parent)

    import gc

    def timed(fn):
        best = float("inf")
        gc_was = gc.isenabled()
        gc.disable()
        try:
            for _ in range(repeat):
                db.clear_identity_map()
                t0 = time.perf_counter()
                fn()
                best = min(best, (time.perf_counter() - t0) * 1000)
        finally:
            if gc_was:
                gc.enable()
        return best

    # пакетне завантаження: T = n*a + K*(v0 + v1*w) + K*c*ln(B)
    from . import loader
    rows_b = []
    for w in widths:
        P, C = parents[w], parents[(w, "c")]
        fk = C._meta.foreign_keys["parent"]
        db.conn.execute(f"DELETE FROM {q(C._meta.table)}")
        db.conn.executemany(f"INSERT INTO {q(C._meta.table)} (x, parent_id) VALUES (?, ?)",
                            [(i, i + 1) for i in range(n_child)])
        children = list(C.objects.using(db).all())
        for k in (300, 3000):
            subset = children[:k]
            for b in (10, 25, 100, 300, 1000, 3000):
                b = min(b, k)

                def load():
                    for ch in subset:
                        ch._state.cache.pop("parent", None)
                    loader.batch_load_forward(db, subset, fk, size=b)
                t = timed(load)
                rows_b.append((math.ceil(k / b), k, k * w, k * math.log(b), t))
        del children
    # створення об'єктів: T = n * (h0 + h1*w)
    rows_h, y_h = [], []
    for w in widths:
        P = parents[w]
        rows_h.append((n_parent, n_parent * w))
        y_h.append(timed(lambda: list(P.objects.using(db).all())))
    # з'єднання: N*(u0 + u1*w), K мале
    rows_j, y_j = [], []
    k_small = 30
    for w in widths:
        P, C = parents[w], parents[(w, "c")]
        db.conn.execute(f"DELETE FROM {q(C._meta.table)}")
        db.conn.executemany(f"INSERT INTO {q(C._meta.table)} (x, parent_id) VALUES (?, ?)",
                            [(i, i % k_small + 1) for i in range(n_child)])
        base, joined = [], []
        for _ in range(2):
            base.append(timed(lambda: list(C.objects.using(db).all())))
            joined.append(timed(lambda: list(C.objects.using(db).select_related("parent"))))
        rows_j.append((n_child, n_child * w))
        y_j.append((min(joined), min(base), w))
    # базова тривалість execute()
    ex = []
    for _ in range(50):
        t0 = time.perf_counter()
        db.execute("SELECT 1")
        ex.append((time.perf_counter() - t0) * 1000)
    db.close()

    coef = Coefficients()
    coef.e0 = sorted(ex)[len(ex) // 4]
    sol = _lstsq([r[:4] for r in rows_b], [r[4] for r in rows_b])
    coef.a, coef.v0, coef.v1, coef.c = (max(x, 1e-7) for x in sol)
    sol = _lstsq(rows_h, y_h)
    coef.h0, coef.h1 = (max(x, 1e-7) for x in sol)
    extra = [max(j - b - k_small * (coef.h0 + coef.h1 * w), 0.0) for j, b, w in y_j]
    sol = _lstsq(rows_j, extra, weights=[1.0] * len(rows_j))
    coef.u0, coef.u1 = (max(x, 1e-7) for x in sol)
    if verbose:
        print("Калібрування моделі вартості:", coef.as_dict())
    return coef


def _lstsq(rows, y, weights=None):
    m = len(rows[0])
    if weights is None:
        weights = [1.0 / max(v, 1e-3) for v in y]
    ata = [[0.0] * m for _ in range(m)]
    aty = [0.0] * m
    for r, v, wt in zip(rows, y, weights):
        w2 = wt * wt
        for i in range(m):
            aty[i] += w2 * r[i] * v
            for j in range(m):
                ata[i][j] += w2 * r[i] * r[j]
    # метод Гаусса з вибором головного елемента
    aug = [row[:] + [aty[i]] for i, row in enumerate(ata)]
    for col in range(m):
        piv = max(range(col, m), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        if abs(aug[col][col]) < 1e-18:
            continue
        for r in range(m):
            if r != col:
                f = aug[r][col] / aug[col][col]
                for k in range(col, m + 1):
                    aug[r][k] -= f * aug[col][k]
    return [aug[i][m] / aug[i][i] if abs(aug[i][i]) > 1e-18 else 0.0 for i in range(m)]
