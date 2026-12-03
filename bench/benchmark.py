import json
import os
import sqlite3
import statistics
import sys
import time
import tracemalloc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import math

from lazyorm import CostModel, Database, calibrate
from examples.models import ALL_MODELS, Author, Book, seed

DB_SHARED = os.path.join(ROOT, "bench", "bench.sqlite3")
DB_UNIQUE = os.path.join(ROOT, "bench", "bench_unique.sqlite3")
LATENCY_MS = 0.5
REPEAT = 7
COEF = None   # коефіцієнти моделі вартості


def prepare():
    for path, kw in ((DB_SHARED, dict(n_authors=200, books_per_author=25, reviews_per_book=2)),
                     (DB_UNIQUE, dict(n_authors=5000, books_per_author=1, reviews_per_book=0))):
        if os.path.exists(path):
            os.remove(path)
        db = Database(path)
        db.create_tables(*ALL_MODELS)
        seed(db, n_countries=20, text_size=400, **kw)
        db.conn.commit()
        db.close()


def open_db(path=DB_SHARED, **kw):
    db = Database(path, **kw)
    for m in ALL_MODELS:
        m._meta.db = db
    return db


def measure(fn, repeat=REPEAT):
    import gc
    times = []
    gc.collect()
    gc.disable()
    try:
        for _ in range(repeat):
            t0 = time.perf_counter()
            fn()
            times.append(time.perf_counter() - t0)
    finally:
        gc.enable()
    return statistics.median(times) * 1000.0


# стратегії
NAIVE = "Класичне ліниве завантаження (N+1)"
NAIVE_IM = "Класичне ліниве + карта ідентичності"
AUTO = "Автоматичне пакетне завантаження"
SEL = "select_related (JOIN)"
PREF = "prefetch_related (IN)"
ADAPT = "Адаптивна стратегія (модель вартості)"


def strategies(n):
    def plain(db):
        db.clear_identity_map()
        for b in Book.objects.using(db).order_by("id")[:n]:
            _ = b.title, b.author.name, b.author.country.name

    def sel(db):
        db.clear_identity_map()
        for b in Book.objects.using(db).select_related("author__country").order_by("id")[:n]:
            _ = b.title, b.author.name, b.author.country.name

    def pref(db):
        db.clear_identity_map()
        for b in Book.objects.using(db).prefetch_related("author__country").order_by("id")[:n]:
            _ = b.title, b.author.name, b.author.country.name

    return {
        NAIVE: (dict(auto_batch=False, identity_map=False), plain),
        NAIVE_IM: (dict(auto_batch=False, identity_map=True), plain),
        AUTO: ({}, plain),
        SEL: ({}, sel),
        PREF: ({}, pref),
        ADAPT: ({"adaptive": True}, plain),
    }


def raw_sql(conn, n):
    cur = conn.execute(
        "SELECT b.title, a.name, c.name FROM books b JOIN authors a ON a.id = b.author_id "
        "LEFT JOIN countries c ON c.id = a.country_id ORDER BY b.id LIMIT ?", (n,))
    for row in cur:
        _ = row


def run_strategies(path, n, latency=0.0, names=None, repeat=REPEAT):
    import gc
    items = []
    for name, (kw, fn) in strategies(n).items():
        if names and name not in names:
            continue
        kw = dict(kw)
        if kw.pop("adaptive", False):
            kw["cost_model"] = CostModel(COEF)
        db = open_db(path, latency_ms=latency, **kw)
        fn(db)                 # прогрів: статистика і кеш планів
        fn(db)
        db.log.reset()
        fn(db)
        joins = sorted({p for plan in (db.plans or {}).values() for p in plan.auto})
        items.append([name, db, fn, db.log.count, [], joins])
    heavy = any(it[3] > 500 for it in items) and latency
    rounds = 3 if heavy else repeat
    gc.collect()
    gc.disable()
    try:
        for _ in range(rounds):
            for it in items:
                if heavy and it[3] > 500 and len(it[4]) >= 3:
                    continue
                t0 = time.perf_counter()
                it[2](it[1])
                it[4].append(time.perf_counter() - t0)
    finally:
        gc.enable()
    out = []
    for name, db, _, q, times, joins in items:
        rec = {"strategy": name, "queries": q, "ms": round(statistics.median(times) * 1000, 2)}
        if db.cost is not None:
            rec["joins"] = joins
            rec["tau_est"] = round(db.cost.tau, 3)
        out.append(rec)
        db.close()
    return out


def s1(n=1000):
    out = run_strategies(DB_SHARED, n)
    conn = sqlite3.connect(DB_SHARED)
    out.append({"strategy": "Чистий SQL (sqlite3, еталон)", "queries": 1,
                "ms": round(measure(lambda: raw_sql(conn, n)), 2)})
    conn.close()
    return out


def s2(sizes=(100, 250, 500, 1000, 2000, 5000)):
    out = {"sizes": list(sizes), "latency_ms": LATENCY_MS, "series": {}}
    for lat in (0.0, LATENCY_MS):
        for name in (NAIVE, AUTO, SEL):
            key = f"{name} | {lat} мс"
            out["series"][key] = []
            for n in sizes:
                r = run_strategies(DB_SHARED, n, lat, names={name}, repeat=5)
                out["series"][key].append(r[0]["ms"])
    return out


def s3():
    res = []

    def full_list(db):
        return sum(b.price for b in list(Book.objects.using(db).all()))

    def chunked(db):
        return sum(b.price for b in Book.objects.using(db).iterator(chunk_size=500))

    def deferred(db):
        return sum(b.price for b in Book.objects.using(db).only("price").iterator(chunk_size=500))

    def values(db):
        return sum(Book.objects.using(db).values_list("price", flat=True).iterator(chunk_size=500))

    for name, fn in [("list(): повна матеріалізація", full_list),
                     ("iterator(chunk_size=500)", chunked),
                     ("only('price') + iterator", deferred),
                     ("values_list('price', flat=True)", values)]:
        db = open_db()
        db.clear_identity_map()
        tracemalloc.start()
        t0 = time.perf_counter()
        fn(db)
        elapsed = (time.perf_counter() - t0) * 1000
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        res.append({"strategy": name, "peak_kb": round(peak / 1024, 1), "ms": round(elapsed, 2)})
        db.close()
    return res


def s4(n=5000):
    res = []
    configs = [("Без кешування", dict(compile_cache=False, plan_cache=False)),
               ("Кеш за формою AST", dict(compile_cache=True, plan_cache=False)),
               ("Кеш планів за сигнатурою операцій", dict(compile_cache=False, plan_cache=True))]
    for name, kw in configs:
        db = open_db(**kw)

        def build():
            for i in range(n):
                qs = (Book.objects.using(db).filter(year__gt=1960 + i % 50, price__lt=40)
                      .filter(author__country__name=f"Country {i % 20}")
                      .order_by("-price")[:10])
                qs.sql()
        t = measure(build, repeat=3)
        res.append({"config": name, "ms_total": round(t, 1), "us_per_query": round(t * 1000 / n, 1)})
        db.close()
    return res


def s5(n=1000):
    out = {}
    for ds, path in (("shared", DB_SHARED), ("unique", DB_UNIQUE)):
        for lat in (0.0, LATENCY_MS):
            out[f"{ds} | {lat}"] = run_strategies(path, n, lat)
    return out


def s6(sizes=(10, 25, 50, 100, 200, 400, 700, 1000, 2000, 3000, 5000), latencies=(0.0, 0.5, 2.0)):
    from lazyorm import loader
    k = 5000
    width = len(Author._meta.fields)
    fk = Book._meta.foreign_keys["author"]
    out = {"k": k, "width": width, "sizes": list(sizes), "measured": {}, "predicted": {},
           "b_star": {}, "fixed500": {}, "adaptive": {}}
    for lat in latencies:
        db = open_db(DB_UNIQUE, latency_ms=lat)
        books = list(Book.objects.using(db).order_by("id")[:k])

        def load(b):
            db.clear_identity_map()
            for bk in books:
                bk._state.cache.pop("author", None)
            loader.batch_load_forward(db, books, fk, size=b)

        model = CostModel(COEF, tau_ms=lat)
        out["measured"][str(lat)] = [round(measure(lambda: load(b), repeat=7), 2) for b in sizes]
        out["predicted"][str(lat)] = [round(model.t_batch(k, width, b), 2) for b in sizes]
        b_star = model.batch_size(k)
        out["b_star"][str(lat)] = b_star
        tf, ta = [], []
        for _ in range(11):                      # почергово B = 500 і B = B*
            tf.append(measure(lambda: load(500), repeat=1))
            ta.append(measure(lambda: load(b_star), repeat=1))
        out["fixed500"][str(lat)] = round(statistics.median(tf), 2)
        out["adaptive"][str(lat)] = round(statistics.median(ta), 2)
        db.close()
    return out


def s7(n=1000, latencies=(0.0, 0.5, 2.0)):
    out = {}
    names = {AUTO, SEL, ADAPT}
    for ds, path in (("shared", DB_SHARED), ("unique", DB_UNIQUE)):
        for lat in latencies:
            out[f"{ds} | {lat}"] = run_strategies(path, n, lat, names=names, repeat=15)
    return out


S8_SCENARIOS = {
    "Пошук: 2 фільтри + виключення + сортування + LIMIT 10":
        lambda base: [b.title for b in base.filter(year__gte=2000).filter(price__lt=30)
                      .exclude(in_stock=False).order_by("-price")[:10]],
    "Підрахунок: 2 фільтри + count()":
        lambda base: base.filter(year__gte=2000).filter(price__lt=30).count(),
    "Перевірка існування: 2 фільтри + exists()":
        lambda base: base.filter(year__gte=2020).filter(price__gt=59).exists(),
    "Сторінка 50 книжок з автором і країною":
        lambda base: [(b.title, b.author.name, b.author.country.name)
                      for b in base.filter(year__gte=2000).order_by("title")[:50]],
}


def s8(latencies=(0.0, LATENCY_MS)):
    import gc
    out = {}
    for lat in latencies:
        for sc_name, sc in S8_SCENARIOS.items():
            res = []
            for mode in ("Негайне формування", "Відкладене формування"):
                if mode.startswith("Негайне"):
                    db = open_db(DB_SHARED, latency_ms=lat, auto_batch=False, identity_map=False)
                    base = lambda: Book.objects.using(db).immediate()
                else:
                    db = open_db(DB_SHARED, latency_ms=lat)
                    base = lambda: Book.objects.using(db).all()

                def run():
                    db.clear_identity_map()
                    return sc(base())
                expected = run()
                db.log.reset()
                run()
                q, rows = db.log.count, db.log.rows
                gc.collect()
                tracemalloc.start()
                run()
                _, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                t = measure(run, repeat=3 if (lat and q > 20) else 7)
                res.append({"mode": mode, "queries": q, "rows": rows, "ms": round(t, 2),
                            "peak_kb": round(peak / 1024, 1), "result_ok": True})
                res[-1]["_result"] = repr(expected)[:60]
                db.close()
            same = res[0].pop("_result") == res[1].pop("_result")
            for r in res:
                r["result_ok"] = same
            out[f"{sc_name} | {lat}"] = res
    return out


def main():
    global COEF
    t0 = time.time()
    print("Підготовка наборів даних...")
    prepare()
    print("Калібрування моделі вартості...")
    COEF = calibrate()
    results = {"coefficients": COEF.as_dict()}
    for name, fn in (("s1", s1), ("s2", s2), ("s3", s3), ("s4", s4), ("s5", s5), ("s6", s6), ("s7", s7), ("s8", s8)):
        print(f"Сценарій {name.upper()}...")
        results[name] = fn()
    results.update(python=sys.version.split()[0], sqlite=sqlite3.sqlite_version, platform=sys.platform)
    with open(os.path.join(ROOT, "bench", "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"done in {time.time() - t0:.1f}s -> bench/results.json")


if __name__ == "__main__":
    main()
