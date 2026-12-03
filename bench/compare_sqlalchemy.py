import json
import os
import statistics
import sys
import time
from typing import Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS = {"shared": os.path.join(ROOT, "bench", "bench.sqlite3"),
            "unique": os.path.join(ROOT, "bench", "bench_unique.sqlite3")}
LATENCY_MS = 0.5

try:
    import sqlalchemy
    from sqlalchemy import ForeignKey, create_engine, event, select
    from sqlalchemy.orm import (DeclarativeBase, Mapped, Session, joinedload,
                                mapped_column, relationship, selectinload)
except ImportError:
    sys.exit("SQLAlchemy не встановлено: pip install 'sqlalchemy>=2.0'")


class Base(DeclarativeBase):
    pass


class Country(Base):
    __tablename__ = "countries"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str]


class Author(Base):
    __tablename__ = "authors"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str]
    birth_year: Mapped[Optional[int]]
    country_id: Mapped[Optional[int]] = mapped_column(ForeignKey("countries.id"))
    bio: Mapped[Optional[str]]
    country: Mapped[Optional[Country]] = relationship()


class Book(Base):
    __tablename__ = "books"
    id: Mapped[int] = mapped_column(primary_key=True)
    title: Mapped[str]
    year: Mapped[int]
    price: Mapped[float]
    in_stock: Mapped[bool]
    author_id: Mapped[int] = mapped_column(ForeignKey("authors.id"))
    summary: Mapped[Optional[str]]
    author: Mapped[Author] = relationship()


STRATEGIES = {
    "SQLAlchemy lazy='select' (за замовчуванням)": [],
    "SQLAlchemy joinedload": [joinedload(Book.author).joinedload(Author.country)],
    "SQLAlchemy selectinload": [selectinload(Book.author).selectinload(Author.country)],
}


def run(path, latency_ms, n=1000, repeat=7):
    engine = create_engine(f"sqlite:///{path}")
    counter = {"n": 0}
    latency = latency_ms / 1000.0

    @event.listens_for(engine, "before_cursor_execute")
    def _hook(*_):
        counter["n"] += 1
        if latency:                     # та сама імітація затримки, що й у lazyorm
            deadline = time.perf_counter() + latency
            while time.perf_counter() < deadline:
                pass

    out = []
    for name, opts in STRATEGIES.items():
        def once():
            with Session(engine) as s:
                stmt = select(Book).options(*opts).order_by(Book.id).limit(n)
                for b in s.scalars(stmt):
                    _ = b.title, b.author.name, b.author.country.name
        counter["n"] = 0
        once()
        queries = counter["n"]
        rep = 3 if queries > 500 and latency else repeat
        times = []
        for _ in range(rep):
            t0 = time.perf_counter()
            once()
            times.append(time.perf_counter() - t0)
        out.append({"strategy": name, "queries": queries,
                    "ms": round(statistics.median(times) * 1000, 2)})
    engine.dispose()
    return out


def run_adapter(path, latency_ms, n=1000, repeat=7):
    sys.path.insert(0, ROOT)
    from lazyorm import CostModel
    from lazyorm.cost import Coefficients, calibrate
    from lazyorm.integrations.sqlalchemy import SQLAlchemyAdapter
    res_path = os.path.join(ROOT, "bench", "results.json")
    coef = None
    if os.path.exists(res_path):
        coef_d = json.load(open(res_path, encoding="utf-8")).get("coefficients")
        coef = Coefficients(**coef_d) if coef_d else None
    coef = coef or calibrate()
    adapter = SQLAlchemyAdapter(Base, suffix="SA")
    LBook = adapter.model(Book)
    engine = create_engine(f"sqlite:///{path}")
    out = []
    for name, kw in (("lazyorm (адаптер SQLAlchemy), автоматичне пакетне", {}),
                     ("lazyorm (адаптер SQLAlchemy), адаптивна", {"cost_model": CostModel(coef)})):
        db = adapter.database(engine, latency_ms=latency_ms, **kw)

        def once():
            db.clear_identity_map()
            for b in LBook.objects.using(db).order_by("id")[:n]:
                _ = b.title, b.author.name, b.author.country.name
        once()
        once()
        db.log.reset()
        once()
        queries = db.log.count
        times = []
        for _ in range(repeat):
            t0 = time.perf_counter()
            once()
            times.append(time.perf_counter() - t0)
        out.append({"strategy": name, "queries": queries,
                    "ms": round(statistics.median(times) * 1000, 2)})
    engine.dispose()
    return out


def main():
    for p in DATASETS.values():
        if not os.path.exists(p):
            sys.exit("Спочатку запустіть: python bench/benchmark.py")
    results = {"sqlalchemy": sqlalchemy.__version__}
    for ds, path in DATASETS.items():
        for lat in (0.0, LATENCY_MS):
            key = f"{ds} | {lat}"
            results[key] = run(path, lat) + run_adapter(path, lat)
            print(f"\n[{ds}, затримка {lat} мс]")
            for r in results[key]:
                print(f"  {r['strategy']:52s} запитів={r['queries']:5d}  медіана={r['ms']:9.2f} мс")
    with open(os.path.join(ROOT, "bench", "results_sqlalchemy.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("\n-> bench/results_sqlalchemy.json")


if __name__ == "__main__":
    main()
