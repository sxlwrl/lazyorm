import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lazyorm import Database, Q
from lazyorm.cost import CostModel
from examples.models import ALL_MODELS, Book, Review, seed


def args():
    p = argparse.ArgumentParser(description="Демонстрація")
    p.add_argument("--countries", type=int, default=10, help="кількість країн")
    p.add_argument("--authors", type=int, default=40, help="кількість авторів")
    p.add_argument("--books", type=int, default=10, help="книжок на автора")
    p.add_argument("--n", type=int, default=200, help="скільки книжок обходити")
    p.add_argument("--latency", type=float, default=0.0, help="затримка на запит, мс")
    p.add_argument("--year", type=int, default=2000, help="фільтр: рік від")
    p.add_argument("--price", type=float, default=30, help="фільтр: ціна до")
    p.add_argument("--limit", type=int, default=5, help="скільки записів вивести")
    return p.parse_args()


def line(t=""):
    print("\n" + t)


def traverse(db, qs_fn, n):
    db.clear_identity_map()
    db.log.reset()
    t0 = time.perf_counter()
    for b in qs_fn(db)[:n]:
        _ = b.author.name, b.author.country.name
    return db.log.count, (time.perf_counter() - t0) * 1000


def main():
    a = args()
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_live.sqlite3")
    if os.path.exists(path):
        os.remove(path)
    db = Database(path, latency_ms=a.latency)
    db.create_tables(*ALL_MODELS)
    seed(db, n_countries=a.countries, n_authors=a.authors, books_per_author=a.books,
         reviews_per_book=1)
    total = Book.objects.using(db).count()
    print(f"Дані: країн {a.countries}, авторів {a.authors}, книжок {total}; "
          f"затримка {a.latency} мс на запит")

    line("Відкладене формування. Побудова запиту не звертається до БД")
    db.log.reset()
    qs = (Book.objects.using(db).filter(year__gte=a.year)
          .filter(Q(price__lt=a.price))
          .exclude(in_stock=False)
          .order_by("-price")[:a.limit])
    print("   запитів після побудови:", db.log.count)
    sql, params = qs.sql()
    print("   SQL:", sql)
    print("   параметри:", params)
    rows = list(qs)
    print("   запитів після ітерації:", db.log.count)
    for b in rows:
        print(f"     {b.title:<14} {b.year}  {b.price:>6}  {b.author.name}")
    print("   запитів разом з авторами:", db.log.count)

    line(f"Обхід {a.n} книжок з автором і країною. Порівняння")
    base = lambda d: Book.objects.using(d).order_by("id")  # noqa: E731
    strategies = [
        ("Класичне ліниве (N+1)", dict(auto_batch=False, identity_map=False), base),
        ("Ліниве з картою ідентичності", dict(auto_batch=False), base),
        ("select_related (JOIN)", dict(auto_batch=False),
         lambda d: base(d).select_related("author__country")),
        ("Автоматичне пакетне", dict(), base),
        ("Адаптивна стратегія", dict(adaptive=True), base),
    ]
    print(f"   {'Підхід':<34}{'запитів':>9}{'час, мс':>11}")
    for name, opts, fn in strategies:
        d = Database(connection=db.conn, latency_ms=a.latency, **opts)
        if opts.get("adaptive"):
            traverse(d, fn, a.n)          # перший прохід збирає статистику
        q, ms = traverse(d, fn, a.n)
        print(f"   {name:<34}{q:>9}{ms:>11.2f}")

    line("Глибший ланцюжок")
    db.clear_identity_map()
    db.log.reset()
    for r in Review.objects.using(db).order_by("id")[:a.n]:
        _ = r.book.author.country.name
    print(f"   {a.n} відгуків, запитів: {db.log.count}")

    line("Відкладене формування проти негайного")
    for mode in ("негайне", "відкладене"):
        d = Database(connection=db.conn, latency_ms=a.latency,
                     auto_batch=(mode == "відкладене"), identity_map=(mode == "відкладене"))
        src = Book.objects.using(d).immediate() if mode == "негайне" else Book.objects.using(d).all()
        d.log.reset()
        c = src.filter(year__gte=a.year).filter(price__lt=a.price).count()
        print(f"   count() {mode:<11} результат {c:>5}, запитів {d.log.count}, "
              f"рядків передано {d.log.rows}")

    line("Модель вартості: оптимальний розмір пакета B* = (tau + a) / c")
    coef = None
    base_cm = CostModel(coef)
    print(f"   a = {base_cm.coef.a:.4f} мс, c = {base_cm.coef.c:.6f} мс"
          )
    for lat in sorted({0.0, 0.1, a.latency, 0.5, 1.0}):
        cm = CostModel(coef, tau_ms=lat)
        print(f"   затримка {lat:>5} мс -> B* = {cm.batch_size(0)}")
    db.close()
    os.remove(path)


if __name__ == "__main__":
    main()