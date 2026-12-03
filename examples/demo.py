import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lazyorm import Avg, Count, Database, Q
from examples.models import ALL_MODELS, Author, Book, seed


def main():
    db = Database(":memory:")
    db.create_tables(*ALL_MODELS)
    seed(db, n_authors=20, books_per_author=5)

    print("1) Побудова запиту не звертається до БД")
    db.log.reset()
    qs = (Book.objects.filter(year__gte=2000)
          .filter(Q(price__lt=30) | Q(author__name__startswith="Author 001"))
          .exclude(in_stock=False)
          .order_by("-price")[:5])
    print("   запитів після побудови:", db.log.count, "->", qs)
    print("   SQL:", qs.sql()[0])
    print("   параметри:", qs.sql()[1])
    books = list(qs)
    print("   запитів після ітерації:", db.log.count, "| отримано:", len(books))

    print("\n2) Автоматичне пакетне завантаження")
    db.clear_identity_map()
    db.log.reset()
    for b in Book.objects.order_by("id")[:50]:
        _ = b.author.name, b.author.country.name
    print("   50 книжок + автор + країна, запитів:", db.log.count)
    for sql, *_ in db.log.entries:
        print("   ", sql[:110])

    print("\n3) Те саме без пакетного завантаження")
    db2 = Database(connection=db.conn, auto_batch=False, identity_map=False)
    db2.log.reset()
    for b in Book.objects.using(db2).order_by("id")[:50]:
        _ = b.author.name, b.author.country.name
    print("   запитів:", db2.log.count)

    print("\n4) select_related: один запит з LEFT JOIN")
    db.clear_identity_map()
    db.log.reset()
    for b in Book.objects.select_related("author__country").order_by("id")[:50]:
        _ = b.author.country.name
    print("   запитів:", db.log.count)

    print("\n5) Оптимізація COUNT. Зайві JOIN та ORDER BY видаляються")
    qs = Book.objects.select_related("author").order_by("title").filter(year__gt=1990)
    print("   SQL вибірки:", qs.sql()[0][:120], "...")
    db.log.reset()
    print("   count() =", qs.count(), "| SQL:", db.log.entries[-1][0])

    print("\n6) Агрегати")
    print("  ", Book.objects.filter(author__country__name="Country 1")
          .aggregate(n=Count(), avg_price=Avg("price")))
    print("\nКеш планів: влучань", db.plan_hits, "| збережено планів", len(db.plans))
    _ = Author


if __name__ == "__main__":
    main()
