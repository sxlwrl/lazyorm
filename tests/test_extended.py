import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lazyorm import Database, F, Q
from lazyorm import ast as A
from lazyorm.compiler import DIALECTS, CompileCache, SQLCompiler
from lazyorm.cost import Coefficients, CostModel, PlanStats, calibrate
from examples.models import ALL_MODELS, Author, Book, Country, Review, seed
from tests.test_lazyorm import DBTestCase


# допоміжна функція
def _select(limit=None, offset=None, where=None):
    return A.Select("books", "t0", (A.SelectItem(A.Column("t0", "id")),),
                    where=where, limit=limit, offset=offset)


# SQL для різних діалектів
class DialectTests(unittest.TestCase):
    # PostgreSQL: правильні LIMIT/OFFSET і логічні значення TRUE/FALSE
    def test_postgresql_limit_offset_and_bool(self):
        d = DIALECTS["postgresql"]
        sql, _ = SQLCompiler(d).compile(_select(limit=10, offset=20))
        self.assertTrue(sql.endswith("LIMIT 10 OFFSET 20"))
        sql, _ = SQLCompiler(d).compile(_select(offset=5))
        self.assertTrue(sql.endswith('"t0" OFFSET 5'))
        self.assertEqual(d.bool_literal(True), "TRUE")
        self.assertEqual(d.bool_literal(False), "FALSE")

    # SQLite: OFFSET без LIMIT записується як LIMIT -1 OFFSET
    def test_sqlite_offset_without_limit(self):
        sql, _ = SQLCompiler(DIALECTS["sqlite"]).compile(_select(offset=5))
        self.assertTrue(sql.endswith("LIMIT -1 OFFSET 5"))

    # MySQL: зворотні лапки, плейсхолдер %s, OFFSET без LIMIT
    def test_mysql_quoting_and_offset(self):
        d = DIALECTS["mysql"]
        sql, params = SQLCompiler(d).compile(
            _select(offset=3, where=A.Comparison("=", A.Column("t0", "id"), A.Param(7))))
        self.assertIn("`t0`.`id` = %s", sql)
        self.assertTrue(sql.endswith("LIMIT 18446744073709551615 OFFSET 3"))
        self.assertEqual(params, [7])
        self.assertEqual(d.quote("a`b"), "`a``b`")

    # типи стовпців і первинний ключ при створенні таблиць для кожного діалекту
    def test_ddl_types_per_dialect(self):
        pk = Book._meta.pk
        price = Book._meta.get_field("price")
        self.assertEqual(DIALECTS["postgresql"].type_for(pk), "SERIAL")
        self.assertEqual(DIALECTS["postgresql"].type_for(price), "DOUBLE PRECISION")
        self.assertEqual(DIALECTS["sqlite"].type_for(price), "REAL")
        self.assertIn("AUTO_INCREMENT", DIALECTS["mysql"].primary_key_clause())
        self.assertIn("AUTOINCREMENT", DIALECTS["sqlite"].primary_key_clause())


# кеш трансляції AST у SQL
class CompileCacheTests(unittest.TestCase):
    # кеш трансляції
    def test_hit_returns_fresh_params(self):
        cache, d = CompileCache(), DIALECTS["sqlite"]
        q1 = _select(where=A.Comparison(">", A.Column("t0", "year"), A.Param(1990)))
        q2 = _select(where=A.Comparison(">", A.Column("t0", "year"), A.Param(2005)))
        sql1, p1 = cache.compile(q1, d)
        sql2, p2 = cache.compile(q2, d)
        self.assertEqual(sql1, sql2)
        self.assertEqual((p1, p2), ([1990], [2005]))
        self.assertEqual((cache.hits, cache.misses), (1, 1))

    # кеш витісняє найстаріший запис при переповненні і повністю очищується
    def test_lru_eviction_and_clear(self):
        cache, d = CompileCache(maxsize=2), DIALECTS["sqlite"]
        for lim in (1, 2, 3):
            cache.compile(_select(limit=lim), d)
        self.assertEqual(len(cache._data), 2)
        cache.compile(_select(limit=1), d)          # найстаріший запис витіснено
        self.assertEqual(cache.misses, 4)
        cache.clear()
        self.assertEqual((cache.hits, cache.misses, len(cache._data)), (0, 0, 0))

    # запис кешу для SQLite не використовується для PostgreSQL
    def test_dialects_do_not_share_entries(self):
        cache = CompileCache()
        q = _select(where=A.Comparison("=", A.Column("t0", "id"), A.Param(1)))
        s1, _ = cache.compile(q, DIALECTS["sqlite"])
        s2, _ = cache.compile(q, DIALECTS["postgresql"])
        self.assertIn("?", s1)
        self.assertIn("%s", s2)


# потокова обробка, індекси й допоміжні методи
class StreamingAndIndexingTests(DBTestCase):
    # iterator() читає порціями одним запитом і не зберігає результат у пам'яті
    def test_iterator_reads_in_chunks_and_does_not_cache(self):
        qs = Book.objects.order_by("id")
        with self.db.count_queries() as c:
            ids = [b.pk for b in qs.iterator(chunk_size=7)]
        self.assertEqual(c.count, 1)
        self.assertEqual(len(ids), 40)
        self.assertEqual(ids, sorted(ids))
        self.assertIsNone(qs._result_cache)

    # iterator() працює з values і values_list
    def test_iterator_with_projections(self):
        titles = list(Book.objects.order_by("id").values_list("title", flat=True).iterator(5))
        self.assertEqual(len(titles), 40)
        self.assertIsInstance(titles[0], str)
        rows = list(Book.objects.values("id", "year").iterator(16))
        self.assertEqual(set(rows[0]), {"id", "year"})

    # доступ за індексом qs[2] перетворюється на LIMIT 1 OFFSET 2
    def test_index_access_uses_limit(self):
        qs = Book.objects.order_by("id")
        with self.db.count_queries() as c:
            third = qs[2]
        self.assertEqual(c.count, 1)
        self.assertIn("LIMIT 1 OFFSET 2", self.db.log.entries[-1][0])
        self.assertEqual(third.pk, list(qs)[2].pk)

    # від'ємний індекс, крок зрізу і вихід за межі працюють як у списку
    def test_negative_index_step_and_out_of_range(self):
        qs = Book.objects.order_by("id")
        all_ids = [b.pk for b in qs]
        self.assertEqual(Book.objects.order_by("id")[-1].pk, all_ids[-1])
        self.assertEqual([b.pk for b in Book.objects.order_by("id")[::10]], all_ids[::10])
        with self.assertRaises(IndexError):
            Book.objects.order_by("id")[1000]

    # після першого виконання len, bool, count, first беруться з кешу без запитів
    def test_len_bool_first_repr(self):
        qs = Book.objects.filter(year__gte=1900)
        self.assertIn("deferred", repr(qs))
        self.assertEqual(len(qs), 40)
        self.assertIn("evaluated", repr(qs))
        with self.db.count_queries() as c:
            self.assertTrue(bool(qs))
            self.assertEqual(qs.count(), 40)
            self.assertIsNotNone(qs.first())
        self.assertEqual(c.count, 0)                # усе з кешу результату
        self.assertIsNone(Book.objects.filter(year__lt=0).first())
        self.assertFalse(bool(Book.objects.filter(year__lt=0)))

    # get() дає помилку, якщо запису немає або їх кілька
    def test_get_errors(self):
        with self.assertRaises(LookupError):
            Book.objects.get(pk=10 ** 6)
        with self.assertRaises(LookupError):
            Book.objects.get(year__gte=1900)

    # count() враховує зріз і DISTINCT
    def test_count_with_slice_and_distinct(self):
        self.assertEqual(Book.objects.order_by("id")[5:15].count(), 10)
        n = Author.objects.filter(books__year__gte=1900).distinct().count()
        self.assertEqual(n, 10)


# оператори умов і захист від ін'єкцій
class LookupTests(DBTestCase):
    CASES = [
        dict(year=1990), dict(year__ne=1990), dict(year__gt=1990), dict(year__gte=1990),
        dict(year__lt=1990), dict(year__lte=1990), dict(year__between=(1970, 1995)),
        dict(title__contains="-1"), dict(title__icontains="BOOK 3"),
        dict(title__startswith="Book 1"), dict(title__endswith="-0"),
        dict(pk__in=[1, 2, 3, 99999]), dict(pk__notin=[1, 2, 3]),
        dict(summary__isnull=False), dict(summary__isnull=True),
        dict(author__name__startswith="Author 000"),
        dict(author__country__name="Country 1"),
    ]

    # усі 17 операторів умов дають однаковий результат у відкладеному, негайному режимі і в пам'яті
    def test_operators_match_between_modes(self):
        for case in self.CASES:
            with self.subTest(case=case):
                lazy = sorted(b.pk for b in Book.objects.filter(**case))
                eager = sorted(b.pk for b in Book.objects.immediate().filter(**case))
                # фільтрація в пам'яті
                in_memory = sorted(b.pk for b in Book.objects.immediate().all().filter(**case))
                self.assertEqual(lazy, eager)
                self.assertEqual(lazy, in_memory)

    # exclude, сортування і зріз однаково працюють у негайному й відкладеному режимах
    def test_exclude_order_slice_in_immediate_mode(self):
        lazy = [b.pk for b in Book.objects.exclude(in_stock=False).order_by("-price", "id")[:7]]
        im = Book.objects.immediate().exclude(in_stock=False).order_by("-price", "id")[:7]
        self.assertEqual(lazy, [b.pk for b in im])
        self.assertEqual(len(im), 7)
        self.assertEqual(im.count(), 7)
        self.assertTrue(im.exists())
        self.assertEqual(im.first().pk, lazy[0])
        self.assertEqual(im[0].pk, lazy[0])

    # ланцюжок фільтрів, Q і F-вирази однаково працюють в обох режимах
    def test_immediate_filter_chain_and_f(self):
        im = Book.objects.immediate().all().filter(year__gte=1980).filter(Q(price__lt=40) | Q(year=2000))
        lazy = Book.objects.filter(year__gte=1980).filter(Q(price__lt=40) | Q(year=2000))
        self.assertEqual(sorted(b.pk for b in im), sorted(b.pk for b in lazy))
        a = sorted(b.pk for b in Book.objects.immediate().filter(year__gt=F("author__birth_year")))
        b = sorted(b.pk for b in Book.objects.filter(year__gt=F("author__birth_year")))
        self.assertEqual(a, b)

    # порівняння з None перетворюється на IS NULL / IS NOT NULL
    def test_null_comparison_becomes_is_null(self):
        sql, params = Author.objects.filter(country=None).sql()
        self.assertIn("IS NULL", sql)
        self.assertEqual(params, [])
        sql, _ = Author.objects.filter(country__ne=None).sql()
        self.assertIn("IS NOT NULL", sql)

    # захист від SQL-ін'єкцій: значення завжди йде параметром, а не в текст запиту
    def test_values_are_always_bound_parameters(self):
        evil = "x'; DROP TABLE books; --"
        sql, params = Book.objects.filter(title=evil).sql()
        self.assertNotIn("DROP", sql)
        self.assertEqual(params, [evil])
        self.assertEqual(list(Book.objects.filter(title=evil)), [])
        self.assertEqual(Book.objects.count(), 40)


# граничні випадки зв'язків
class RelationEdgeCaseTests(DBTestCase):
    # порожній зовнішній ключ не робить запиту до БД
    def test_null_foreign_key_needs_no_query(self):
        a = self.db.save(Author(name="Anonymous", country=None))
        self.db.clear_identity_map()
        a = Author.objects.get(pk=a.pk)
        with self.db.count_queries() as c:
            self.assertIsNone(a.country)
        self.assertEqual(c.count, 0)

    # ланцюжок відгук -> книжка -> автор -> країна: 4 запити
    def test_chain_of_three_levels_costs_four_queries(self):
        with self.db.count_queries() as c:
            for r in Review.objects.all():
                _ = r.book.author.country.name
        self.assertEqual(c.count, 4)

    # при B = 4 автори вантажаться трьома порціями, а країни одним запитом
    def test_chunks_form_one_group_for_nested_level(self):
        # B = 4: автори трьома порціями, країни одним запитом
        db = Database(connection=self.db.conn,
                      cost_model=CostModel(Coefficients(), b_min=4, b_max=4, tau_ms=0.0))
        with db.count_queries() as c:
            for b in Book.objects.using(db).all():
                _ = b.author.country.name
        self.assertEqual(c.count, 1 + 3 + 1)

    # автори, які вже є в пам'яті, повторно не завантажуються
    def test_identity_map_skips_already_loaded_keys(self):
        authors = list(Author.objects.all())            # автори вже в карті ідентичності
        with self.db.count_queries() as c:
            for b in Book.objects.all():
                _ = b.author.name
        self.assertEqual(c.count, 1)
        self.assertEqual(len(authors), 10)

    # присвоєння пов'язаного об'єкта оновлює зовнішній ключ
    def test_set_relation_updates_raw_key(self):
        book = Book.objects.order_by("id").first()
        other = Author.objects.order_by("-id").first()
        book.author = other
        self.assertEqual(book.author_id, other.pk)
        self.assertIs(book.author, other)

    # відкладене поле довантажується для всієї групи одним запитом
    def test_deferred_field_loaded_on_access(self):
        books = list(Book.objects.only("title").order_by("id")[:5])
        with self.db.count_queries() as c:
            lens = [len(b.summary) for b in books]
        self.assertEqual(len(lens), 5)
        self.assertLessEqual(c.count, 1)                # одне довантаження для групи


# обмеження кешу планів
class PlanCacheLimitsTests(DBTestCase):
    # кеш планів не перевищує заданого розміру
    def test_lru_eviction(self):
        self.db.plan_cache_size = 3
        for i in range(6):
            list(Book.objects.filter(year__gte=1900)[:i + 1])
        self.assertLessEqual(len(self.db.plans), 3)

    # з вимкненими кешами SQL виходить той самий
    def test_disabled_caches_give_same_sql(self):
        db = Database(connection=self.db.conn, plan_cache=False, compile_cache=False)
        qs = Book.objects.filter(year__gte=2000, author__name__startswith="Author")
        self.assertEqual(qs.using(db).sql(), qs.sql())
        self.assertIsNone(db.plans)
        self.assertEqual(db.plan_hits, 0)

    # довжина списку в IN входить у сигнатуру плану
    def test_list_length_is_part_of_signature(self):
        a = Book.objects.filter(pk__in=[1, 2]).sql()
        b = Book.objects.filter(pk__in=[1, 2, 3]).sql()
        self.assertEqual(a[0].count("?") + 1, b[0].count("?"))
        self.assertEqual(b[1], [1, 2, 3])


# імітація мінімального DB-API з'єднання для тесту
class _CursorOnlyConnection:
    # обгортка над з'єднанням, яка має лише cursor() без execute()
    def __init__(self, raw):
        self._raw = raw
        self.cursors = 0

    # видає курсор і рахує, скільки разів його брали
    def cursor(self):
        self.cursors += 1
        return self._raw.cursor()

    # підтвердження транзакції
    def commit(self):
        self._raw.commit()

    # відкат транзакції
    def rollback(self):
        self._raw.rollback()

    # закриття нічого не робить, бо з'єднання спільне
    def close(self):
        pass


# підключення, транзакції, журнал запитів
class ConnectionTests(DBTestCase):
    # підсистема працює з будь-яким DB-API з'єднанням, навіть без методу execute
    def test_generic_dbapi_connection(self):
        conn = _CursorOnlyConnection(self.db.conn)
        db = Database(connection=conn)
        self.assertEqual(Book.objects.using(db).count(), 40)
        self.assertGreaterEqual(conn.cursors, 1)

    # помилка всередині транзакції відкочує зміни
    def test_transaction_rolls_back_on_error(self):
        before = Country.objects.count()
        with self.assertRaises(RuntimeError):
            with self.db.transaction():
                self.db.save(Country(name="Atlantis"))
                raise RuntimeError("boom")
        self.assertEqual(Country.objects.count(), before)

    # масове створення записів і прив'язка моделей до іншої БД
    def test_bulk_create_and_bind(self):
        objs = Country.objects.bulk_create([Country(name=f"New {i}") for i in range(5)])
        self.assertTrue(all(o.pk for o in objs))
        self.assertEqual(Country.objects.filter(name__startswith="New").count(), 5)
        other = Database(":memory:")
        self.assertIs(other.bind(Country), other)
        self.assertIs(Country._meta.db, other)
        self.db.bind(*ALL_MODELS)
        other.close()

    # журнал запитів рахує запити, echo виводить SQL на екран
    def test_query_log_and_echo(self):
        import contextlib
        import io
        db = Database(connection=self.db.conn, echo=True)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            Book.objects.using(db).filter(year__gt=2000).count()
        self.assertIn("[SQL] SELECT COUNT(*)", buf.getvalue())
        self.assertEqual(db.log.count, 1)
        db.log.reset()
        self.assertEqual(db.log.count, 0)


# калібрування та оцінка параметрів моделі вартості
class CalibrationTests(unittest.TestCase):
    # калібрування дає додатні коефіцієнти, з затримкою B* більший
    def test_calibration_gives_plausible_coefficients(self):
        coef = calibrate(repeat=1)
        d = coef.as_dict()
        self.assertEqual(set(d), {"a", "v0", "v1", "c", "u0", "u1", "h0", "h1", "e0"})
        for name in ("a", "c", "e0"):
            self.assertGreater(d[name], 0, name)
        # витрати на запит значно більші за витрати на ключ
        self.assertGreater(coef.a, 10 * coef.c)
        m = CostModel(coef, tau_ms=0.0)
        self.assertGreaterEqual(m.batch_size(10 ** 6), m.b_min)
        self.assertGreater(CostModel(coef, tau_ms=2.0).batch_size(10 ** 6), m.batch_size(10 ** 6))

    # з більшою затримкою пакетне завантаження дорожче, а JOIN від затримки не залежить
    def test_model_monotonic_in_latency(self):
        slow, fast = CostModel(tau_ms=2.0), CostModel(tau_ms=0.0)
        self.assertGreater(slow.t_batch(5000, 5, 100), fast.t_batch(5000, 5, 100))
        self.assertEqual(slow.t_join(1000, 100, 5), fast.t_join(1000, 100, 5))
        self.assertEqual(fast.t_batch(0, 5), 0.0)

    # оцінка затримки потребує кількох вимірів і ігнорує поодинокі важкі запити
    def test_tau_needs_samples_and_ignores_outliers(self):
        m = CostModel(Coefficients(e0=0.0))
        self.assertEqual(m.tau, 0.0)                    # замало спостережень
        for v in [1.0] * 30 + [250.0] * 5:              # поодинокі «важкі» запити
            m.observe(v)
        self.assertAlmostEqual(m.tau, 1.0)

    # статистика запитів згладжується між запусками, без статистики JOIN не обирається
    def test_statistics_are_smoothed(self):
        st = PlanStats()
        st.update_rows(100)
        st.update_rows(200)
        self.assertEqual(st.rows, 150)
        st.update_rel("author", 10, 5)
        st.update_rel("author", 30, 5)
        self.assertEqual(st.rels["author"].k, 20)
        self.assertEqual(st.rels["author"].samples, 2)
        self.assertEqual(CostModel().choose_joins(PlanStats(), ["author"]), ())
        self.assertEqual(CostModel().choose_joins(None, ["author"]), ())


if __name__ == "__main__":
    unittest.main()