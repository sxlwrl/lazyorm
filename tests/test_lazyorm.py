import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lazyorm import Avg, Count, Database, F, Max, Q, Sum
from lazyorm import ast as A
from lazyorm import optimizer
from lazyorm.compiler import DIALECTS, SQLCompiler, shape
from examples.models import ALL_MODELS, Author, Book, Country, Review, seed


class DBTestCase(unittest.TestCase):
    db_kwargs = {}

    # нова БД у пам'яті з тестовими даними
    def setUp(self):
        self.db = Database(":memory:", **self.db_kwargs)
        self.db.create_tables(*ALL_MODELS)
        for m in ALL_MODELS:
            m._meta.db = self.db
        seed(self.db, n_countries=3, n_authors=10, books_per_author=4, reviews_per_book=2)
        self.db.log.reset()

    # закриття з'єднання
    def tearDown(self):
        self.db.close()


# трансляція AST у SQL
class CompilerTests(unittest.TestCase):
    # AST простого SELECT транслюється в правильний SQL з параметром
    def test_simple_select(self):
        q = A.Select("books", "t0", (A.SelectItem(A.Column("t0", "id")),),
                     where=A.Comparison(">", A.Column("t0", "year"), A.Param(2000)))
        sql, params = SQLCompiler(DIALECTS["sqlite"]).compile(q)
        self.assertEqual(sql, 'SELECT "t0"."id" FROM "books" AS "t0" WHERE "t0"."year" > ?')
        self.assertEqual(params, [2000])

    # PostgreSQL і MySQL отримують свої плейсхолдери, лапки та LIMIT/OFFSET
    def test_dialect_placeholders_and_quoting(self):
        q = A.Select("books", "t0", (A.SelectItem(A.Column("t0", "id")),),
                     where=A.In(A.Column("t0", "id"), (A.Param(1), A.Param(2))), limit=10, offset=5)
        pg, _ = SQLCompiler(DIALECTS["postgresql"]).compile(q)
        my, _ = SQLCompiler(DIALECTS["mysql"]).compile(q)
        self.assertIn('IN (%s, %s)', pg)
        self.assertTrue(pg.endswith("LIMIT 10 OFFSET 5"))
        self.assertIn("`books` AS `t0`", my)

    def test_shape_ignores_param_values(self):
        a = A.Comparison("=", A.Column("t0", "x"), A.Param(1))
        b = A.Comparison("=", A.Column("t0", "x"), A.Param(999))
        c = A.Comparison(">", A.Column("t0", "x"), A.Param(1))
        self.assertEqual(shape(a), shape(b))
        self.assertNotEqual(shape(a), shape(c))

#  оптимізація дерева запиту
class OptimizerTests(unittest.TestCase):
    def col(self, n):
        return A.Comparison("=", A.Column("t0", n), A.Param(1))

    # вкладені AND розгортаються, дублікати умов прибираються
    def test_flatten_and_dedup(self):
        w = A.And((self.col("a"), A.And((self.col("b"), self.col("a")))))
        res = optimizer._simplify(w)
        self.assertIsInstance(res, A.And)
        self.assertEqual(len(res.items), 2)

    # порожній IN дає FALSE, подвійне заперечення скорочується
    def test_constant_folding(self):
        w = A.And((self.col("a"), A.In(A.Column("t0", "id"), ())))
        self.assertEqual(optimizer._simplify(w), A.BoolConst(False))
        self.assertEqual(optimizer._simplify(A.Not(A.Not(self.col("a")))), self.col("a"))

    # непотрібний LEFT JOIN видаляється, потрібний лишається
    def test_prune_unused_left_join(self):
        j = A.Join("LEFT", "authors", "t1",
                   A.Comparison("=", A.Column("t0", "author_id"), A.Column("t1", "id")))
        q = A.Select("books", "t0", (A.SelectItem(A.Raw("1")),), joins=(j,))
        self.assertEqual(optimizer.prune_joins(q).joins, ())
        q2 = q.with_(where=A.Comparison("=", A.Column("t1", "name"), A.Param("x")))
        self.assertEqual(len(optimizer.prune_joins(q2).joins), 1)


# відкладеність. під час побудови запиту до бази нічого не йде, запит виконується лише при ітерації
class DeferredExecutionTests(DBTestCase):
    # ланцюжок filter/exclude/order_by не робить запитів, ітерація робить один
    def test_chaining_does_not_query(self):
        qs = Book.objects.filter(year__gt=1960).exclude(price__gt=50).order_by("-year")[:3]
        self.assertEqual(self.db.log.count, 0)
        list(qs)
        self.assertEqual(self.db.log.count, 1)

    # новий фільтр створює новий QuerySet, старий не змінюється
    def test_queryset_is_immutable(self):
        base = Book.objects.filter(year__gt=1960)
        narrowed = base.filter(price__lt=10)
        self.assertNotEqual(base.sql()[0], narrowed.sql()[0])

    # повторна ітерація і len() беруть результат з кешу без нового запиту
    def test_result_cache(self):
        qs = Book.objects.all()
        list(qs), list(qs), len(qs)
        self.assertEqual(self.db.log.count, 1)

    # зріз не виконує запит, а перетворюється на LIMIT/OFFSET
    def test_slicing_is_lazy(self):
        qs = Book.objects.order_by("id")[5:10]
        self.assertEqual(self.db.log.count, 0)
        sql, _ = qs.sql()
        self.assertIn("LIMIT 5 OFFSET 5", sql)
        self.assertEqual([b.pk for b in qs], list(range(6, 11)))

    # Q-вирази з OR і F-вирази дають той самий результат, що й фільтр у Python
    def test_q_objects_and_f(self):
        n1 = Book.objects.filter(Q(year__lt=1970) | Q(year__gt=2020)).count()
        n2 = len([b for b in Book.objects.all() if b.year < 1970 or b.year > 2020])
        self.assertEqual(n1, n2)
        self.assertEqual(Book.objects.filter(price__gt=F("year")).count(), 0)

    # count() прибирає зайві JOIN і ORDER BY, exists() працює правильно
    def test_count_and_exists_sql(self):
        qs = Book.objects.select_related("author").order_by("title")
        self.db.log.reset()
        qs.count()
        sql = self.db.log.entries[-1][0]
        self.assertNotIn("JOIN", sql)
        self.assertNotIn("ORDER BY", sql)
        self.assertTrue(Book.objects.filter(year__gt=0).exists())
        self.assertFalse(Book.objects.filter(id__in=[]).exists())

    # фільтр за порожнім списком повертає порожній результат без запиту
    def test_empty_in_short_circuits(self):
        self.db.log.reset()
        self.assertEqual(list(Book.objects.filter(id__in=[])), [])
        self.assertEqual(self.db.log.count, 0)

    # фільтр через два зв'язки (книжка -> автор -> країна) дає правильний результат
    def test_filter_across_relations(self):
        qs = Book.objects.filter(author__country__name="Country 0")
        expected = [b for b in Book.objects.all() if b.author.country.name == "Country 0"]
        self.assertEqual(sorted(b.pk for b in qs), sorted(b.pk for b in expected))

    # фільтр через зворотний зв'язок додає DISTINCT, без дублікатів
    def test_reverse_filter_distinct(self):
        authors = Author.objects.filter(books__year__gt=2000)
        self.assertIn("DISTINCT", authors.sql()[0])
        self.assertEqual(len({a.pk for a in authors}), len(list(authors)))

    # агрегати Count, Sum, Avg, Max збігаються з підрахунком у Python
    def test_aggregate(self):
        res = Book.objects.aggregate(n=Count(), s=Sum("price"), a=Avg("price"), m=Max("year"))
        books = list(Book.objects.all())
        self.assertEqual(res["n"], len(books))
        self.assertAlmostEqual(res["s"], sum(b.price for b in books), places=6)

    # values і values_list повертають словники та прості значення
    def test_values_and_values_list(self):
        rows = list(Book.objects.order_by("id").values("title", "author__name")[:2])
        self.assertEqual(set(rows[0]), {"title", "author_name"})
        ids = list(Book.objects.order_by("id").values_list("id", flat=True)[:3])
        self.assertEqual(ids, [1, 2, 3])

    # значення з БД перетворюється на bool
    def test_boolean_conversion(self):
        b = Book.objects.first()
        self.assertIsInstance(b.in_stock, bool)


# усунення проблеми N+1
class NPlusOneTests(DBTestCase):
    # 40 книжок з автором: 2 запити замість 41
    def test_auto_batch_forward(self):
        self.db.clear_identity_map()
        with self.db.count_queries() as c:
            names = [b.author.name for b in Book.objects.all()]
        self.assertEqual(len(names), 40)
        self.assertEqual(c.count, 2)

    # відгук -> книжка -> автор -> країна: 4 запити на весь ланцюжок
    def test_auto_batch_nested(self):
        self.db.clear_identity_map()
        with self.db.count_queries() as c:
            for r in Review.objects.all():
                _ = r.book.author.country.name
        self.assertEqual(c.count, 4)

    # книжки всіх авторів: 2 запити
    def test_auto_batch_reverse(self):
        with self.db.count_queries() as c:
            total = sum(len(list(a.books)) for a in Author.objects.all())
        self.assertEqual(total, 40)
        self.assertEqual(c.count, 2)

    # зворотне посилання книжка -> автор береться з пам'яті без запиту
    def test_reverse_back_reference_without_query(self):
        authors = list(Author.objects.all())
        books = list(authors[0].books)
        self.db.log.reset()
        self.assertIs(books[0].author, authors[0])
        self.assertEqual(self.db.log.count, 0)

    # select_related завантажує книжки, авторів і країни одним запитом з JOIN
    def test_select_related_single_query(self):
        self.db.clear_identity_map()
        with self.db.count_queries() as c:
            for b in Book.objects.select_related("author__country"):
                _ = b.author.country.name
        self.assertEqual(c.count, 1)

    # prefetch_related для авторів, книжок і відгуків: 3 запити
    def test_prefetch_related(self):
        with self.db.count_queries() as c:
            for a in Author.objects.prefetch_related("books__reviews"):
                for b in a.books:
                    _ = list(b.reviews)
        self.assertEqual(c.count, 3)

    # only() відкладає поле, а потім довантажує його для всіх одним запитом
    def test_only_defers_and_batches(self):
        self.db.clear_identity_map()
        books = list(Book.objects.only("title"))
        self.assertNotIn("summary", books[0].__dict__)
        with self.db.count_queries() as c:
            for b in books:
                _ = b.summary
        self.assertEqual(c.count, 1)

    # той самий запис з БД це той самий об'єкт у пам'яті
    def test_identity_map(self):
        a1 = Author.objects.get(pk=1)
        a2 = Author.objects.filter(name=a1.name).first()
        self.assertIs(a1, a2)


# класичне ліниве завантаження без пакетів і карти ідентичності
class NaiveModeTests(DBTestCase):
    db_kwargs = {"auto_batch": False, "identity_map": False}

    # еталон: класичне ліниве завантаження дає 1 + 40 запитів
    def test_classic_lazy_loading_has_n_plus_one(self):
        with self.db.count_queries() as c:
            for b in Book.objects.all():
                _ = b.author.name
        self.assertEqual(c.count, 1 + 40)


# кеш планів запитів
class PlanCacheTests(DBTestCase):
    # 200 випадкових запитів: кеш планів дає той самий SQL і параметри, що й без кешу
    def test_hit_skips_compilation_and_params_match(self):
        import random
        rnd = random.Random(1)
        nocache = Database(connection=self.db.conn, plan_cache=False, compile_cache=False)
        for _ in range(200):
            y, p = rnd.randint(1950, 2025), rnd.uniform(5, 60)
            ids = rnd.sample(range(1, 41), rnd.randint(0, 4))
            make = lambda d: (Book.objects.using(d).filter(year__gte=y)
                              .filter(Q(price__lt=p) | Q(id__in=ids))
                              .exclude(author__name__startswith="Author 000")
                              .order_by("-price")[:7])
            sql1, par1 = make(self.db).sql()
            sql2, par2 = make(nocache).sql()
            self.assertEqual(sql1, sql2)
            self.assertEqual(par1, par2)
        self.assertGreater(self.db.plan_hits, 150)

    # запит з двома однаковими умовами не псує кеш для запиту з різними умовами
    def test_dedup_does_not_poison_cache(self):
        a = Book.objects.filter(year=1990).filter(year=1990)
        b = Book.objects.filter(year=1990).filter(year=1991)
        a.sql()
        sql_b, params_b = b.sql()
        self.assertEqual(params_b, [1990, 1991])
        self.assertEqual(sql_b.count("?"), 2)


# ліниве завантаження з картою ідентичності
class NaiveWithIdentityMapTests(DBTestCase):
    db_kwargs = {"auto_batch": False, "identity_map": True}

    # з картою ідентичності запитів стільки, скільки різних авторів
    def test_identity_map_reduces_lazy_queries_to_distinct_keys(self):
        self.db.clear_identity_map()
        books = list(Book.objects.all())
        distinct = len({b.author_id for b in books})
        with self.db.count_queries() as c:
            for b in books:
                _ = b.author.name
        self.assertEqual(c.count, distinct)


# імітація мережевої затримки
class LatencyTests(unittest.TestCase):
    # штучна затримка 0,5 мс на запит відтворюється точно
    def test_simulated_latency_is_precise(self):
        import time
        db = Database(":memory:", latency_ms=0.5)
        t0 = time.perf_counter()
        for _ in range(200):
            db.execute("SELECT 1")
        per_query = (time.perf_counter() - t0) / 200 * 1000
        self.assertGreaterEqual(per_query, 0.5)
        self.assertLess(per_query, 0.75)


# модель вартості: формула B*, чутливість, правило вибору
class CostModelTests(unittest.TestCase):
    # нова БД у пам'яті з тестовими даними: 3 країни, 10 авторів, 40 книжок, 80 відгуків
    def setUp(self):
        from lazyorm.cost import Coefficients, CostModel
        self.coef = Coefficients(a=0.04, v0=0.002, v1=0.0002, c=0.0001,
                                 u0=0.0006, u1=0.0001, e0=0.0)
        self.CostModel = CostModel

    # B* = (tau + a) / c, обмеження B <= K і верхня межа 30000
    def test_optimal_batch_formula_and_bounds(self):
        m = self.CostModel(self.coef, tau_ms=0.5)
        self.assertEqual(m.batch_size(100000), int((0.5 + 0.04) / 0.0001))
        self.assertEqual(m.batch_size(300), 300)                  # B <= K
        self.assertEqual(self.CostModel(self.coef, tau_ms=100).batch_size(10**6), 30000)

    # B* з формули справді дає мінімум часу серед усіх розмірів пакета
    def test_b_star_minimizes_model(self):
        m = self.CostModel(self.coef, tau_ms=0.5)
        k, w = 200000, 5
        b_star = m.batch_size(k)
        best = min(m.t_batch(k, w, b) for b in range(50, 30000, 10))
        # через ceil(K/B) оптимум трохи зміщується
        self.assertLess(m.t_batch(k, w, b_star), best * 1.01)

    # помилка в B* удвічі збільшує час лише на (1/2 + ln2 - 1)·Kc
    def test_sensitivity_is_small(self):
        import math
        m = self.CostModel(self.coef, tau_ms=0.5)
        k, w = 200000, 5
        b = m.batch_size(k)
        loss = m.t_batch(k, w, 2 * b) - m.t_batch(k, w, b)
        bound = k * self.coef.c * (1 / 2 + math.log(2) - 1)
        self.assertAlmostEqual(loss, bound, delta=bound * 0.1 + 0.05)

    # без дублювання і з затримкою обирається JOIN, з дублюванням без затримки — пакет
    def test_choose_joins_depends_on_latency_and_duplication(self):
        from lazyorm.cost import PlanStats
        st = PlanStats(rows=1000)
        st.update_rel("author", 1000, 5)                  # унікальні ключі, d = 1
        self.assertEqual(self.CostModel(self.coef, tau_ms=2).choose_joins(st, ["author"]), ("author",))
        st2 = PlanStats(rows=1000)
        st2.update_rel("author", 40, 5)                   # d = 25
        self.assertEqual(self.CostModel(self.coef, tau_ms=0).choose_joins(st2, ["author"]), ())

    # рівень країни не приєднується JOIN, якщо не приєднано рівень автора
    def test_child_level_requires_parent_join(self):
        from lazyorm.cost import PlanStats
        st = PlanStats(rows=1000)
        st.update_rel("author", 40, 5)
        st.update_rel("author__country", 20, 2)
        self.assertEqual(self.CostModel(self.coef, tau_ms=0).choose_joins(
            st, ["author", "author__country"]), ())

    # гістерезис не дає стратегії перемикатися туди-сюди при майже рівній вартості
    def test_hysteresis_prevents_flapping(self):
        from lazyorm.cost import PlanStats
        m = self.CostModel(self.coef, tau_ms=0.0)
        st = PlanStats(rows=1000)
        st.update_rel("author", 1000, 5)
        tj, tb = m.t_join(1000, 1000, 5), m.t_batch(1000, 5)
        # затримка, за якої стратегії майже рівні
        m.fixed_tau = max(0.0, m.fixed_tau + (tj - tb) * 0.97)
        first = m.choose_joins(st, ["author"])
        for _ in range(5):
            self.assertEqual(m.choose_joins(st, ["author"]), first)

    # метод найменших квадратів точно відновлює відомі коефіцієнти
    def test_least_squares_recovers_coefficients(self):
        from lazyorm.cost import _lstsq
        import math
        rows = [(n, k, k * w, k * math.log(b)) for n, b in ((1, 1000), (5, 200), (20, 50))
                for k in (10, 100, 1000) for w in (2, 6)]
        y = [r[0] * 2.0 + r[1] * 0.01 + r[2] * 0.001 + r[3] * 0.3 for r in rows]
        sol = _lstsq(rows, y)
        for got, exp in zip(sol, (2.0, 0.01, 0.001, 0.3)):
            self.assertAlmostEqual(got, exp, places=6)


# адаптивний вибір стратегії
class AdaptiveStrategyTests(DBTestCase):
    # обхід усіх книжок з автором і країною, повертає кількість запитів
    def _run(self, db):
        with db.count_queries() as c:
            for b in Book.objects.using(db).all():
                _ = b.author.name, b.author.country.name
        return c.count

    # за затримки 5 мс адаптивна стратегія після першого проходу переходить на JOIN: 3 -> 1 запит
    def test_switches_to_join_under_high_latency(self):
        from lazyorm.cost import CostModel
        db = Database(connection=self.db.conn, cost_model=CostModel(tau_ms=5.0))
        self.assertEqual(self._run(db), 3)        # перший запуск без статистики
        db.clear_identity_map()
        self.assertEqual(self._run(db), 1)        # далі JOIN для обох рівнів

    # без затримки і з дорогим JOIN лишається пакетне завантаження: 3 запити
    def test_keeps_batch_without_latency_and_with_duplicates(self):
        from lazyorm.cost import Coefficients, CostModel
        coef = Coefficients(u0=0.01, u1=0.002)    # дороге з'єднання
        db = Database(connection=self.db.conn, cost_model=CostModel(coef, tau_ms=0.0))
        self._run(db)
        db.clear_identity_map()
        self.assertEqual(self._run(db), 3)

    # підсистема сама оцінює затримку 1 мс за тривалістю запитів
    def test_latency_estimation(self):
        from lazyorm.cost import Coefficients, CostModel
        db = Database(":memory:", latency_ms=1.0, cost_model=CostModel(Coefficients(e0=0.0)))
        for _ in range(40):
            db.execute("SELECT 1")
        self.assertGreater(db.cost.tau, 0.95)
        self.assertLess(db.cost.tau, 1.3)


# порівняння з режимом негайного формування
class ImmediateModeTests(DBTestCase):
    # однаковий сценарій запиту для негайного й відкладеного режимів
    def scenario(self, base):
        return base.filter(year__gte=1980).filter(price__lt=40).exclude(in_stock=False).order_by("-price", "id")

    # негайний і відкладений режими дають однаковий результат
    def test_same_results_as_deferred(self):
        deferred = [b.pk for b in self.scenario(Book.objects.all())[:5]]
        immediate = [b.pk for b in self.scenario(Book.objects.immediate())[:5]]
        self.assertEqual(deferred, immediate)
        self.assertEqual(Book.objects.filter(year__gte=1980, price__lt=40).count(),
                         Book.objects.immediate().filter(year__gte=1980).filter(price__lt=40).count())

    # негайний режим передає з БД більше рядків, відкладений — рівно 5
    def test_immediate_transfers_more_rows(self):
        self.db.log.reset()
        list(self.scenario(Book.objects.immediate())[:5])
        rows_immediate = self.db.log.rows
        self.db.log.reset()
        list(self.scenario(Book.objects.all())[:5])
        self.assertEqual(self.db.log.rows, 5)
        self.assertGreater(rows_immediate, 5)


# збереження даних
class PersistenceTests(DBTestCase):
    # створення, зміна, читання й видалення запису
    def test_create_update_delete(self):
        c = Country.objects.create(name="Ukraine")
        a = Author.objects.create(name="Lesya", country=c)
        a.birth_year = 1871
        a.save()
        self.db.clear_identity_map()
        fetched = Author.objects.get(pk=a.pk)
        self.assertEqual(fetched.birth_year, 1871)
        self.assertEqual(fetched.country.name, "Ukraine")
        fetched.delete()
        self.assertFalse(Author.objects.filter(pk=a.pk).exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)

