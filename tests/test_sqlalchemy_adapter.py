import os
import sys
import types
import unittest
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import sqlalchemy
    HAVE_SA = True
except ImportError:
    HAVE_SA = False

from lazyorm import Database


@unittest.skipUnless(HAVE_SA, "SQLAlchemy не встановлено")
class RealSQLAlchemyTests(unittest.TestCase):
    def setUp(self):
        from sqlalchemy import ForeignKey, create_engine
        from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship

        class Base(DeclarativeBase):
            pass

        class Country(Base):
            __tablename__ = "sa_countries"
            id: Mapped[int] = mapped_column(primary_key=True)
            name: Mapped[str]
            authors: Mapped[list["Author"]] = relationship(back_populates="country")

        class Author(Base):
            __tablename__ = "sa_authors"
            id: Mapped[int] = mapped_column(primary_key=True)
            name: Mapped[str]
            country_id: Mapped[Optional[int]] = mapped_column(ForeignKey("sa_countries.id"))
            country: Mapped[Optional[Country]] = relationship(back_populates="authors")
            books: Mapped[list["Book"]] = relationship(back_populates="author")

        class Book(Base):
            __tablename__ = "sa_books"
            id: Mapped[int] = mapped_column(primary_key=True)
            title: Mapped[str]
            price: Mapped[float]
            in_stock: Mapped[bool]
            author_id: Mapped[int] = mapped_column(ForeignKey("sa_authors.id"))
            author: Mapped[Author] = relationship(back_populates="books")

        self.engine = create_engine("sqlite://")
        Base.metadata.create_all(self.engine)
        with Session(self.engine) as s:
            cs = [Country(name=f"C{i}") for i in range(3)]
            authors = [Author(name=f"A{i}", country=cs[i % 3]) for i in range(10)]
            s.add_all([Book(title=f"B{i}", price=i * 1.5, in_stock=i % 2 == 0, author=authors[i % 10])
                       for i in range(40)])
            s.commit()
        self.SA = {"Base": Base, "Country": Country, "Author": Author, "Book": Book}

    def test_models_and_batch_loading_through_engine(self):
        from lazyorm.integrations.sqlalchemy import SQLAlchemyAdapter
        ad = SQLAlchemyAdapter(self.SA["Base"], suffix="SA")
        Book, Author = ad.model(self.SA["Book"]), ad.model(self.SA["Author"])
        self.assertEqual(Book._meta.table, "sa_books")
        self.assertIn("author", Book._meta.foreign_keys)
        self.assertIn("books", Author._meta.reverse_relations)
        db = ad.database(self.engine)
        with db.count_queries() as c:
            rows = [(b.title, b.author.name, b.author.country.name, b.in_stock)
                    for b in Book.objects.using(db).order_by("id")]
        self.assertEqual(len(rows), 40)
        self.assertEqual(c.count, 3)                 # книжки + автори + країни
        self.assertIs(rows[0][3], True)
        self.assertEqual(Author.objects.using(db).filter(books__price__gt=50).count(), 6)


# @unittest.skipUnless(HAVE_SA, "використовується справжній SQLAlchemy")
@unittest.skipIf(HAVE_SA, "використовується справжній SQLAlchemy")
class FakeSQLAlchemyTests(unittest.TestCase):
    def setUp(self):
        orm = types.ModuleType("sqlalchemy.orm")
        interfaces = types.ModuleType("sqlalchemy.orm.interfaces")
        interfaces.MANYTOONE, interfaces.ONETOMANY = "MANYTOONE", "ONETOMANY"
        orm.interfaces = interfaces
        sa = types.ModuleType("sqlalchemy")
        sa.orm = orm
        sa.inspect = lambda cls: types.SimpleNamespace(relationships=cls._rels)
        self._saved = {k: sys.modules.get(k) for k in ("sqlalchemy", "sqlalchemy.orm", "sqlalchemy.orm.interfaces")}
        sys.modules.update({"sqlalchemy": sa, "sqlalchemy.orm": orm, "sqlalchemy.orm.interfaces": interfaces})

        def T(py):
            return types.SimpleNamespace(python_type=py)

        class Tbl:
            def __init__(self, name, cols):
                self.name, self.columns = name, cols
                for c in cols:
                    c.table = self

        def col(name, py, pk=False, null=False, fk=None):
            c = types.SimpleNamespace(name=name, key=name, type=T(py), primary_key=pk, nullable=null,
                                      foreign_keys=[])
            c._fk_target = fk
            return c

        class FCountry:
            pass

        class FAuthor:
            pass

        class FBook:
            pass

        FCountry.__table__ = Tbl("f_countries", [col("id", int, pk=True), col("name", str)])
        a_country = col("country_id", int, null=True, fk="f_countries")
        FAuthor.__table__ = Tbl("f_authors", [col("id", int, pk=True), col("name", str), a_country])
        b_author = col("author_id", int, fk="f_authors")
        FBook.__table__ = Tbl("f_books", [col("id", int, pk=True), col("title", str), col("price", float),
                                          col("in_stock", bool), b_author])
        tables = {c.__table__.name: c.__table__ for c in (FCountry, FAuthor, FBook)}
        for cls in (FCountry, FAuthor, FBook):
            for c in cls.__table__.columns:
                if c._fk_target:
                    target_pk = tables[c._fk_target].columns[0]
                    c.foreign_keys = [types.SimpleNamespace(column=target_pk)]

        def rel(key, direction, target, local=None, remote=None):
            return types.SimpleNamespace(key=key, direction=direction,
                                         mapper=types.SimpleNamespace(class_=target),
                                         local_columns=[local] if local else [],
                                         remote_side=[remote] if remote else [])
        FBook._rels = [rel("author", "MANYTOONE", FAuthor, local=b_author)]
        FAuthor._rels = [rel("country", "MANYTOONE", FCountry, local=a_country),
                         rel("books", "ONETOMANY", FBook, remote=b_author)]
        FCountry._rels = [rel("authors", "ONETOMANY", FAuthor, remote=a_country)]
        self.classes = (FCountry, FAuthor, FBook)

    def tearDown(self):
        for k, v in self._saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v

    def test_adapter_builds_working_models(self):
        from lazyorm.integrations.sqlalchemy import SQLAlchemyAdapter
        FCountry, FAuthor, FBook = self.classes
        ad = SQLAlchemyAdapter(list(self.classes), suffix="Fake")
        Country, Author, Book = ad[FCountry], ad[FAuthor], ad[FBook]
        self.assertEqual(Book._meta.table, "f_books")
        self.assertEqual(Book._meta.foreign_keys["author"].column, "author_id")
        self.assertIn("books", Author._meta.reverse_relations)
        self.assertIn("authors", Country._meta.reverse_relations)
        self.assertEqual(type(Book._meta.get_field("in_stock")).__name__, "BooleanField")
        db = Database(":memory:")
        db.create_tables(Country, Author, Book)
        cs = [Country.objects.using(db).create(name=f"C{i}") for i in range(3)]
        au = [Author.objects.using(db).create(name=f"A{i}", country=cs[i % 3]) for i in range(10)]
        for i in range(40):
            Book.objects.using(db).create(title=f"B{i}", price=i * 1.5, in_stock=i % 2 == 0, author=au[i % 10])
        db.clear_identity_map()
        with db.count_queries() as c:
            rows = [(b.author.name, b.author.country.name) for b in Book.objects.using(db).all()]
        self.assertEqual(len(rows), 40)
        self.assertEqual(c.count, 3)
        self.assertEqual(Author.objects.using(db).filter(books__price__gt=50).count(), 6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
