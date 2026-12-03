from lazyorm import (BooleanField, FloatField, ForeignKey, IntegerField, Model,
                     TextField)


class Country(Model):
    __tablename__ = "countries"
    name = TextField(unique=True)


class Author(Model):
    __tablename__ = "authors"
    name = TextField()
    birth_year = IntegerField(null=True)
    country = ForeignKey("Country", related_name="authors", null=True)
    bio = TextField(null=True)


class Book(Model):
    __tablename__ = "books"
    title = TextField()
    year = IntegerField()
    price = FloatField()
    in_stock = BooleanField(default=True)
    author = ForeignKey("Author", related_name="books")
    summary = TextField(null=True)


class Review(Model):
    __tablename__ = "reviews"
    book = ForeignKey("Book", related_name="reviews")
    rating = IntegerField()
    text = TextField(null=True)


ALL_MODELS = (Country, Author, Book, Review)


def seed(db, n_countries=10, n_authors=200, books_per_author=25,
         reviews_per_book=2, text_size=200, seed_value=42):
    import random
    rnd = random.Random(seed_value)
    filler = ("lorem ipsum dolor sit amet " * (text_size // 27 + 1))[:text_size]
    with db.transaction():
        countries = [db.save(Country(name=f"Country {i}")) for i in range(n_countries)]
        authors = []
        for i in range(n_authors):
            authors.append(db.save(Author(name=f"Author {i:04d}",
                                          birth_year=1900 + rnd.randint(0, 100),
                                          country=rnd.choice(countries), bio=filler)))
        for a in authors:
            for j in range(books_per_author):
                b = db.save(Book(title=f"Book {a.pk}-{j}", year=1950 + rnd.randint(0, 75),
                                 price=round(rnd.uniform(5, 60), 2), in_stock=rnd.random() > .2,
                                 author=a, summary=filler))
                for _ in range(reviews_per_book):
                    db.save(Review(book=b, rating=rnd.randint(1, 5), text=filler[:60]))
    db.clear_identity_map()
