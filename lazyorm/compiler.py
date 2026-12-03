from __future__ import annotations

from collections import OrderedDict
from typing import List, Tuple

from . import ast as A


# діалекти
class Dialect:
    name = "generic"
    placeholder = "?"
    quote_char = '"'

    def quote(self, ident: str) -> str:
        q = self.quote_char
        return f"{q}{ident.replace(q, q * 2)}{q}"

    def type_for(self, field) -> str:
        return field.sql_type

    def primary_key_clause(self) -> str:
        return "PRIMARY KEY"

    def limit_offset(self, limit, offset) -> str:
        sql = ""
        if limit is not None:
            sql += f" LIMIT {int(limit)}"
        if offset:
            if limit is None:
                sql += " LIMIT -1"
            sql += f" OFFSET {int(offset)}"
        return sql

    def bool_literal(self, value: bool) -> str:
        return "1 = 1" if value else "1 = 0"


class SQLiteDialect(Dialect):
    name = "sqlite"

    def primary_key_clause(self):
        return "PRIMARY KEY AUTOINCREMENT"


class PostgreSQLDialect(Dialect):
    name = "postgresql"
    placeholder = "%s"

    def type_for(self, field):
        if field.primary_key and field.sql_type == "INTEGER":
            return "SERIAL"
        return {"REAL": "DOUBLE PRECISION", "INTEGER": "INTEGER"}.get(field.sql_type, field.sql_type)

    def primary_key_clause(self):
        return "PRIMARY KEY"

    def limit_offset(self, limit, offset):
        sql = ""
        if limit is not None:
            sql += f" LIMIT {int(limit)}"
        if offset:
            sql += f" OFFSET {int(offset)}"
        return sql

    def bool_literal(self, value):
        return "TRUE" if value else "FALSE"


class MySQLDialect(Dialect):
    name = "mysql"
    placeholder = "%s"
    quote_char = "`"

    def primary_key_clause(self):
        return "PRIMARY KEY AUTO_INCREMENT"

    def limit_offset(self, limit, offset):
        sql = ""
        if limit is not None or offset:
            lim = 18446744073709551615 if limit is None else int(limit)
            sql += f" LIMIT {lim}"
            if offset:
                sql += f" OFFSET {int(offset)}"
        return sql


DIALECTS = {d.name: d for d in (SQLiteDialect(), PostgreSQLDialect(), MySQLDialect())}


# компілятор
class SQLCompiler(A.Visitor):
    def __init__(self, dialect: Dialect):
        self.d = dialect
        self.params: List = []

    def compile(self, node: A.Node) -> Tuple[str, list]:
        self.params = []
        sql = node.accept(self)
        return sql, self.params

    def visit_Column(self, n: A.Column):
        return f"{self.d.quote(n.table)}.{self.d.quote(n.name)}"

    def visit_Param(self, n: A.Param):
        self.params.append(n.value)
        return self.d.placeholder

    def visit_Raw(self, n: A.Raw):
        return n.sql

    def visit_BoolConst(self, n: A.BoolConst):
        return self.d.bool_literal(n.value)

    def visit_Comparison(self, n: A.Comparison):
        return f"{n.left.accept(self)} {n.op} {n.right.accept(self)}"

    def visit_In(self, n: A.In):
        if not n.values:
            return self.d.bool_literal(n.negated)
        left = n.expr.accept(self)
        vals = ", ".join(v.accept(self) for v in n.values)
        return f"{left} {'NOT IN' if n.negated else 'IN'} ({vals})"

    def visit_IsNull(self, n: A.IsNull):
        return f"{n.expr.accept(self)} IS {'NOT ' if n.negated else ''}NULL"

    def visit_Between(self, n: A.Between):
        return f"{n.expr.accept(self)} BETWEEN {n.low.accept(self)} AND {n.high.accept(self)}"

    def _bool(self, items, sep):
        parts = []
        for it in items:
            s = it.accept(self)
            parts.append(f"({s})" if isinstance(it, (A.And, A.Or)) else s)
        return f" {sep} ".join(parts)

    def visit_And(self, n: A.And):
        return self._bool(n.items, "AND")

    def visit_Or(self, n: A.Or):
        return self._bool(n.items, "OR")

    def visit_Not(self, n: A.Not):
        return f"NOT ({n.item.accept(self)})"

    def visit_Func(self, n: A.Func):
        return f"{n.name}(" + ", ".join(a.accept(self) for a in n.args) + ")"

    def visit_Aggregate(self, n: A.Aggregate):
        inner = "*" if n.expr is None else n.expr.accept(self)
        return f"{n.func}({inner})"

    def visit_SelectItem(self, n: A.SelectItem):
        s = n.expr.accept(self)
        return f"{s} AS {self.d.quote(n.alias)}" if n.alias else s

    def visit_Join(self, n: A.Join):
        return (f" {n.kind} JOIN {self.d.quote(n.table)} AS {self.d.quote(n.alias)}"
                f" ON {n.on.accept(self)}")

    def visit_OrderBy(self, n: A.OrderBy):
        return n.expr.accept(self) + (" DESC" if n.descending else " ASC")

    def visit_Select(self, n: A.Select):
        cols = ", ".join(c.accept(self) for c in n.columns) or "*"
        sql = "SELECT " + ("DISTINCT " if n.distinct else "") + cols
        sql += f" FROM {self.d.quote(n.table)} AS {self.d.quote(n.alias)}"
        sql += "".join(j.accept(self) for j in n.joins)
        if n.where is not None:
            sql += " WHERE " + n.where.accept(self)
        if n.group_by:
            sql += " GROUP BY " + ", ".join(g.accept(self) for g in n.group_by)
        if n.order_by:
            sql += " ORDER BY " + ", ".join(o.accept(self) for o in n.order_by)
        sql += self.d.limit_offset(n.limit, n.offset)
        return sql


# кеш компіляції SQL
def shape(node):
    if isinstance(node, A.Param):
        return "?"
    if isinstance(node, A.Node):
        vals = []
        for k, v in node.__dict__.items():
            vals.append((k, shape(v)))
        return (type(node).__name__, tuple(vals))
    if isinstance(node, tuple):
        return tuple(shape(x) for x in node)
    return node


class CompileCache:
    def __init__(self, maxsize: int = 512):
        self.maxsize = maxsize
        self._data: "OrderedDict" = OrderedDict()
        self.hits = 0
        self.misses = 0

    def compile(self, node: A.Select, dialect: Dialect):
        key = (dialect.name, shape(node))
        sql = self._data.get(key)
        if sql is not None:
            self.hits += 1
            self._data.move_to_end(key)
            collector = A.ParamCollector()
            node.accept(collector)
            return sql, collector.params
        self.misses += 1
        sql, params = SQLCompiler(dialect).compile(node)
        self._data[key] = sql
        if len(self._data) > self.maxsize:
            self._data.popitem(last=False)
        return sql, params

    def clear(self):
        self._data.clear()
        self.hits = self.misses = 0
