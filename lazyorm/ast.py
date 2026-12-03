from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Optional, Tuple


class Node:
    def accept(self, visitor: "Visitor"):
        method = getattr(visitor, "visit_" + type(self).__name__, None)
        if method is None:
            return visitor.generic_visit(self)
        return method(self)

    def children(self) -> Tuple["Node", ...]:
        return ()


# вирази
@dataclass(frozen=True)
class Column(Node):
    table: str
    name: str


@dataclass(frozen=True)
class Param(Node):
    value: Any = field(compare=True, hash=False)

    def __hash__(self):  # значення може бути нехешованим
        return hash("Param")


@dataclass(frozen=True)
class Raw(Node):
    sql: str


@dataclass(frozen=True)
class Comparison(Node):
    op: str            # =, <>, <, <=, >, >=, LIKE
    left: Node
    right: Node

    def children(self):
        return (self.left, self.right)


@dataclass(frozen=True)
class In(Node):
    expr: Node
    values: Tuple[Node, ...]
    negated: bool = False

    def children(self):
        return (self.expr,) + tuple(self.values)


@dataclass(frozen=True)
class IsNull(Node):
    expr: Node
    negated: bool = False

    def children(self):
        return (self.expr,)


@dataclass(frozen=True)
class Between(Node):
    expr: Node
    low: Node
    high: Node

    def children(self):
        return (self.expr, self.low, self.high)


@dataclass(frozen=True)
class And(Node):
    items: Tuple[Node, ...]

    def children(self):
        return self.items


@dataclass(frozen=True)
class Or(Node):
    items: Tuple[Node, ...]

    def children(self):
        return self.items


@dataclass(frozen=True)
class Not(Node):
    item: Node

    def children(self):
        return (self.item,)


@dataclass(frozen=True)
class BoolConst(Node):
    value: bool


@dataclass(frozen=True)
class Func(Node):
    name: str
    args: Tuple[Node, ...]

    def children(self):
        return self.args


@dataclass(frozen=True)
class Aggregate(Node):
    func: str                  # COUNT, SUM, AVG, MIN, MAX
    expr: Optional[Node]       # None означає *
    alias: str

    def children(self):
        return (self.expr,) if self.expr is not None else ()


# частини запиту
@dataclass(frozen=True)
class SelectItem(Node):
    expr: Node
    alias: Optional[str] = None

    def children(self):
        return (self.expr,)


@dataclass(frozen=True)
class Join(Node):
    kind: str          # INNER або LEFT
    table: str
    alias: str
    on: Node
    path: str = ""     # шлях зв'язку для створення об'єктів

    def children(self):
        return (self.on,)


@dataclass(frozen=True)
class OrderBy(Node):
    expr: Node
    descending: bool = False

    def children(self):
        return (self.expr,)


@dataclass(frozen=True)
class Select(Node):
    table: str
    alias: str
    columns: Tuple[SelectItem, ...] = ()
    joins: Tuple[Join, ...] = ()
    where: Optional[Node] = None
    group_by: Tuple[Node, ...] = ()
    order_by: Tuple[OrderBy, ...] = ()
    limit: Optional[int] = None
    offset: Optional[int] = None
    distinct: bool = False

    def children(self):
        out = list(self.columns) + list(self.joins)
        if self.where is not None:
            out.append(self.where)
        out += list(self.group_by) + list(self.order_by)
        return tuple(out)

    def with_(self, **changes) -> "Select":
        return replace(self, **changes)


# відвідувач
class Visitor:
    def visit(self, node: Node):
        return node.accept(self)

    def generic_visit(self, node: Node):
        for child in node.children():
            child.accept(self)


class ParamCollector(Visitor):
    def __init__(self):
        self.params = []

    def visit_Param(self, node: Param):
        self.params.append(node.value)

    def visit_Select(self, node: Select):
        for item in node.columns:
            item.accept(self)
        for join in node.joins:
            join.accept(self)
        if node.where is not None:
            node.where.accept(self)
        for g in node.group_by:
            g.accept(self)
        for o in node.order_by:
            o.accept(self)


def walk(node: Node):
    stack = [node]
    while stack:
        current = stack.pop()
        yield current
        stack.extend(reversed(current.children()))


def referenced_aliases(node: Optional[Node]) -> set:
    if node is None:
        return set()
    return {n.table for n in walk(node) if isinstance(n, Column)}
