from __future__ import annotations

from typing import Tuple

LOOKUPS = {
    "exact": "=", "ne": "<>", "gt": ">", "gte": ">=", "lt": "<", "lte": "<=",
    "in": "IN", "notin": "NOT IN", "isnull": "IS NULL", "between": "BETWEEN",
    "contains": "LIKE", "icontains": "LIKE", "startswith": "LIKE",
    "endswith": "LIKE",
}


class F:
    def __init__(self, path: str):
        self.path = path

    def __repr__(self):
        return f"F({self.path!r})"


class Q:
    AND, OR = "AND", "OR"

    def __init__(self, *children, _connector: str = "AND", _negated: bool = False, **lookups):
        self.children: Tuple = tuple(children) + tuple(sorted(lookups.items()))
        self.connector = _connector
        self.negated = _negated

    def _combine(self, other: "Q", conn: str) -> "Q":
        if not isinstance(other, Q):
            raise TypeError(other)
        return Q(self, other, _connector=conn)

    def __and__(self, other):
        return self._combine(other, Q.AND)

    def __or__(self, other):
        return self._combine(other, Q.OR)

    def __invert__(self):
        return Q(self, _negated=True)

    def __repr__(self):
        inner = f" {self.connector} ".join(map(repr, self.children))
        return ("NOT " if self.negated else "") + f"({inner})"


def split_lookup(key: str):
    parts = key.split("__")
    if len(parts) > 1 and parts[-1] in LOOKUPS:
        return parts[:-1], parts[-1]
    return parts, "exact"
