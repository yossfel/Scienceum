"""AST node definitions.

Design goals
------------
* **Lazy / structural only.** Nodes record *what was written*, never a computed
  value. ``2 + 3`` is ``Add(Number(2), Number(3))`` -- it is not folded to 5.
* **Span on every node.** ``node.span`` points back into the source.
* **Clean reprs.** ``repr(node)`` reproduces the spec's notation exactly, e.g.
  ``Add(Symbol("x"), Mul(Number(2), Symbol("y")))``. Spans are intentionally
  omitted from ``repr`` so trees stay readable and easy to assert against.
* **Easy to walk.** ``node.children`` exposes child nodes so a later visitor /
  compiler (SymPy, SciPy, NumPy backends) can traverse without special-casing.

``__eq__`` compares structure only (spans are ignored) which keeps tests and
later rewrite passes simple.
"""

from __future__ import annotations

from typing import Union

from .span import Span

Numeric = Union[int, float]


class Node:
    """Base class for every AST node."""

    span: Span

    @property
    def children(self) -> list["Node"]:
        return []

    # Structural equality (span-independent). Subclasses define ``_key``.
    def _key(self):  # pragma: no cover - overridden
        raise NotImplementedError

    def __eq__(self, other: object) -> bool:
        return type(self) is type(other) and self._key() == other._key()  # type: ignore[attr-defined]

    def __hash__(self) -> int:
        return hash((type(self).__name__, self._key()))


# --------------------------------------------------------------------------
# Leaves
# --------------------------------------------------------------------------
class Number(Node):
    """A numeric literal. ``value`` is ``int`` or ``float``; ``raw`` keeps the
    original text so no precision/notation is lost before the backend stage."""

    def __init__(self, value: Numeric, span: Span, raw: str | None = None) -> None:
        self.value = value
        self.raw = raw if raw is not None else repr(value)
        self.span = span

    def _key(self):
        return (self.value,)

    def __repr__(self) -> str:
        return f"Number({self.value!r})"


class Symbol(Node):
    """Any non-numeric identifier that is not a reserved keyword."""

    def __init__(self, name: str, span: Span) -> None:
        self.name = name
        self.span = span

    def _key(self):
        return (self.name,)

    def __repr__(self) -> str:
        return f'Symbol("{self.name}")'


# --------------------------------------------------------------------------
# Operators
# --------------------------------------------------------------------------
class BinOp(Node):
    """Base for binary operators. Concrete classes give the repr its name."""

    def __init__(self, left: Node, right: Node, span: Span) -> None:
        self.left = left
        self.right = right
        self.span = span

    @property
    def children(self) -> list[Node]:
        return [self.left, self.right]

    def _key(self):
        return (self.left, self.right)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.left!r}, {self.right!r})"


class Add(BinOp):
    pass


class Sub(BinOp):
    pass


class Mul(BinOp):
    pass


class Div(BinOp):
    pass


class Pow(BinOp):
    pass


class Neg(Node):
    """Unary minus."""

    def __init__(self, operand: Node, span: Span) -> None:
        self.operand = operand
        self.span = span

    @property
    def children(self) -> list[Node]:
        return [self.operand]

    def _key(self):
        return (self.operand,)

    def __repr__(self) -> str:
        return f"Neg({self.operand!r})"


# --------------------------------------------------------------------------
# Compound forms
# --------------------------------------------------------------------------
class Call(Node):
    """A function application, e.g. ``sin(x)`` or ``f(x, y)``."""

    def __init__(self, name: str, args: list[Node], span: Span) -> None:
        self.name = name
        self.args = args
        self.span = span

    @property
    def children(self) -> list[Node]:
        return list(self.args)

    def _key(self):
        return (self.name, tuple(self.args))

    def __repr__(self) -> str:
        return f'Call("{self.name}", {self.args!r})'


class Group(Node):
    """An explicitly parenthesized expression: ``( expr )``.

    Kept as its own node (rather than transparently unwrapped) so later stages
    can see where the author inserted grouping -- useful for faithful
    re-rendering and for disambiguating implicit multiplication.
    """

    def __init__(self, expr: Node, span: Span) -> None:
        self.expr = expr
        self.span = span

    @property
    def children(self) -> list[Node]:
        return [self.expr]

    def _key(self):
        return (self.expr,)

    def __repr__(self) -> str:
        return f"Group({self.expr!r})"


class Tuple(Node):
    """A parenthesized, comma-separated sequence: ``(x, y)`` or ``()``."""

    def __init__(self, elements: list[Node], span: Span) -> None:
        self.elements = elements
        self.span = span

    @property
    def children(self) -> list[Node]:
        return list(self.elements)

    def _key(self):
        return (tuple(self.elements),)

    def __repr__(self) -> str:
        return f"Tuple({self.elements!r})"


class List(Node):
    """A bracketed, comma-separated sequence: ``[x, y]`` or ``[]``."""

    def __init__(self, elements: list[Node], span: Span) -> None:
        self.elements = elements
        self.span = span

    @property
    def children(self) -> list[Node]:
        return list(self.elements)

    def _key(self):
        return (tuple(self.elements),)

    def __repr__(self) -> str:
        return f"List({self.elements!r})"


class Matrix(Node):
    """A bracketed grid with ``;`` row separators: ``[1, 2; 3, 4]``.

    ``rows`` is a list of rows, each a list of element nodes. A bracketed
    sequence with no ``;`` stays a :class:`List`; the presence of at least one
    ``;`` makes it a ``Matrix``. The parser guarantees every row has the same
    length, so ``rows`` is rectangular.
    """

    def __init__(self, rows: list[list[Node]], span: Span) -> None:
        self.rows = rows
        self.span = span

    @property
    def children(self) -> list[Node]:
        return [e for row in self.rows for e in row]

    def _key(self):
        return (tuple(tuple(row) for row in self.rows),)

    def __repr__(self) -> str:
        return f"Matrix({self.rows!r})"


# --------------------------------------------------------------------------
# Statements
# --------------------------------------------------------------------------
class Equation(Node):
    """``lhs = rhs`` where ``lhs`` is *not* a bare symbol."""

    def __init__(self, lhs: Node, rhs: Node, span: Span) -> None:
        self.lhs = lhs
        self.rhs = rhs
        self.span = span

    @property
    def children(self) -> list[Node]:
        return [self.lhs, self.rhs]

    def _key(self):
        return (self.lhs, self.rhs)

    def __repr__(self) -> str:
        return f"Equation({self.lhs!r}, {self.rhs!r})"


class Assignment(Node):
    """``target = value`` where ``target`` is a bare symbol."""

    def __init__(self, target: Symbol, value: Node, span: Span) -> None:
        self.target = target
        self.value = value
        self.span = span

    @property
    def children(self) -> list[Node]:
        return [self.target, self.value]

    def _key(self):
        return (self.target, self.value)

    def __repr__(self) -> str:
        return f"Assignment({self.target!r}, {self.value!r})"


class FunctionDef(Node):
    """A user function definition: ``f(x) := x^2``.

    Distinct from :class:`Assignment` (which uses ``=``): the ``:=`` operator
    introduces a *callable*. ``params`` are the bare symbols of the signature
    and ``body`` is the (unevaluated) defining expression.
    """

    def __init__(self, name: str, params: list[Symbol], body: Node, span: Span) -> None:
        self.name = name
        self.params = params
        self.body = body
        self.span = span

    @property
    def children(self) -> list[Node]:
        return [*self.params, self.body]

    def _key(self):
        return (self.name, tuple(self.params), self.body)

    def __repr__(self) -> str:
        params = ", ".join(repr(p) for p in self.params)
        return f'FunctionDef("{self.name}", [{params}], {self.body!r})'


def walk(node: Node):
    """Yield ``node`` and all descendants, depth-first (pre-order)."""
    yield node
    for child in node.children:
        yield from walk(child)
