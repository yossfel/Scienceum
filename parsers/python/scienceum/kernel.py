"""The evaluation **kernel**.

The parser (see :mod:`scienceum.parser`) is deliberately *lazy*: it commits to
syntax only and produces a structural AST without computing anything. The kernel
is the stage that gives that AST *meaning* -- it walks the tree and turns it into
a concrete value.

Design in one sentence
----------------------
The kernel is a **tree-walking evaluator** (a.k.a. a "definitional interpreter"):
one recursive function, :meth:`Kernel._eval`, dispatches on the *type* of each
AST node and combines the values of its children. There is no bytecode and no
separate compile pass -- the AST *is* the program.

Why a tree-walker (and not, say, a stack VM)?
* The grammar is tiny and expressions are short (one line of maths), so the
  interpretive overhead is irrelevant.
* The structure of :meth:`_eval` mirrors the structure of :mod:`scienceum.nodes`
  one-to-one, which makes it trivial to keep parser and kernel in step.

What the kernel computes
------------------------
* ``Number``                  -> the Python ``int``/``float`` value.
* ``Symbol``                  -> looked up in the *environment* (variables +
                                 constants); an unknown name is an error.
* ``Add/Sub/Mul/Div/Pow/Neg`` -> the obvious floating-point arithmetic.
* ``Call``                    -> a built-in function applied to its evaluated
                                 arguments (``sin``, ``log``, ``sqrt``, ...).
* ``Group``                   -> the value of the inner expression (parentheses
                                 only affect parsing, never the value).
* ``Tuple`` / ``List``        -> a Python ``tuple`` / ``list`` of element values.
* ``Assignment``              -> evaluates the right-hand side, *binds* it to the
                                 target name in the environment, and returns it,
                                 so ``a = 3`` makes ``a`` usable in later inputs.
* ``Equation``                -> an :class:`EqResult` describing whether the two
                                 sides are (numerically) equal -- the kernel
                                 *checks* equations, it does not *solve* them.

The environment
---------------
A :class:`Kernel` owns a mutable ``env`` dict mapping names to values. It is
seeded with the usual constants (``pi``, ``e``, ``tau``, ``inf``) and is grown by
assignments. Because the instance keeps state between calls, a kernel behaves
like a tiny REPL session::

    k = Kernel()
    k.eval("a = 3")        # -> 3       (binds a)
    k.eval("b = a^2 + 1")  # -> 10      (binds b, using a)
    k.eval("sqrt(b) + a")  # -> 6.162...

Errors
------
Every failure raises :class:`EvalError`, which -- exactly like
:class:`scienceum.errors.ParseError` -- carries the offending node's
:class:`~scienceum.span.Span` and renders a caret-annotated view that points back
into the original source.
"""

from __future__ import annotations

import math
from typing import Callable, Union

from . import nodes
from .nodes import Node
from .span import Span

# A kernel value is either a scalar, a (possibly nested) sequence of scalars,
# a matrix, a user function, or an equation-check result.
Scalar = Union[int, float]
Value = Union[Scalar, tuple, list, "Matrix", "UserFunction", "EqResult"]


# ==========================================================================
# Errors
# ==========================================================================
class EvalError(Exception):
    """Raised when an otherwise well-formed AST cannot be evaluated.

    Mirrors :class:`scienceum.errors.ParseError`: it remembers the ``span`` of
    the sub-expression that went wrong plus (optionally) the ``source`` text, so
    :meth:`render` can show the user precisely where the problem is.
    """

    def __init__(self, message: str, span: Span, source: str | None = None) -> None:
        self.message = message
        self.span = span
        self.source = source
        super().__init__(message)

    def render(self, source: str | None = None) -> str:
        """A caret-annotated view of the failing location (same shape as the
        parser's error rendering, so the two are visually consistent)."""
        source = source if source is not None else self.source
        if source is None:
            return f"EvalError: {self.message}"

        line, col = self.span.line_col(source)
        lines = source.splitlines() or [""]
        text = lines[min(line - 1, len(lines) - 1)]

        width = max(1, self.span.end - self.span.start)
        caret = " " * (col - 1) + "^" + "~" * (width - 1)

        gutter = f"{line} | "
        pad = " " * (len(gutter) - 2) + "| "
        return (
            f"EvalError: {self.message}\n"
            f"  at line {line}, column {col}\n"
            f"{gutter}{text}\n"
            f"{pad}{caret}"
        )

    def __str__(self) -> str:
        return self.render() if self.source is not None else self.message


# ==========================================================================
# Result of checking an equation
# ==========================================================================
class EqResult:
    """The outcome of evaluating ``lhs = rhs``.

    The kernel does not *solve* equations (that needs a symbolic backend); it
    only *checks* the one it was handed by substituting the current environment
    into both sides and comparing the resulting numbers.
    """

    def __init__(self, lhs: Scalar, rhs: Scalar) -> None:
        self.lhs = lhs
        self.rhs = rhs
        self.residual = lhs - rhs  # 0 when the equation holds exactly
        # math.isclose tolerates the rounding error inherent in float maths.
        self.satisfied = math.isclose(lhs, rhs, rel_tol=1e-9, abs_tol=1e-12)

    def __repr__(self) -> str:
        verdict = "satisfied" if self.satisfied else "not satisfied"
        return f"EqResult({self.lhs} == {self.rhs}: {verdict}, residual={self.residual})"

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, EqResult)
            and self.lhs == other.lhs
            and self.rhs == other.rhs
        )


# ==========================================================================
# Matrices and user functions
# ==========================================================================
class Matrix:
    """A dense numeric matrix produced by a ``[a, b; c, d]`` literal.

    The numeric kernel evaluates each entry to a scalar and stores rectangular
    ``rows``. It is a deliberately light value type -- real linear algebra
    (``det``, ``inv``, eigenvalues, …) lives in the symbolic kernel, which maps
    the same literal onto ``sympy.Matrix``.
    """

    def __init__(self, rows: list[list[Scalar]]) -> None:
        self.rows = rows
        self.shape = (len(rows), len(rows[0]) if rows else 0)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Matrix) and self.rows == other.rows

    def __repr__(self) -> str:
        body = "; ".join(", ".join(repr(x) for x in row) for row in self.rows)
        return f"Matrix([{body}])"


class UserFunction:
    """A function defined with ``:=`` (e.g. ``f(x) := x^2``).

    Stores the parameter names and the unevaluated body AST; the kernel calls it
    by binding the arguments to the parameters and evaluating the body.
    """

    def __init__(self, name: str, params: list[str], body: Node) -> None:
        self.name = name
        self.params = params
        self.body = body

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, UserFunction)
            and self.name == other.name
            and self.params == other.params
            and self.body == other.body
        )

    def __repr__(self) -> str:
        return f"UserFunction({self.name}({', '.join(self.params)}))"


# ==========================================================================
# Built-in functions
# ==========================================================================
# Each entry maps a name to ``(callable, arity)``. ``arity`` is the exact number
# of arguments, or ``None`` for variadic functions. Keeping arities explicit lets
# the kernel give a precise "expected N arguments" error instead of a raw
# ``TypeError`` from deep inside ``math``.
def _log(*args: float) -> float:
    # log(x) is natural log; log(x, b) is base-b. Matches Python's math.log.
    return math.log(*args)


_BUILTINS: dict[str, tuple[Callable[..., float], int | None]] = {
    # trigonometry
    "sin": (math.sin, 1),
    "cos": (math.cos, 1),
    "tan": (math.tan, 1),
    "asin": (math.asin, 1),
    "acos": (math.acos, 1),
    "atan": (math.atan, 1),
    "atan2": (math.atan2, 2),
    # hyperbolic
    "sinh": (math.sinh, 1),
    "cosh": (math.cosh, 1),
    "tanh": (math.tanh, 1),
    # exponential / logarithmic
    "exp": (math.exp, 1),
    "log": (_log, None),  # 1 or 2 args
    "ln": (math.log, 1),
    "log2": (math.log2, 1),
    "log10": (math.log10, 1),
    "sqrt": (math.sqrt, 1),
    "cbrt": (lambda x: math.copysign(abs(x) ** (1 / 3), x), 1),
    # rounding / sign / misc
    "abs": (abs, 1),
    "sign": (lambda x: math.copysign(1.0, x) if x else 0.0, 1),
    "floor": (math.floor, 1),
    "ceil": (math.ceil, 1),
    "round": (lambda x: float(round(x)), 1),
    "min": (min, None),
    "max": (max, None),
    "hypot": (math.hypot, None),
    "pow": (math.pow, 2),
    "degrees": (math.degrees, 1),
    "radians": (math.radians, 1),
    "factorial": (lambda x: float(math.factorial(int(x))), 1),
}

# Mathematical constants seeded into every fresh environment.
_CONSTANTS: dict[str, Scalar] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
    "inf": math.inf,
}


# ==========================================================================
# The kernel
# ==========================================================================
class Kernel:
    """A stateful evaluator over Scienceum ASTs.

    The instance holds an environment that persists across :meth:`eval` calls, so
    assignments made in one call are visible in the next.
    """

    def __init__(self, env: dict[str, Scalar] | None = None) -> None:
        # Start from the constants, then layer any caller-provided bindings on
        # top (so a caller can shadow a constant if they really want to).
        self.env: dict[str, Scalar] = dict(_CONSTANTS)
        if env:
            self.env.update(env)
        # User functions defined with ``:=`` (name -> UserFunction). Kept apart
        # from ``env`` so a value binding never collides with a callable.
        self.funcs: dict[str, UserFunction] = {}

    # -- public entry point -------------------------------------------------
    def eval(self, src: str | Node, source: str | None = None) -> Value:
        """Evaluate ``src`` -- either source text or an already-parsed AST.

        Passing text is the common path; passing a ``Node`` is handy when the
        caller already has a tree (e.g. from the visualizer). ``source`` lets the
        caller supply the original text for error rendering when a ``Node`` is
        passed in.
        """
        if isinstance(src, str):
            # Imported lazily so the kernel module has no import-time dependency
            # on the parser package internals (and to avoid any import cycle).
            from .parser import parse

            source = src
            node = parse(src)
        else:
            node = src

        try:
            return self._eval(node)
        except EvalError as err:
            # Attach the source (if we have it) so callers get caret rendering
            # even when they passed a pre-parsed Node plus its text.
            if err.source is None and source is not None:
                err.source = source
            raise

    # -- the dispatcher: one branch per node type ---------------------------
    def _eval(self, node: Node) -> Value:
        """Recursively reduce ``node`` to a value.

        The ``isinstance`` ladder is ordered from most-common (leaves and binary
        operators) to least-common (statements) purely for readability; every
        branch is independent.
        """
        # --- leaves --------------------------------------------------------
        if isinstance(node, nodes.Number):
            return node.value

        if isinstance(node, nodes.Symbol):
            try:
                return self.env[node.name]
            except KeyError:
                raise EvalError(f"undefined symbol {node.name!r}", node.span)

        # --- binary arithmetic --------------------------------------------
        # Sub-expressions are evaluated first, then combined. Each arithmetic
        # branch guards the one runtime fault it can raise (division by zero,
        # domain errors from ``**``) and re-points it at this node's span.
        if isinstance(node, nodes.Add):
            return self._num(node.left) + self._num(node.right)
        if isinstance(node, nodes.Sub):
            return self._num(node.left) - self._num(node.right)
        if isinstance(node, nodes.Mul):
            return self._num(node.left) * self._num(node.right)
        if isinstance(node, nodes.Div):
            denom = self._num(node.right)
            if denom == 0:
                raise EvalError("division by zero", node.span)
            return self._num(node.left) / denom
        if isinstance(node, nodes.Pow):
            base, exp = self._num(node.left), self._num(node.right)
            try:
                result = base ** exp
            except (ValueError, OverflowError) as exc:
                raise EvalError(f"cannot evaluate power: {exc}", node.span)
            # A fractional power of a negative base yields a Python complex; the
            # kernel is real-valued, so reject it with a located error.
            if isinstance(result, complex):
                raise EvalError(
                    "power produced a complex result (negative base, fractional exponent)",
                    node.span,
                )
            return result

        if isinstance(node, nodes.Neg):
            return -self._num(node.operand)

        # --- grouping & sequences -----------------------------------------
        if isinstance(node, nodes.Group):
            return self._eval(node.expr)  # parentheses are value-transparent
        if isinstance(node, nodes.Tuple):
            return tuple(self._eval(e) for e in node.elements)
        if isinstance(node, nodes.List):
            return [self._eval(e) for e in node.elements]
        if isinstance(node, nodes.Matrix):
            return Matrix([[self._num(e) for e in row] for row in node.rows])

        # --- function application -----------------------------------------
        if isinstance(node, nodes.Call):
            return self._eval_call(node)

        # --- statements ----------------------------------------------------
        if isinstance(node, nodes.Assignment):
            value = self._eval(node.value)
            self.env[node.target.name] = value  # the binding side effect
            return value
        if isinstance(node, nodes.FunctionDef):
            fn = UserFunction(node.name, [p.name for p in node.params], node.body)
            self.funcs[node.name] = fn  # the definition side effect
            return fn
        if isinstance(node, nodes.Equation):
            lhs = self._num(node.lhs)
            rhs = self._num(node.rhs)
            return EqResult(lhs, rhs)

        # Should be unreachable while the kernel covers every node class.
        raise EvalError(f"cannot evaluate {type(node).__name__} node", node.span)

    # -- helpers ------------------------------------------------------------
    def _num(self, node: Node) -> Scalar:
        """Evaluate ``node`` and insist the result is a scalar.

        Arithmetic operators and functions only make sense on numbers, so this
        guard turns "tried to add a list" into a clear, located error rather than
        a confusing Python ``TypeError`` later on.
        """
        value = self._eval(node)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return value
        kind = type(value).__name__
        raise EvalError(f"expected a number here, got {kind}", node.span)

    def _eval_call(self, node: nodes.Call) -> Scalar:
        """Apply a function to its evaluated arguments.

        A user function defined with ``:=`` takes precedence over the built-ins,
        so ``f(x) := ...`` then ``f(3)`` calls the user's definition.
        """
        if node.name in self.funcs:
            return self._call_user(self.funcs[node.name], node)

        entry = _BUILTINS.get(node.name)
        if entry is None:
            raise EvalError(f"unknown function {node.name!r}", node.span)
        func, arity = entry

        # Arity check up front so the message names the function, not math's guts.
        if arity is not None and len(node.args) != arity:
            plural = "argument" if arity == 1 else "arguments"
            raise EvalError(
                f"{node.name}() takes {arity} {plural}, got {len(node.args)}",
                node.span,
            )

        args = [self._num(arg) for arg in node.args]
        try:
            return func(*args)
        except (ValueError, ZeroDivisionError, OverflowError) as exc:
            # e.g. sqrt(-1), log(0): surface the domain error at the call's span.
            raise EvalError(f"{node.name}(): {exc}", node.span)

    def _call_user(self, fn: "UserFunction", node: nodes.Call) -> Scalar:
        """Call a ``:=``-defined function: bind args to params, evaluate body."""
        if len(node.args) != len(fn.params):
            plural = "argument" if len(fn.params) == 1 else "arguments"
            raise EvalError(
                f"{fn.name}() takes {len(fn.params)} {plural}, got {len(node.args)}",
                node.span,
            )
        values = [self._num(arg) for arg in node.args]

        # Bind parameters in a temporary scope so the body sees the arguments,
        # then restore any names we shadowed (the kernel has one flat env).
        sentinel = object()
        saved = {p: self.env.get(p, sentinel) for p in fn.params}
        self.env.update(dict(zip(fn.params, values)))
        try:
            result = self._eval(fn.body)
        finally:
            for p, old in saved.items():
                if old is sentinel:
                    self.env.pop(p, None)
                else:
                    self.env[p] = old
        return result


# ==========================================================================
# Convenience: one-shot evaluation
# ==========================================================================
def evaluate(src: str, env: dict[str, Scalar] | None = None) -> Value:
    """Parse and evaluate ``src`` in a throwaway kernel.

        >>> evaluate("2^10")
        1024
        >>> evaluate("a + 1", env={"a": 41})
        42
    """
    return Kernel(env).eval(src)
