"""The **symbolic kernel** -- a CAS backend over the Scienceum AST.

Where :mod:`scienceum.kernel` is a *numeric* tree-walker (it reduces an AST to a
``float``), this kernel reduces the same AST to a **SymPy object** and then lets
you act on it symbolically or numerically:

* **Symbolic by default.** A bare expression becomes an exact SymPy expression
  (``sqrt(2)`` stays ``sqrt(2)``, ``1/3`` stays ``1/3``). Ask for the number
  explicitly with ``N(expr)`` / ``evalf(expr)``.
* **Calculus** -- ``diff``, ``integrate``, ``limit``, ``series``.
* **Algebra** -- ``simplify``, ``expand``, ``factor``, ``together``, ``apart``,
  ``cancel``, ``trigsimp``, ``subs`` ...
* **Equation solving.** ``solve(expr, x)`` solves ``expr = 0`` symbolically with
  SymPy and **falls back to SciPy** (a numeric root scan) when SymPy can't and a
  single variable is involved. ``nsolve(expr, x, guess)`` *always* solves
  numerically with SciPy from an initial guess.
* **Differential equations.** ``dsolve(...)`` (ODEs) and ``pdsolve(...)`` (PDEs)
  via SymPy. An identifier applied to arguments that is *not* a known function --
  e.g. ``y(x)`` -- is treated as a SymPy *undefined function*, which is exactly
  what ODE/PDE input needs.
* **Plotting.** ``plot(expr, (x, a, b))`` renders with matplotlib to a PNG and
  returns the (relative) filename. Successive ``plot`` / ``parametric`` /
  ``scatter`` calls **accumulate onto one shared figure** until ``separate``
  starts a fresh one. ``contour`` and ``plot3d`` render 2-variable expressions as
  standalone figures.

How it works
------------
The heart is :meth:`SymbolicKernel._convert` -- a recursive AST -> SymPy
translator that mirrors the node types one-to-one (the same tree-walking shape as
the numeric kernel). Function-style nodes are dispatched in three tiers:

1. **commands** (``solve``, ``diff``, ``plot`` ...) -- handled specially because
   their arguments aren't plain expressions (ranges like ``(x, 0, 1)``, variable
   lists, an initial guess);
2. **known math functions** (``sin``, ``log`` ...) -- mapped to their SymPy
   counterparts;
3. **anything else** -- an *undefined function application* ``Function(name)(...)``
   so ``y(x)`` works in differential equations.

A note on the grammar
----------------------
The parser only produces an ``Equation`` node at the *top level* of a statement
(``=`` is not allowed inside a function-call argument). So inside a call you pass
expressions using the standard "= 0" convention: solve ``x^2 = 1`` by writing
``solve(x^2 - 1, x)``.

SymPy is required; SciPy / NumPy / matplotlib are imported lazily and are only
needed for ``nsolve`` / numeric ``solve`` fallback / ``plot``.
"""

from __future__ import annotations

import functools
import os
from typing import Any

try:
    import sympy as sp
except ImportError as exc:  # pragma: no cover - environment-dependent
    raise ImportError(
        "scienceum.symbolic needs SymPy (and SciPy + matplotlib for nsolve/plot). "
        "Install with:  pip install sympy scipy numpy matplotlib"
    ) from exc

from . import nodes
from .kernel import EvalError
from .nodes import Node
from .parser import parse_program

# Output file for plots. Deliberately a *relative* name so no absolute path
# (which would contain the user's home directory) is ever surfaced or committed.
PLOT_FILENAME = "scienceum_plot.png"


class SymbolicError(EvalError):
    """A symbolic-evaluation failure.

    Subclasses :class:`scienceum.kernel.EvalError` purely to reuse its
    span-aware, caret-annotated :meth:`render`, so symbolic and numeric errors
    look identical to the caller.
    """


# --------------------------------------------------------------------------
# Name tables
# --------------------------------------------------------------------------
# Identifiers that resolve to SymPy constants rather than free symbols.
_CONSTANTS: dict[str, Any] = {
    "pi": sp.pi,
    "e": sp.E,
    "E": sp.E,
    "tau": 2 * sp.pi,
    "oo": sp.oo,
    "inf": sp.oo,
    "I": sp.I,
}

# Known mathematical functions -> their SymPy implementation. Anything not here
# (and not a command) is treated as an undefined function (good for ODE/PDE).
_FUNCTIONS: dict[str, Any] = {
    "sin": sp.sin, "cos": sp.cos, "tan": sp.tan,
    "asin": sp.asin, "acos": sp.acos, "atan": sp.atan, "atan2": sp.atan2,
    "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh,
    "exp": sp.exp, "log": sp.log, "ln": sp.log,
    "log2": lambda x: sp.log(x, 2), "log10": lambda x: sp.log(x, 10),
    "sqrt": sp.sqrt, "cbrt": sp.cbrt,
    "abs": sp.Abs, "sign": sp.sign, "floor": sp.floor, "ceil": sp.ceiling,
    "factorial": sp.factorial, "gamma": sp.gamma, "erf": sp.erf,
    "Min": sp.Min, "Max": sp.Max, "min": sp.Min, "max": sp.Max,
}

# Single-argument algebraic rewriters, all dispatched through one handler.
_TRANSFORMS = (
    "simplify", "expand", "factor", "together", "apart", "cancel",
    "trigsimp", "radsimp", "powsimp", "logcombine", "expand_trig", "nsimplify",
)


# ==========================================================================
# The kernel
# ==========================================================================
class SymbolicKernel:
    """A stateful, SymPy-backed evaluator over Scienceum ASTs.

    Like the numeric :class:`~scienceum.kernel.Kernel`, it owns an environment
    that persists across :meth:`eval` calls, so an assignment in one call is
    visible in the next -- but here the bound values are SymPy expressions.
    """

    def __init__(self) -> None:
        # name -> SymPy expression. Starts empty; constants are resolved on the
        # fly in _convert (so a user is still free to use ``e`` as a symbol-y
        # name only if they avoid the constant meaning -- we keep it simple and
        # treat the names in _CONSTANTS as constants).
        self.env: dict[str, Any] = {}

        # name -> SymPy Lambda for user functions defined with ``:=``.
        self.userfuncs: dict[str, Any] = {}

        # The shared matplotlib figure/axes that 2D plots accumulate onto.
        # ``None`` means "no figure yet": the next plot creates one. ``separate``
        # closes it and resets these to ``None`` so the following plot starts
        # fresh. (Created lazily so importing matplotlib only happens on a plot.)
        self._fig: Any = None
        self._ax: Any = None

        # The command table: name -> handler(args_nodes, span). Built per
        # instance so the handlers can close over ``self`` (and thus the env).
        self._commands = {
            "N": self._cmd_evalf, "evalf": self._cmd_evalf,
            "diff": self._cmd_diff, "integrate": self._cmd_integrate,
            "limit": self._cmd_limit, "series": self._cmd_series,
            "subs": self._cmd_subs,
            "solve": self._cmd_solve, "nsolve": self._cmd_nsolve,
            "dsolve": self._cmd_dsolve, "pdsolve": self._cmd_pdsolve,
            "plot": self._cmd_plot, "parametric": self._cmd_parametric,
            "scatter": self._cmd_scatter, "contour": self._cmd_contour,
            "plot3d": self._cmd_plot3d, "separate": self._cmd_separate,
            # linear algebra on matrix literals ``[a, b; c, d]``
            "det": self._cmd_det, "inv": self._cmd_inv,
            "transpose": self._cmd_transpose, "eigenvals": self._cmd_eigenvals,
            "eye": self._cmd_eye, "zeros": self._cmd_zeros, "ones": self._cmd_ones,
        }
        for name in _TRANSFORMS:
            self._commands[name] = functools.partial(self._cmd_transform, name)

    # -- public entry point -------------------------------------------------
    def eval(self, src: str) -> Any:
        """Parse and evaluate ``src``; return the result of its **last** line.

        A cell may hold several statements on separate lines. Each is evaluated
        in order against the shared session (so an assignment on one line is
        visible to the next, and successive plots accumulate); the value of the
        final line is returned, just like a Jupyter / Pluto cell. A single line
        behaves exactly as before.
        """
        statements = parse_program(src)  # may raise ParseError -- let it propagate
        result: Any = None
        for node in statements:
            result = self._eval_statement(node)
        return result

    def _eval_statement(self, node: Node) -> Any:
        """Evaluate one parsed statement.

        * ``Assignment`` binds the (converted) value and returns it.
        * ``FunctionDef`` (``f(x) := ...``) defines a function.
        * a bare ``separate`` is the plotting directive (a new figure).
        * ``Equation`` becomes a ``sympy.Eq`` (use ``solve`` to actually solve);
          everything else is converted to its SymPy form.
        """
        # ``separate`` on its own line is a plotting directive, not a variable:
        # it closes the running figure so the next plot starts a fresh one.
        if isinstance(node, nodes.Symbol) and node.name == "separate":
            return self._separate()
        if isinstance(node, nodes.Assignment):
            value = self._convert(node.value)
            self.env[node.target.name] = value
            return value
        if isinstance(node, nodes.FunctionDef):
            return self._define_function(node)
        return self._convert(node)

    def _define_function(self, node: nodes.FunctionDef) -> Any:
        """Bind ``f(x) := body`` as a SymPy ``Lambda`` and return it.

        The body is converted with the parameters treated as plain symbols
        (any same-named binding in ``env`` is ignored for the duration), so the
        definition is closed over its arguments rather than today's values.
        """
        params = tuple(sp.Symbol(p.name) for p in node.params)
        shadowed = {p.name: self.env.pop(p.name) for p in node.params if p.name in self.env}
        try:
            body = self._convert(node.body)
        finally:
            self.env.update(shadowed)
        lam = sp.Lambda(params, body)
        self.userfuncs[node.name] = lam
        return lam

    # -- the AST -> SymPy translator ---------------------------------------
    def _convert(self, node: Node) -> Any:
        """Recursively translate an AST node into a SymPy object.

        The branch order matches :class:`scienceum.nodes` exactly so the mapping
        stays easy to verify against the parser.
        """
        # --- leaves --------------------------------------------------------
        if isinstance(node, nodes.Number):
            # Preserve exactness: integers become Integer (so ``1/3`` stays a
            # Rational); decimals/scientific become Float from the raw text.
            raw = node.raw
            if "." not in raw and "e" not in raw and "E" not in raw:
                return sp.Integer(int(node.value))
            return sp.Float(raw)

        if isinstance(node, nodes.Symbol):
            if node.name in self.env:
                return self.env[node.name]
            if node.name in _CONSTANTS:
                return _CONSTANTS[node.name]
            return sp.Symbol(node.name)

        # --- arithmetic ----------------------------------------------------
        if isinstance(node, nodes.Add):
            return self._convert(node.left) + self._convert(node.right)
        if isinstance(node, nodes.Sub):
            return self._convert(node.left) - self._convert(node.right)
        if isinstance(node, nodes.Mul):
            return self._convert(node.left) * self._convert(node.right)
        if isinstance(node, nodes.Div):
            return self._convert(node.left) / self._convert(node.right)
        if isinstance(node, nodes.Pow):
            return self._convert(node.left) ** self._convert(node.right)
        if isinstance(node, nodes.Neg):
            return -self._convert(node.operand)

        # --- grouping & sequences -----------------------------------------
        if isinstance(node, nodes.Group):
            return self._convert(node.expr)
        if isinstance(node, nodes.List):
            # Lists are used both as plain data and as systems of equations.
            return [self._convert(e) for e in node.elements]
        if isinstance(node, nodes.Tuple):
            return tuple(self._convert(e) for e in node.elements)
        if isinstance(node, nodes.Matrix):
            # ``[a, b; c, d]`` -> a SymPy Matrix, ready for det/inv/eigenvals
            # and ordinary matrix arithmetic (``A*B``, ``A + B``).
            return sp.Matrix([[self._convert(e) for e in row] for row in node.rows])

        # --- statements as sub-values -------------------------------------
        if isinstance(node, nodes.Equation):
            return sp.Eq(self._convert(node.lhs), self._convert(node.rhs))
        if isinstance(node, nodes.Assignment):
            raise SymbolicError("assignment is only valid as a whole statement", node.span)
        if isinstance(node, nodes.FunctionDef):
            raise SymbolicError("a ':=' definition is only valid as a whole statement", node.span)

        # --- function / command application -------------------------------
        if isinstance(node, nodes.Call):
            return self._convert_call(node)

        raise SymbolicError(f"cannot convert {type(node).__name__} node", node.span)

    def _convert_call(self, node: nodes.Call) -> Any:
        """Dispatch a ``name(args...)`` node across the three tiers."""
        name = node.name

        # Tier 1: commands (need the raw arg nodes, not pre-converted values).
        handler = self._commands.get(name)
        if handler is not None:
            return handler(node.args, node.span)

        # Tier 1.5: user functions defined with ``:=`` (override built-ins).
        lam = self.userfuncs.get(name)
        if lam is not None:
            args = [self._convert(a) for a in node.args]
            if len(args) != len(lam.variables):
                raise SymbolicError(
                    f"{name}() takes {len(lam.variables)} argument(s), got {len(args)}",
                    node.span,
                )
            return lam(*args)

        # Tier 2: known math functions.
        if name in _FUNCTIONS:
            args = [self._convert(a) for a in node.args]
            try:
                return _FUNCTIONS[name](*args)
            except (TypeError, ValueError) as exc:
                raise SymbolicError(f"{name}(): {exc}", node.span)

        # Tier 3: undefined function application, e.g. y(x) in an ODE.
        return sp.Function(name)(*[self._convert(a) for a in node.args])

    # ----------------------------------------------------------------------
    # Command handlers. Each receives the *raw* argument nodes plus the call's
    # span (for error reporting) and returns a SymPy object.
    # ----------------------------------------------------------------------
    def _arity(self, name: str, args: list[Node], lo: int, hi: int, span) -> None:
        """Validate that ``len(args)`` is within ``[lo, hi]`` (hi may be inf)."""
        if not (lo <= len(args) <= hi):
            want = f"{lo}" if lo == hi else (f"{lo}+" if hi == float("inf") else f"{lo}-{hi}")
            raise SymbolicError(
                f"{name}() expects {want} argument(s), got {len(args)}", span
            )

    def _symbol(self, node: Node) -> sp.Symbol:
        """Convert ``node`` and insist it is a bare SymPy symbol (for the
        'which variable?' arguments of diff/solve/limit/...)."""
        value = self._convert(node)
        if not isinstance(value, sp.Symbol):
            raise SymbolicError("expected a variable name here", node.span)
        return value

    # --- numeric value -----------------------------------------------------
    def _cmd_evalf(self, args: list[Node], span) -> Any:
        """``N(expr [, digits])`` / ``evalf`` -- the numerical value of expr."""
        self._arity("N", args, 1, 2, span)
        expr = self._convert(args[0])
        digits = int(self._convert(args[1])) if len(args) == 2 else 15
        return sp.N(expr, digits)

    # --- calculus ----------------------------------------------------------
    def _cmd_diff(self, args: list[Node], span) -> Any:
        """``diff(expr, x [, n])`` -- the n-th derivative of expr w.r.t. x."""
        self._arity("diff", args, 2, 3, span)
        expr = self._convert(args[0])
        var = self._symbol(args[1])
        order = int(self._convert(args[2])) if len(args) == 3 else 1
        return sp.diff(expr, var, order)

    def _cmd_integrate(self, args: list[Node], span) -> Any:
        """``integrate(expr, x)`` (indefinite) or ``integrate(expr, (x, a, b))``
        (definite, when the second argument is a 3-tuple)."""
        self._arity("integrate", args, 2, 2, span)
        expr = self._convert(args[0])
        spec = args[1]
        if isinstance(spec, nodes.Tuple) and len(spec.elements) == 3:
            var = self._symbol(spec.elements[0])
            a = self._convert(spec.elements[1])
            b = self._convert(spec.elements[2])
            return sp.integrate(expr, (var, a, b))
        return sp.integrate(expr, self._symbol(spec))

    def _cmd_limit(self, args: list[Node], span) -> Any:
        """``limit(expr, x, x0)`` -- the limit of expr as x -> x0."""
        self._arity("limit", args, 3, 3, span)
        return sp.limit(self._convert(args[0]), self._symbol(args[1]), self._convert(args[2]))

    def _cmd_series(self, args: list[Node], span) -> Any:
        """``series(expr, x [, x0 [, n]])`` -- Taylor series (default x0=0, n=6)."""
        self._arity("series", args, 2, 4, span)
        expr = self._convert(args[0])
        var = self._symbol(args[1])
        x0 = self._convert(args[2]) if len(args) >= 3 else sp.Integer(0)
        n = int(self._convert(args[3])) if len(args) == 4 else 6
        return sp.series(expr, var, x0, n)

    def _cmd_subs(self, args: list[Node], span) -> Any:
        """``subs(expr, x, value)`` -- substitute value for x in expr."""
        self._arity("subs", args, 3, 3, span)
        expr = self._convert(args[0])
        return expr.subs(self._convert(args[1]), self._convert(args[2]))

    def _cmd_transform(self, name: str, args: list[Node], span) -> Any:
        """Any single-argument rewriter: ``simplify``/``expand``/``factor``/..."""
        self._arity(name, args, 1, 1, span)
        return getattr(sp, name)(self._convert(args[0]))

    # --- linear algebra ----------------------------------------------------
    def _matrix_arg(self, node: Node, where: str, span) -> "sp.Matrix":
        """Convert ``node`` and insist it is a SymPy Matrix (for det/inv/...)."""
        value = self._convert(node)
        if not isinstance(value, sp.MatrixBase):
            raise SymbolicError(f"{where} expects a matrix like [1, 2; 3, 4]", span)
        return value

    def _cmd_det(self, args: list[Node], span) -> Any:
        """``det(M)`` -- the determinant of a square matrix."""
        self._arity("det", args, 1, 1, span)
        return self._matrix_arg(args[0], "det()", span).det()

    def _cmd_inv(self, args: list[Node], span) -> Any:
        """``inv(M)`` -- the inverse of a square matrix."""
        self._arity("inv", args, 1, 1, span)
        try:
            return self._matrix_arg(args[0], "inv()", span).inv()
        except (ValueError, sp.matrices.common.NonInvertibleMatrixError) as exc:
            raise SymbolicError(f"inv(): {exc}", span)

    def _cmd_transpose(self, args: list[Node], span) -> Any:
        """``transpose(M)`` -- the transpose of a matrix."""
        self._arity("transpose", args, 1, 1, span)
        return self._matrix_arg(args[0], "transpose()", span).T

    def _cmd_eigenvals(self, args: list[Node], span) -> Any:
        """``eigenvals(M)`` -- a list of eigenvalues (with multiplicity)."""
        self._arity("eigenvals", args, 1, 1, span)
        eig = self._matrix_arg(args[0], "eigenvals()", span).eigenvals()
        return [val for val, mult in eig.items() for _ in range(mult)]

    def _cmd_eye(self, args: list[Node], span) -> Any:
        """``eye(n)`` -- the n x n identity matrix."""
        self._arity("eye", args, 1, 1, span)
        return sp.eye(int(self._convert(args[0])))

    def _cmd_zeros(self, args: list[Node], span) -> Any:
        """``zeros(n)`` / ``zeros(rows, cols)`` -- a matrix of zeros."""
        self._arity("zeros", args, 1, 2, span)
        dims = [int(self._convert(a)) for a in args]
        return sp.zeros(*dims)

    def _cmd_ones(self, args: list[Node], span) -> Any:
        """``ones(n)`` / ``ones(rows, cols)`` -- a matrix of ones."""
        self._arity("ones", args, 1, 2, span)
        dims = [int(self._convert(a)) for a in args]
        return sp.ones(*dims)

    # --- equation solving --------------------------------------------------
    def _cmd_solve(self, args: list[Node], span) -> Any:
        """``solve(expr [, var(s)])`` -- solve ``expr = 0`` symbolically.

        Strategy: try SymPy. If SymPy returns nothing (or raises
        ``NotImplementedError``) **and** the problem reduces to a single
        variable, fall back to a SciPy numeric root scan -- this is the "solve
        numerically when it can't be solved symbolically" behaviour.
        """
        self._arity("solve", args, 1, float("inf"), span)
        target = self._convert(args[0])
        sym_args = [self._convert(a) for a in args[1:]]

        try:
            solutions = sp.solve(target, *sym_args)
        except NotImplementedError:
            solutions = []

        if solutions:
            return solutions

        # --- numeric fallback (SciPy) -------------------------------------
        symbol = self._sole_symbol(target, sym_args)
        if symbol is None:
            return solutions  # multi-variable / no clear variable: nothing to do
        expr0 = target.lhs - target.rhs if isinstance(target, sp.Equality) else target
        return self._numeric_roots(expr0, symbol, span)

    def _cmd_nsolve(self, args: list[Node], span) -> Any:
        """``nsolve(expr, x, guess)`` -- a numeric root of ``expr = 0`` near
        ``guess``, found with SciPy (``scipy.optimize.fsolve``)."""
        self._arity("nsolve", args, 3, 3, span)
        target = self._convert(args[0])
        var = self._symbol(args[1])
        guess = float(self._convert(args[2]))
        expr0 = target.lhs - target.rhs if isinstance(target, sp.Equality) else target

        import numpy as np
        from scipy.optimize import fsolve

        f = sp.lambdify(var, expr0, "numpy")
        root, info, ier, msg = fsolve(f, guess, full_output=True)
        if ier != 1:
            raise SymbolicError(f"nsolve did not converge: {msg.strip()}", span)
        return sp.Float(np.real_if_close(root[0]).item())

    # --- differential equations -------------------------------------------
    def _cmd_dsolve(self, args: list[Node], span) -> Any:
        """``dsolve(ode [, y(x)])`` -- solve an ODE symbolically (``ode = 0``)."""
        self._arity("dsolve", args, 1, 2, span)
        ode = self._convert(args[0])
        try:
            if len(args) == 2:
                return sp.dsolve(ode, self._convert(args[1]))
            return sp.dsolve(ode)
        except (NotImplementedError, ValueError) as exc:
            raise SymbolicError(f"dsolve: {exc}", span)

    def _cmd_pdsolve(self, args: list[Node], span) -> Any:
        """``pdsolve(pde [, f(x, y)])`` -- solve a PDE symbolically."""
        self._arity("pdsolve", args, 1, 2, span)
        pde = self._convert(args[0])
        try:
            if len(args) == 2:
                return sp.pdsolve(pde, self._convert(args[1]))
            return sp.pdsolve(pde)
        except (NotImplementedError, ValueError) as exc:
            raise SymbolicError(f"pdsolve: {exc}", span)

    # --- plotting ----------------------------------------------------------
    # The 2D family (``plot``/``parametric``/``scatter``) draws onto a *shared*
    # axes so consecutive calls overlay; ``separate`` resets it. ``contour`` and
    # ``plot3d`` are whole-canvas plots and always render their own figure.
    def _pyplot(self):
        """Import matplotlib (+ numpy) lazily on the headless Agg backend."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        return plt, np

    def _shared_axes(self):
        """The running 2D figure/axes, created on first use after a reset."""
        plt, _ = self._pyplot()
        if self._ax is None:
            self._fig, self._ax = plt.subplots()
            self._ax.axhline(0, color="black", linewidth=0.6)
            self._ax.grid(True, alpha=0.3)
        return self._fig, self._ax

    def _separate(self) -> str:
        """``separate`` -- close the running figure so the next plot is fresh."""
        if self._fig is not None:
            plt, _ = self._pyplot()
            plt.close(self._fig)
        self._fig = None
        self._ax = None
        return "started a new figure"

    def _cmd_separate(self, args: list[Node], span) -> str:
        """``separate`` / ``separate()`` -- start a new plot figure."""
        self._arity("separate", args, 0, 0, span)
        return self._separate()

    def _save(self, fig) -> str:
        """Write ``fig`` to the (relative) PNG and return its filename."""
        fig.tight_layout()
        fig.savefig(PLOT_FILENAME, dpi=120)
        return PLOT_FILENAME

    def _range(self, node: Node, span) -> tuple:
        """Read a ``(variable, lo, hi)`` 3-tuple range argument."""
        if not (isinstance(node, nodes.Tuple) and len(node.elements) == 3):
            raise SymbolicError("expected a range like (x, a, b)", node.span)
        var = self._symbol(node.elements[0])
        lo = float(self._convert(node.elements[1]))
        hi = float(self._convert(node.elements[2]))
        return var, lo, hi

    def _sample(self, expr, var, values, np):
        """Evaluate ``expr(var)`` over ``values``, broadcasting a constant."""
        f = sp.lambdify(var, expr, "numpy")
        out = f(values)
        if np.ndim(out) == 0:
            return np.full_like(values, float(out), dtype=float)
        return np.asarray(out, dtype=float)

    def _cmd_plot(self, args: list[Node], span) -> str:
        """``plot(expr [, more_exprs...] [, (x, a, b)])`` -- draw curve(s).

        Any 3-tuple argument is read as the range ``(variable, lo, hi)``; every
        other argument is an expression. Curves are added to the shared figure
        (so a later ``plot`` overlays) until ``separate``. Returns the PNG name.
        """
        self._arity("plot", args, 1, float("inf"), span)
        plt, np = self._pyplot()

        # Split arguments into the optional range tuple and the expressions.
        range_node = None
        expr_nodes = []
        for a in args:
            if isinstance(a, nodes.Tuple) and len(a.elements) == 3:
                range_node = a
            else:
                expr_nodes.append(a)
        if not expr_nodes:
            raise SymbolicError("plot needs at least one expression", span)

        exprs = [self._convert(n) for n in expr_nodes]

        # Determine the variable and interval.
        if range_node is not None:
            var, lo, hi = self._range(range_node, span)
        else:
            free: set = set().union(*(e.free_symbols for e in exprs)) if exprs else set()
            var = sorted(free, key=str)[0] if free else sp.Symbol("x")
            lo, hi = -10.0, 10.0

        xs = np.linspace(lo, hi, 400)
        fig, ax = self._shared_axes()
        for expr in exprs:
            ax.plot(xs, self._sample(expr, var, xs, np), label=f"${sp.latex(expr)}$")
        ax.set_xlabel(str(var))
        ax.legend(loc="best")
        return self._save(fig)

    def _cmd_parametric(self, args: list[Node], span) -> str:
        """``parametric(fx, fy, (t, a, b))`` -- a 2D parametric curve.

        Draws the path ``(fx(t), fy(t))`` for ``t`` in ``[a, b]`` onto the shared
        figure (so it overlays with ``plot`` / ``scatter`` until ``separate``).
        """
        self._arity("parametric", args, 3, 3, span)
        plt, np = self._pyplot()
        fx = self._convert(args[0])
        fy = self._convert(args[1])
        t, lo, hi = self._range(args[2], span)

        ts = np.linspace(lo, hi, 600)
        xs = self._sample(fx, t, ts, np)
        ys = self._sample(fy, t, ts, np)
        fig, ax = self._shared_axes()
        ax.plot(xs, ys, label=f"$({sp.latex(fx)},\\ {sp.latex(fy)})$")
        ax.set_aspect("equal", adjustable="datalim")
        ax.legend(loc="best")
        return self._save(fig)

    def _cmd_scatter(self, args: list[Node], span) -> str:
        """``scatter([x1, x2, ...], [y1, y2, ...])`` -- plot explicit points.

        Added to the shared figure, so points can be overlaid on a ``plot`` curve.
        """
        self._arity("scatter", args, 2, 2, span)
        xvals = self._convert(args[0])
        yvals = self._convert(args[1])
        if not (isinstance(xvals, list) and isinstance(yvals, list)):
            raise SymbolicError("scatter expects two lists: scatter([x...], [y...])", span)
        if len(xvals) != len(yvals):
            raise SymbolicError("scatter: the two lists must have the same length", span)

        fig, ax = self._shared_axes()
        ax.scatter([float(v) for v in xvals], [float(v) for v in yvals],
                   zorder=3, label="points")
        ax.legend(loc="best")
        return self._save(fig)

    def _cmd_contour(self, args: list[Node], span) -> str:
        """``contour(expr, (x, a, b), (y, c, d))`` -- a filled contour map of a
        two-variable expression. Standalone figure (does not accumulate)."""
        self._arity("contour", args, 3, 3, span)
        plt, np = self._pyplot()
        expr = self._convert(args[0])
        xv, xlo, xhi = self._range(args[1], span)
        yv, ylo, yhi = self._range(args[2], span)

        X, Y = np.meshgrid(np.linspace(xlo, xhi, 200), np.linspace(ylo, yhi, 200))
        f = sp.lambdify((xv, yv), expr, "numpy")
        Z = np.broadcast_to(np.asarray(f(X, Y), dtype=float), X.shape)

        fig, ax = plt.subplots()
        filled = ax.contourf(X, Y, Z, levels=30, cmap="viridis")
        ax.contour(X, Y, Z, levels=10, colors="black", linewidths=0.4, alpha=0.5)
        fig.colorbar(filled, ax=ax)
        ax.set_xlabel(str(xv))
        ax.set_ylabel(str(yv))
        ax.set_title(f"${sp.latex(expr)}$")
        out = self._save(fig)
        plt.close(fig)
        return out

    def _cmd_plot3d(self, args: list[Node], span) -> str:
        """``plot3d(expr, (x, a, b), (y, c, d))`` -- a 3D surface of a
        two-variable expression. Standalone figure (does not accumulate)."""
        self._arity("plot3d", args, 3, 3, span)
        plt, np = self._pyplot()
        import mpl_toolkits.mplot3d  # noqa: F401  (registers the '3d' projection)
        expr = self._convert(args[0])
        xv, xlo, xhi = self._range(args[1], span)
        yv, ylo, yhi = self._range(args[2], span)

        X, Y = np.meshgrid(np.linspace(xlo, xhi, 80), np.linspace(ylo, yhi, 80))
        f = sp.lambdify((xv, yv), expr, "numpy")
        Z = np.broadcast_to(np.asarray(f(X, Y), dtype=float), X.shape)

        fig = plt.figure()
        ax = fig.add_subplot(111, projection="3d")
        surf = ax.plot_surface(X, Y, Z, cmap="viridis", linewidth=0, antialiased=True)
        fig.colorbar(surf, ax=ax, shrink=0.6)
        ax.set_xlabel(str(xv))
        ax.set_ylabel(str(yv))
        ax.set_title(f"${sp.latex(expr)}$")
        out = self._save(fig)
        plt.close(fig)
        return out

    # ----------------------------------------------------------------------
    # Numeric helpers (SciPy)
    # ----------------------------------------------------------------------
    def _sole_symbol(self, target: Any, sym_args: list[Any]) -> sp.Symbol | None:
        """The single variable to solve for, or ``None`` if it is ambiguous."""
        if sym_args:
            return sym_args[0] if len(sym_args) == 1 and isinstance(sym_args[0], sp.Symbol) else None
        free = getattr(target, "free_symbols", set())
        return next(iter(free)) if len(free) == 1 else None

    def _numeric_roots(self, expr: Any, symbol: sp.Symbol, span) -> list:
        """Find the real roots of ``expr(symbol) = 0`` by scanning for sign
        changes on a grid and bracketing each with SciPy's ``brentq``."""
        import numpy as np
        from scipy.optimize import brentq

        f = sp.lambdify(symbol, expr, "numpy")
        grid = np.linspace(-50.0, 50.0, 4001)
        try:
            values = f(grid)
        except (ValueError, TypeError) as exc:
            raise SymbolicError(f"solve: cannot evaluate numerically ({exc})", span)
        values = np.broadcast_to(np.asarray(values, dtype=float), grid.shape)

        roots: list[float] = []
        for i in range(len(grid) - 1):
            ya, yb = values[i], values[i + 1]
            if not (np.isfinite(ya) and np.isfinite(yb)):
                continue
            if ya == 0.0:
                roots.append(grid[i])
            elif ya * yb < 0.0:
                try:
                    roots.append(brentq(f, grid[i], grid[i + 1]))
                except (ValueError, RuntimeError):
                    pass

        # De-duplicate roots that are numerically the same.
        unique: list[float] = []
        for r in sorted(roots):
            if not unique or abs(r - unique[-1]) > 1e-7:
                unique.append(r)
        return [sp.Float(r) for r in unique]


# ==========================================================================
# Convenience
# ==========================================================================
def symbolic_eval(src: str) -> Any:
    """Parse and evaluate ``src`` in a throwaway :class:`SymbolicKernel`.

        >>> symbolic_eval("diff(sin(x), x)")
        cos(x)
    """
    return SymbolicKernel().eval(src)
