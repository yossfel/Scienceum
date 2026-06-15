"""Tests for the SymPy-backed symbolic kernel.

The whole module is skipped if SymPy is not installed, so the core (stdlib-only)
test suite still runs in a bare environment.

Run with:  python -m pytest    (or)    python tests/test_symbolic.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

sp = pytest.importorskip("sympy")

from scienceum.symbolic import PLOT_FILENAME, SymbolicError, SymbolicKernel, symbolic_eval

x, y = sp.symbols("x y")


# --------------------------------------------------------------------------
# Symbolic vs numeric value.
# --------------------------------------------------------------------------
def test_symbolic_is_exact():
    assert symbolic_eval("sqrt(2)") == sp.sqrt(2)
    assert symbolic_eval("1/3 + 1/6") == sp.Rational(1, 2)  # exact, not 0.5


def test_numeric_value_on_demand():
    assert abs(float(symbolic_eval("N(sqrt(2))")) - 2 ** 0.5) < 1e-12
    # N(pi, 30) keeps 30 significant digits.
    assert str(symbolic_eval("N(pi, 30)")).startswith("3.14159265358979")


# --------------------------------------------------------------------------
# Algebra and calculus.
# --------------------------------------------------------------------------
def test_algebra():
    assert symbolic_eval("expand((x + 1)^2)") == x ** 2 + 2 * x + 1
    assert symbolic_eval("factor(x^2 - 1)") == (x - 1) * (x + 1)


def test_calculus():
    assert symbolic_eval("diff(sin(x^2), x)") == 2 * x * sp.cos(x ** 2)
    assert symbolic_eval("integrate(x^2, x)") == x ** 3 / 3
    assert symbolic_eval("integrate(sin(x), (x, 0, pi))") == 2
    assert symbolic_eval("limit(sin(x)/x, x, 0)") == 1


# --------------------------------------------------------------------------
# Assignments persist across calls and substitute into later expressions.
# --------------------------------------------------------------------------
def test_assignment_substitution():
    k = SymbolicKernel()
    assert k.eval("a = x + 1") == x + 1
    assert k.eval("a^2") == (x + 1) ** 2
    assert k.eval("subs(a, x, 4)") == 5


# --------------------------------------------------------------------------
# A single cell may hold several statements (one per line): each runs in order
# against the shared session and the last line's value is returned.
# --------------------------------------------------------------------------
def test_multiple_statements_in_one_cell():
    k = SymbolicKernel()
    assert k.eval("a = 3\nb = 4\na + b") == 7          # last line's value
    assert k.env["a"] == 3 and k.env["b"] == 4          # side effects applied


def test_multiline_statement_is_rejoined():
    k = SymbolicKernel()
    # A trailing operator and an unbalanced bracket each continue onto the next
    # line instead of being split into two (broken) statements.
    assert k.eval("1 +\n2") == 3
    assert k.eval("A = [1, 2;\n     3, 4]\ndet(A)") == -2


def test_blank_lines_are_ignored():
    k = SymbolicKernel()
    assert k.eval("\n\nx = 5\n\nx^2\n") == 25


def test_error_in_later_line_keeps_absolute_position():
    # The caret must point at line 3, not line 1, even though it is the third
    # statement parsed out of the cell.
    from scienceum.errors import ParseError

    with pytest.raises(ParseError) as exc:
        SymbolicKernel().eval("a = 1\nb = 2\nx +")
    assert "line 3" in exc.value.render("a = 1\nb = 2\nx +")


# --------------------------------------------------------------------------
# Equations become sympy.Eq.
# --------------------------------------------------------------------------
def test_equation_to_eq():
    assert symbolic_eval("x^2 + 1 = 0") == sp.Eq(x ** 2 + 1, 0)


# --------------------------------------------------------------------------
# solve: symbolic, with a SciPy numeric fallback when SymPy can't.
# --------------------------------------------------------------------------
def test_solve_symbolic():
    assert set(symbolic_eval("solve(x^2 - 1, x)")) == {-1, 1}


def test_solve_numeric_fallback():
    pytest.importorskip("scipy")
    # cos(x) = x has no closed form -> SciPy root scan returns the real root.
    roots = symbolic_eval("solve(cos(x) - x, x)")
    assert len(roots) == 1
    assert abs(float(roots[0]) - 0.7390851332151607) < 1e-6


def test_nsolve_numeric():
    pytest.importorskip("scipy")
    root = symbolic_eval("nsolve(cos(x) - x, x, 0.5)")
    assert abs(float(root) - 0.7390851332151607) < 1e-6


# --------------------------------------------------------------------------
# Differential equations.
# --------------------------------------------------------------------------
def test_ode():
    # y' = y  ->  y = C1 * exp(x)
    sol = symbolic_eval("dsolve(diff(y(x), x) - y(x), y(x))")
    yfun = sp.Function("y")
    C1 = sp.Symbol("C1")
    assert sol == sp.Eq(yfun(x), C1 * sp.exp(x))


def test_pde():
    # x f_x - y f_y = 0  ->  f = F(x*y)
    sol = symbolic_eval("pdsolve(x*diff(f(x,y), x) - y*diff(f(x,y), y))")
    assert isinstance(sol, sp.Eq)


# --------------------------------------------------------------------------
# Plotting writes a PNG and returns its (relative) filename.
# --------------------------------------------------------------------------
def test_plot(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    monkeypatch.chdir(tmp_path)  # keep the artifact out of the repo tree
    result = symbolic_eval("plot(sin(x), (x, -pi, pi))")
    assert result == PLOT_FILENAME
    assert (tmp_path / PLOT_FILENAME).exists()


def test_plot_accumulates_until_separate(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    monkeypatch.chdir(tmp_path)
    k = SymbolicKernel()
    k.eval("plot(sin(x), (x, -pi, pi))")
    one = len(k._ax.lines)
    k.eval("plot(cos(x))")  # no range -> overlays on the same axes
    assert len(k._ax.lines) == one + 1  # a curve was added, not replaced

    # ``separate`` (bare word or call) closes the figure; the next plot is fresh.
    assert k.eval("separate") == "started a new figure"
    assert k._ax is None
    k.eval("plot(x^2, (x, -3, 3))")
    assert len(k._ax.lines) == one  # back to a single curve (+ the x-axis line)
    assert k.eval("separate()") == "started a new figure"


def test_scatter_overlays_on_curve(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    monkeypatch.chdir(tmp_path)
    k = SymbolicKernel()
    k.eval("plot(x^2, (x, -3, 3))")
    assert k.eval("scatter([1, 2, 3], [1, 4, 9])") == PLOT_FILENAME
    assert len(k._ax.collections) == 1  # the scatter sits on the shared axes


def test_2d_plot_commands(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    monkeypatch.chdir(tmp_path)
    assert symbolic_eval("parametric(cos(t), sin(t), (t, 0, 2*pi))") == PLOT_FILENAME
    assert (tmp_path / PLOT_FILENAME).exists()


def test_contour_and_plot3d(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    monkeypatch.chdir(tmp_path)
    assert symbolic_eval("contour(sin(x)*cos(y), (x, -3, 3), (y, -3, 3))") == PLOT_FILENAME
    assert symbolic_eval("plot3d(x^2 + y^2, (x, -3, 3), (y, -3, 3))") == PLOT_FILENAME


# --------------------------------------------------------------------------
# Errors are located.
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "src, fragment",
    [
        ("diff(x)", "expects 2-3 argument"),
        ("diff(x, 2)", "expected a variable name"),
        ("N(1, 2, 3)", "expects 1-2 argument"),
        ("scatter([1, 2], [1, 2, 3])", "same length"),
        ("scatter(1, 2)", "two lists"),
    ],
)
def test_errors(src, fragment):
    with pytest.raises(SymbolicError) as exc:
        symbolic_eval(src)
    assert fragment in exc.value.message


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
