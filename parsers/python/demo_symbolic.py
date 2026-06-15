"""Runnable showcase for the symbolic kernel.

Evaluates a range of inputs in one stateful SymbolicKernel -- symbolic algebra
and calculus, exact-vs-numeric values, symbolic solving with a SciPy numeric
fallback, an ODE and a PDE, and finally a plot.

    pip install -r requirements-symbolic.txt
    python demo_symbolic.py
"""

from __future__ import annotations

from scienceum.symbolic import SymbolicKernel

SHOWCASE = [
    ("symbolic, exact", "1/3 + 1/6"),
    ("numeric value", "N(pi, 12)"),
    ("expand", "expand((x + 1)^3)"),
    ("factor", "factor(x^3 - x)"),
    ("derivative", "diff(sin(x^2), x)"),
    ("indefinite integral", "integrate(1/(1 + x^2), x)"),
    ("definite integral", "integrate(exp(-x^2), (x, -oo, oo))"),
    ("limit", "limit((1 + 1/x)^x, x, oo)"),
    ("bind a", "a = x^2 - 2"),
    ("use a", "solve(a, x)"),
    ("transcendental -> SciPy", "solve(cos(x) - x, x)"),
    ("numeric nsolve", "nsolve(x^3 - 2x - 5, x, 2)"),
    ("ODE  y'' + y = 0", "dsolve(diff(y(x), x, 2) + y(x), y(x))"),
    ("PDE", "pdsolve(x*diff(f(x,y), x) - y*diff(f(x,y), y))"),
    # A single cell can hold several statements (one per line); each runs in
    # order and the last line's value is returned.
    ("multi-line cell", "p = 10\nq = 20\np + q"),
]


def main() -> None:
    k = SymbolicKernel()
    print("=" * 64)
    print("SYMBOLIC KERNEL SHOWCASE")
    print("=" * 64)
    for caption, src in SHOWCASE:
        print(f"\n  [{caption}]")
        print(f"    {src.replace(chr(10), chr(10) + '    ')}")  # indent each line
        print(f"    -> {k.eval(src)}")

    # Plotting. The 2D family accumulates onto one figure until `separate`;
    # contour / plot3d are standalone 2-variable plots.
    plots = [
        ("overlay two curves", "plot(sin(x), cos(x), (x, -pi, pi))"),
        ("overlay points on it", "scatter([-2, 0, 2], [0.9, 0, -0.9])"),
        ("start a fresh figure", "separate"),
        ("parametric (a circle)", "parametric(cos(t), sin(t), (t, 0, 2*pi))"),
        ("contour of f(x, y)", "contour(sin(x)*cos(y), (x, -3, 3), (y, -3, 3))"),
        ("3D surface", "plot3d(x^2 + y^2, (x, -3, 3), (y, -3, 3))"),
    ]
    for caption, src in plots:
        print(f"\n  [{caption}]")
        print(f"    {src}")
        print(f"    -> {k.eval(src)}")


if __name__ == "__main__":
    main()
