"""Tests for the evaluation kernel and the AST visualizer.

Run with:  python -m pytest    (or)    python tests/test_kernel.py
"""

from __future__ import annotations

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from scienceum import EqResult, EvalError, Kernel, evaluate, parse, to_dot, tree_string


# --------------------------------------------------------------------------
# Arithmetic, precedence and associativity (the kernel honours the AST shape).
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "src, expected",
    [
        ("1 + 2 * 3", 7),
        ("(1 + 2) * 3", 9),
        ("2^3^2", 512),       # right-associative -> 2^(3^2) = 2^9
        ("1 - 2 - 3", -4),    # left-associative
        ("-x^2", -4),         # with x = 2 below: -(2^2)
        ("2x + 1", 5),        # implicit multiplication, x = 2
        ("10 / 4", 2.5),
        ("2 * -3", -6),
    ],
)
def test_arithmetic(src, expected):
    assert evaluate(src, env={"x": 2}) == expected


# --------------------------------------------------------------------------
# Built-in functions and constants.
# --------------------------------------------------------------------------
def test_constants_and_functions():
    assert evaluate("sin(0)") == 0.0
    assert evaluate("cos(0)") == 1.0
    assert math.isclose(evaluate("sin(pi/2)"), 1.0)
    assert evaluate("sqrt(16)") == 4.0
    assert evaluate("log(e)") == 1.0          # natural log
    assert evaluate("log(8, 2)") == 3.0       # base-2 via second arg
    assert evaluate("max(1, 5, 3)") == 5
    assert evaluate("abs(-7)") == 7
    assert math.isclose(evaluate("exp(0)"), 1.0)


# --------------------------------------------------------------------------
# Sequences.
# --------------------------------------------------------------------------
def test_sequences():
    assert evaluate("[1, 2, 3]") == [1, 2, 3]
    assert evaluate("(1, 2)") == (1, 2)
    assert evaluate("[x^2, x+1]", env={"x": 3}) == [9, 4]


# --------------------------------------------------------------------------
# A kernel keeps state: assignments persist across eval() calls.
# --------------------------------------------------------------------------
def test_assignment_persists():
    k = Kernel()
    assert k.eval("a = 3") == 3
    assert k.eval("b = a^2 + 1") == 10
    assert math.isclose(k.eval("sqrt(b) + a"), math.sqrt(10) + 3)
    assert k.env["a"] == 3 and k.env["b"] == 10


# --------------------------------------------------------------------------
# Equations are *checked*, not solved.
# --------------------------------------------------------------------------
def test_equation_checking():
    k = Kernel()
    k.eval("x = 3")
    res = k.eval("x^2 + 1 = 10")
    assert isinstance(res, EqResult)
    assert res.satisfied is True
    assert res.residual == 0

    res2 = k.eval("x^2 = 10")
    assert res2.satisfied is False


# --------------------------------------------------------------------------
# Errors are located (carry a span) and render with a caret.
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "src, fragment",
    [
        ("x + 1", "undefined symbol 'x'"),
        ("1 / 0", "division by zero"),
        ("sqrt(-1)", "sqrt()"),
        ("foo(1)", "unknown function 'foo'"),
        ("sin(1, 2)", "takes 1 argument"),
        ("[1,2] + 1", "expected a number"),
    ],
)
def test_errors(src, fragment):
    with pytest.raises(EvalError) as exc:
        evaluate(src)
    assert fragment in exc.value.message


def test_error_render_has_caret():
    try:
        evaluate("1 / 0")
    except EvalError as e:
        rendered = e.render()
        assert "EvalError" in rendered
        assert "^" in rendered


def test_error_span_points_at_subexpression():
    # The '/0' division is the failing node; its span should cover "1 / 0".
    try:
        evaluate("2 + 1 / 0")
    except EvalError as e:
        assert e.span.slice("2 + 1 / 0") == "1 / 0"


# --------------------------------------------------------------------------
# Visualizer: Unicode tree.
# --------------------------------------------------------------------------
def test_tree_string():
    rendered = tree_string(parse("x + 2*y"))
    assert rendered.splitlines() == [
        "Add",
        '├─ Symbol "x"',
        "└─ Mul",
        "   ├─ Number 2",
        '   └─ Symbol "y"',
    ]


def test_tree_string_nested():
    rendered = tree_string(parse("sin(x^2)"))
    assert rendered.splitlines() == [
        'Call "sin"',
        "└─ Pow",
        '   ├─ Symbol "x"',
        "   └─ Number 2",
    ]


# --------------------------------------------------------------------------
# Visualizer: Graphviz DOT.
# --------------------------------------------------------------------------
def test_to_dot_is_wellformed():
    dot = to_dot(parse("x + 2*y"))
    assert dot.startswith("digraph AST {")
    assert dot.rstrip().endswith("}")
    # 5 nodes -> 5 vertex declarations and 4 edges.
    assert dot.count("[label=") == 5
    assert dot.count("->") == 4


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
