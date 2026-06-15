"""Tests for the language extensions: function definitions (``:=``) and matrices.

Covers the parser (AST shape + errors), the numeric kernel, and the symbolic
kernel. Run with ``python -m pytest``.
"""

from __future__ import annotations

import math

import pytest

from scienceum import Kernel, parse
from scienceum.errors import ParseError
from scienceum.kernel import Matrix as MatrixValue
from scienceum.kernel import UserFunction


# --------------------------------------------------------------------------
# Parser: function definitions
# --------------------------------------------------------------------------
def test_funcdef_parses_to_functiondef():
    assert (
        repr(parse("f(x) := x^2"))
        == 'FunctionDef("f", [Symbol("x")], Pow(Symbol("x"), Number(2)))'
    )


def test_funcdef_multiple_params():
    node = parse("g(x, y) := x*y")
    assert repr(node) == (
        'FunctionDef("g", [Symbol("x"), Symbol("y")], '
        'Mul(Symbol("x"), Symbol("y")))'
    )


def test_assignment_still_uses_eq():
    # '=' with a bare symbol stays an Assignment; ':=' is the function form.
    assert repr(parse("a = x + 1")) == 'Assignment(Symbol("a"), Add(Symbol("x"), Number(1)))'


def test_funcdef_requires_signature():
    with pytest.raises(ParseError, match="function signature"):
        parse("a := 5")


def test_funcdef_params_must_be_names():
    with pytest.raises(ParseError, match="plain names"):
        parse("f(2) := x")


# --------------------------------------------------------------------------
# Parser: matrices
# --------------------------------------------------------------------------
def test_matrix_parses_rows():
    assert repr(parse("[1, 2; 3, 4]")) == (
        "Matrix([[Number(1), Number(2)], [Number(3), Number(4)]])"
    )


def test_list_without_semicolon_stays_list():
    assert repr(parse("[1, 2, 3]")) == "List([Number(1), Number(2), Number(3)])"


def test_column_vector():
    assert repr(parse("[1; 2; 3]")) == (
        "Matrix([[Number(1)], [Number(2)], [Number(3)]])"
    )


def test_ragged_matrix_rejected():
    with pytest.raises(ParseError, match="same length"):
        parse("[1, 2; 3]")


def test_missing_row_after_semicolon():
    with pytest.raises(ParseError, match="missing row"):
        parse("[1, 2; ]")


# --------------------------------------------------------------------------
# Numeric kernel
# --------------------------------------------------------------------------
def test_numeric_user_function():
    k = Kernel()
    assert isinstance(k.eval("f(x) := x^2 + 1"), UserFunction)
    assert k.eval("f(3)") == 10
    assert k.eval("f(0)") == 1


def test_numeric_user_function_two_args():
    k = Kernel()
    k.eval("hypot2(a, b) := sqrt(a^2 + b^2)")
    assert math.isclose(k.eval("hypot2(3, 4)"), 5.0)


def test_numeric_user_function_arity_error():
    from scienceum.kernel import EvalError

    k = Kernel()
    k.eval("f(x) := x")
    with pytest.raises(EvalError, match="takes 1 argument"):
        k.eval("f(1, 2)")


def test_numeric_function_does_not_leak_params():
    # Calling f(3) must not bind 'x' in the global environment afterwards.
    k = Kernel()
    k.eval("f(x) := x^2")
    k.eval("f(3)")
    from scienceum.kernel import EvalError

    with pytest.raises(EvalError, match="undefined symbol"):
        k.eval("x")


def test_numeric_matrix_value():
    k = Kernel()
    m = k.eval("[1, 2; 3, 4]")
    assert isinstance(m, MatrixValue)
    assert m.rows == [[1, 2], [3, 4]]
    assert m.shape == (2, 2)


# --------------------------------------------------------------------------
# Symbolic kernel
# --------------------------------------------------------------------------
def test_symbolic_function_definition_and_calculus():
    sympy = pytest.importorskip("sympy")
    from scienceum.symbolic import SymbolicKernel

    s = SymbolicKernel()
    s.eval("f(x) := x^2")
    assert s.eval("diff(f(x), x)") == 2 * sympy.Symbol("x")
    assert s.eval("f(3)") == 9


def test_symbolic_matrix_linear_algebra():
    pytest.importorskip("sympy")
    import sympy

    from scienceum.symbolic import SymbolicKernel

    s = SymbolicKernel()
    s.eval("A = [1, 2; 3, 4]")
    assert s.eval("det(A)") == -2
    assert s.eval("transpose(A)") == sympy.Matrix([[1, 3], [2, 4]])
    assert s.eval("eigenvals([2, 0; 0, 3])") == [2, 3]
    # native matrix arithmetic
    assert s.eval("[1, 1; 0, 1] * [1, 1; 0, 1]") == sympy.Matrix([[1, 2], [0, 1]])
