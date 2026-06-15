"""Tests covering the specification's worked examples and the error cases.

Run with:  python -m pytest    (or)    python tests/test_parser.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from scienceum import ParseError, parse, parse_program


# --------------------------------------------------------------------------
# Spec showcase examples (assert on the canonical repr).
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "src, expected",
    [
        ("x + 2*y", 'Add(Symbol("x"), Mul(Number(2), Symbol("y")))'),
        ("sin(x^2)", 'Call("sin", [Pow(Symbol("x"), Number(2))])'),
        (
            "x^2 + 1 = 0",
            'Equation(Add(Pow(Symbol("x"), Number(2)), Number(1)), Number(0))',
        ),
        (
            "f(x, y) + 3z",
            'Add(Call("f", [Symbol("x"), Symbol("y")]), Mul(Number(3), Symbol("z")))',
        ),
        (
            "(x + 1)(x - 1)",
            'Mul(Group(Add(Symbol("x"), Number(1))), Group(Sub(Symbol("x"), Number(1))))',
        ),
        ("a = x + 1", 'Assignment(Symbol("a"), Add(Symbol("x"), Number(1)))'),
    ],
)
def test_showcase(src, expected):
    assert repr(parse(src)) == expected


# --------------------------------------------------------------------------
# Lexing / literals.
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "src, expected",
    [
        ("42", "Number(42)"),
        ("3.14", "Number(3.14)"),
        (".5", "Number(0.5)"),
        ("2.", "Number(2.0)"),
        ("2.5e-3", "Number(0.0025)"),
        ("1E+10", "Number(10000000000.0)"),
        ("phi", 'Symbol("phi")'),
        ("a1", 'Symbol("a1")'),
        ("T", 'Symbol("T")'),
    ],
)
def test_literals(src, expected):
    assert repr(parse(src)) == expected


# --------------------------------------------------------------------------
# Precedence & associativity.
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "src, expected",
    [
        # * binds tighter than +
        ("1 + 2 * 3", "Add(Number(1), Mul(Number(2), Number(3)))"),
        # ^ binds tighter than * and is right-associative
        ("2^3^2", "Pow(Number(2), Pow(Number(3), Number(2)))"),
        ("2*x^2", "Mul(Number(2), Pow(Symbol(x), Number(2)))".replace("Symbol(x)", 'Symbol("x")')),
        # - and + are left-associative
        ("1 - 2 - 3", "Sub(Sub(Number(1), Number(2)), Number(3))"),
        # unary minus is looser than ^ : -x^2 == -(x^2)
        ("-x^2", 'Neg(Pow(Symbol("x"), Number(2)))'),
        # ** is an alias for ^
        ("x**2", 'Pow(Symbol("x"), Number(2))'),
        # ** alias is also right-associative
        ("2 ** 3 ** 2", "Pow(Number(2), Pow(Number(3), Number(2)))"),
    ],
)
def test_precedence(src, expected):
    assert repr(parse(src)) == expected


# --------------------------------------------------------------------------
# Implicit multiplication.
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "src, expected",
    [
        ("2x", 'Mul(Number(2), Symbol("x"))'),
        ("2 sin(x)", 'Mul(Number(2), Call("sin", [Symbol("x")]))'),
        ("3z", 'Mul(Number(3), Symbol("z"))'),
        # implicit mul shares * precedence; ^ still binds tighter
        ("2x^2", 'Mul(Number(2), Pow(Symbol("x"), Number(2)))'),
        ("x^2y", 'Mul(Pow(Symbol("x"), Number(2)), Symbol("y"))'),
    ],
)
def test_implicit_multiplication(src, expected):
    assert repr(parse(src)) == expected


# --------------------------------------------------------------------------
# Lists & tuples.
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "src, expected",
    [
        ("[x, y]", 'List([Symbol("x"), Symbol("y")])'),
        ("(x, y)", 'Tuple([Symbol("x"), Symbol("y")])'),
        ("(x)", 'Group(Symbol("x"))'),
        ("()", "Tuple([])"),
        ("[]", "List([])"),
        ("(x,)", 'Tuple([Symbol("x")])'),
    ],
)
def test_lists_tuples(src, expected):
    assert repr(parse(src)) == expected


# --------------------------------------------------------------------------
# Spans point at the right characters.
# --------------------------------------------------------------------------
def test_spans():
    tree = parse("x + 2*y")
    # whole expression
    assert tree.span.slice("x + 2*y") == "x + 2*y"
    # the right operand "2*y"
    assert tree.right.span.slice("x + 2*y") == "2*y"
    # the literal 2
    assert tree.right.left.span.slice("x + 2*y") == "2"


# --------------------------------------------------------------------------
# Error cases.
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "src, fragment",
    [
        ("(x + 1",       "unmatched '('"),
        ("[x, y",        "unmatched '['"),
        ("x + 1)",       "expected end of input"),
        ("x @ y",        "invalid token"),
        ("f(x,)",        "missing argument after ','"),
        ("f(x y,)",      "missing argument after ','"),
        ("x = = 0",      "expected an expression"),
        ("= 0",          "expected an expression"),
        ("x + ",         "unexpected end of input"),
        ("x = y = 0",    "chained '='"),
        ("(x]",          "expected ',' or ')'"),
    ],
)
def test_errors(src, fragment):
    with pytest.raises(ParseError) as exc:
        parse(src)
    assert fragment in exc.value.message


def test_error_render_has_caret():
    try:
        parse("(x + 1")
    except ParseError as e:
        rendered = e.render()
        assert "ParseError" in rendered
        assert "^" in rendered


# --------------------------------------------------------------------------
# Multi-statement cells: parse_program splits one source into statements.
# --------------------------------------------------------------------------
def test_program_splits_lines_into_statements():
    stmts = parse_program("a = 1\nb = 2\na + b")
    assert [repr(s) for s in stmts] == [
        'Assignment(Symbol("a"), Number(1))',
        'Assignment(Symbol("b"), Number(2))',
        'Add(Symbol("a"), Symbol("b"))',
    ]


def test_program_single_statement_is_one_item():
    assert len(parse_program("x + 2*y")) == 1


def test_program_rejoins_continuations():
    # A trailing operator and an unbalanced bracket continue to the next line.
    assert len(parse_program("1 +\n2")) == 1
    assert len(parse_program("A = [1, 2;\n3, 4]")) == 1


def test_program_ignores_blank_lines():
    assert len(parse_program("\n\nx = 1\n\n\ny = 2\n")) == 2


def test_program_keeps_absolute_spans():
    # The second statement's span must point into the whole source, not a slice.
    stmts = parse_program("alpha\nbeta")
    assert stmts[1].span.slice("alpha\nbeta") == "beta"


def test_program_error_reports_absolute_line():
    with pytest.raises(ParseError) as exc:
        parse_program("a = 1\nb = 2\n)")
    assert "line 3" in exc.value.render("a = 1\nb = 2\n)")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
