"""Scienceum parser.

A lazy, span-aware parser for SymPy-flavored mathematical notation. It builds a
structural AST and performs *no* evaluation -- ready to feed SymPy / SciPy /
NumPy backends in later stages.

    >>> from scienceum import parse
    >>> parse("x + 2*y")
    Add(Symbol("x"), Mul(Number(2), Symbol("y")))
"""

from __future__ import annotations

from .errors import ParseError
from .kernel import EqResult, EvalError, Kernel, Matrix as MatrixValue, UserFunction, evaluate
from .lexer import tokenize
from .nodes import (
    Add,
    Assignment,
    BinOp,
    Call,
    Div,
    Equation,
    FunctionDef,
    Group,
    List,
    Matrix,
    Mul,
    Neg,
    Node,
    Number,
    Pow,
    Sub,
    Symbol,
    Tuple,
    walk,
)
from .parser import Parser, parse, parse_program
from .span import Span
from .tokens import Token, TokenType
from .visualize import to_dot, tree_string

__all__ = [
    "parse",
    "parse_program",
    "Parser",
    "tokenize",
    "ParseError",
    "Span",
    "Token",
    "TokenType",
    "walk",
    # kernel
    "Kernel",
    "evaluate",
    "EvalError",
    "EqResult",
    "MatrixValue",
    "UserFunction",
    # visualization
    "tree_string",
    "to_dot",
    # nodes
    "Node",
    "Number",
    "Symbol",
    "BinOp",
    "Add",
    "Sub",
    "Mul",
    "Div",
    "Pow",
    "Neg",
    "Call",
    "Group",
    "Tuple",
    "List",
    "Matrix",
    "Equation",
    "Assignment",
    "FunctionDef",
    # symbolic kernel (lazy; requires SymPy -- see __getattr__ below)
    "SymbolicKernel",
    "symbolic_eval",
    "SymbolicError",
]


# The symbolic kernel pulls in SymPy (and optionally SciPy / matplotlib), which
# are heavyweight, optional dependencies. We expose its names here for
# discoverability but import the module *lazily* (PEP 562) so a plain
# ``import scienceum`` stays stdlib-only and never fails when SymPy is absent.
_SYMBOLIC_NAMES = {"SymbolicKernel", "symbolic_eval", "SymbolicError"}


def __getattr__(name: str):
    if name in _SYMBOLIC_NAMES:
        from . import symbolic

        return getattr(symbolic, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
