"""Lexer: source string -> list of tokens.

The lexer is deliberately tiny. It recognizes numbers (integers, decimals and
scientific notation), identifiers, the operator/punctuation set, and skips
whitespace. Anything else is an "invalid token" error reported with its span.

``**`` and ``^`` both lex to ``POW`` so the surface syntax accepts the SymPy
spelling as well as the conventional math one.
"""

from __future__ import annotations

import re

from .errors import ParseError
from .span import Span
from .tokens import Token, TokenType

# Order matters: longer/!greedier alternatives first within a group, and ``**``
# before ``*``. The NUMBER pattern accepts ``12``, ``1.5``, ``.5``, ``1.``,
# ``2.5e-3``, ``1E+10``.
_MASTER = re.compile(
    r"""
      (?P<NUMBER> (?:\d+\.\d*|\.\d+|\d+) (?:[eE][+-]?\d+)? )
    | (?P<IDENT>  [A-Za-z_][A-Za-z0-9_]* )
    | (?P<POW>    \*\* | \^ )
    | (?P<PLUS>   \+ )
    | (?P<MINUS>  - )
    | (?P<STAR>   \* )
    | (?P<SLASH>  / )
    | (?P<DEFINE> := )
    | (?P<EQ>     = )
    | (?P<SEMI>   ; )
    | (?P<LPAREN> \( )
    | (?P<RPAREN> \) )
    | (?P<LBRACK> \[ )
    | (?P<RBRACK> \] )
    | (?P<COMMA>  , )
    | (?P<WS>     \s+ )
    | (?P<MISMATCH> . )
    """,
    re.VERBOSE,
)

_GROUP_TO_TYPE = {
    "NUMBER": TokenType.NUMBER,
    "IDENT": TokenType.IDENT,
    "POW": TokenType.POW,
    "PLUS": TokenType.PLUS,
    "MINUS": TokenType.MINUS,
    "STAR": TokenType.STAR,
    "SLASH": TokenType.SLASH,
    "DEFINE": TokenType.DEFINE,
    "EQ": TokenType.EQ,
    "SEMI": TokenType.SEMI,
    "LPAREN": TokenType.LPAREN,
    "RPAREN": TokenType.RPAREN,
    "LBRACK": TokenType.LBRACK,
    "RBRACK": TokenType.RBRACK,
    "COMMA": TokenType.COMMA,
}


def tokenize(source: str) -> list[Token]:
    tokens: list[Token] = []
    for m in _MASTER.finditer(source):
        kind = m.lastgroup
        if kind == "WS":
            continue
        start, end = m.start(), m.end()
        if kind == "MISMATCH":
            raise ParseError(
                f"invalid token {m.group()!r}", Span(start, end), source
            )
        tokens.append(Token(_GROUP_TO_TYPE[kind], m.group(), Span(start, end)))

    eof = len(source)
    tokens.append(Token(TokenType.EOF, "", Span(eof, eof)))
    return tokens
