"""Token definitions."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .span import Span


class TokenType(Enum):
    NUMBER = "NUMBER"
    IDENT = "IDENT"
    PLUS = "+"
    MINUS = "-"
    STAR = "*"
    SLASH = "/"
    POW = "^"
    EQ = "="
    DEFINE = ":="
    SEMI = ";"
    LPAREN = "("
    RPAREN = ")"
    LBRACK = "["
    RBRACK = "]"
    COMMA = ","
    EOF = "<eof>"


# Human-readable descriptions for error messages.
_DESCRIPTIONS = {
    TokenType.NUMBER: "number",
    TokenType.IDENT: "identifier",
    TokenType.EOF: "end of input",
}


@dataclass(frozen=True)
class Token:
    type: TokenType
    text: str
    span: Span

    def describe(self) -> str:
        base = _DESCRIPTIONS.get(self.type)
        if self.type in (TokenType.NUMBER, TokenType.IDENT):
            return f"{base} {self.text!r}"
        if self.type is TokenType.EOF:
            return "end of input"
        return f"{self.text!r}"

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Token({self.type.name}, {self.text!r}, {self.span})"
