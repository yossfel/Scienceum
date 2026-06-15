"""Pratt (top-down operator precedence) parser.

The parser turns a token stream into an AST. It never evaluates, simplifies, or
substitutes -- it only records structure.

Precedence is encoded as ``(left_bp, right_bp)`` binding-power pairs. A larger
number binds tighter. Left-associative operators use ``right_bp = left_bp + 1``
(so an equal-precedence operator to the right stops the loop); the
right-associative ``^`` uses ``right_bp = left_bp - 1`` (so it nests rightward).

Implicit multiplication is handled in the infix loop: whenever a fully parsed
operand is followed by a token that *starts a new operand* (a number,
identifier, ``(`` or ``[``), an invisible ``*`` is inserted at multiplication
precedence. Thus ``2x`` -> ``Mul(2, x)`` and ``(x+1)(x-1)`` ->
``Mul(Group(...), Group(...))``.
"""

from __future__ import annotations

from . import nodes
from .errors import ParseError
from .lexer import tokenize
from .nodes import Node
from .span import Span
from .tokens import Token, TokenType as T

# Binding powers (left, right). See module docstring.
_INFIX = {
    T.PLUS: (20, 21),
    T.MINUS: (20, 21),
    T.STAR: (30, 31),
    T.SLASH: (30, 31),
    T.POW: (40, 39),  # right-associative
}
_IMPLICIT_MUL = (30, 31)
_PREFIX_BP = 35  # unary +/-: tighter than * but looser than ^

_BINOP = {
    T.PLUS: nodes.Add,
    T.MINUS: nodes.Sub,
    T.STAR: nodes.Mul,
    T.SLASH: nodes.Div,
    T.POW: nodes.Pow,
}

# Tokens that can begin an operand -> trigger implicit multiplication.
_ATOM_START = {T.NUMBER, T.IDENT, T.LPAREN, T.LBRACK}


class Parser:
    def __init__(self, source: str, tokens: list[Token] | None = None) -> None:
        # ``source`` is always the *full* text (so error carets and line/column
        # numbers are reported against it). ``tokens`` lets a caller parse a
        # sub-slice of an already-tokenised source -- the tokens keep their
        # absolute spans, so errors still point at the right place. This is how
        # ``parse_program`` parses one statement at a time out of one cell.
        self.source = source
        self.tokens = tokens if tokens is not None else tokenize(source)
        self.pos = 0

    # -- token cursor -------------------------------------------------------
    def _peek(self) -> Token:
        return self.tokens[self.pos]

    def _advance(self) -> Token:
        tok = self.tokens[self.pos]
        if tok.type is not T.EOF:
            self.pos += 1
        return tok

    def _error(self, message: str, span: Span) -> ParseError:
        return ParseError(message, span, self.source)

    # -- entry point --------------------------------------------------------
    def parse(self) -> Node:
        """Parse a single statement and require that the whole input is used."""
        node = self._parse_statement()
        tok = self._peek()
        if tok.type is not T.EOF:
            raise self._error(
                f"unexpected {tok.describe()}; expected end of input", tok.span
            )
        return node

    def _parse_statement(self) -> Node:
        left = self._parse_expr(0)
        tok = self._peek()

        if tok.type is T.DEFINE:
            return self._parse_funcdef(left)

        if tok.type is not T.EQ:
            return left

        self._advance()  # consume '='
        right = self._parse_expr(0)

        nxt = self._peek()
        if nxt.type is T.EQ:
            raise self._error(
                "unexpected '='; chained '=' in a single statement is not allowed",
                nxt.span,
            )

        span = left.span.to(right.span)
        if isinstance(left, nodes.Symbol):
            return nodes.Assignment(left, right, span)
        return nodes.Equation(left, right, span)

    def _parse_funcdef(self, signature: Node) -> nodes.FunctionDef:
        """Parse ``f(x [, y ...]) := body`` from an already-parsed signature.

        The left-hand side must be a ``Call`` whose arguments are all bare
        symbols -- those become the parameters. ``:=`` deliberately differs from
        ``=`` so a function definition is never confused with an assignment.
        """
        self._advance()  # consume ':='
        if not isinstance(signature, nodes.Call):
            raise self._error(
                "left of ':=' must be a function signature like 'f(x)'",
                signature.span,
            )
        params: list[nodes.Symbol] = []
        for arg in signature.args:
            if not isinstance(arg, nodes.Symbol):
                raise self._error(
                    "function parameters must be plain names, e.g. 'f(x, y)'",
                    arg.span,
                )
            params.append(arg)

        body = self._parse_expr(0)
        nxt = self._peek()
        if nxt.type is T.DEFINE:
            raise self._error(
                "unexpected ':='; chained ':=' in a single statement is not allowed",
                nxt.span,
            )
        span = signature.span.to(body.span)
        return nodes.FunctionDef(signature.name, params, body, span)

    # -- expression (Pratt core) -------------------------------------------
    def _parse_expr(self, min_bp: int) -> Node:
        left = self._nud()

        while True:
            tok = self._peek()
            t = tok.type

            if t in _INFIX:
                lbp, rbp = _INFIX[t]
                if lbp < min_bp:
                    break
                self._advance()
                right = self._parse_expr(rbp)
                left = _BINOP[t](left, right, left.span.to(right.span))

            elif t in _ATOM_START:
                lbp, rbp = _IMPLICIT_MUL
                if lbp < min_bp:
                    break
                right = self._parse_expr(rbp)
                left = nodes.Mul(left, right, left.span.to(right.span))

            else:
                break

        return left

    # -- prefix / atoms (nud = "null denotation") --------------------------
    def _nud(self) -> Node:
        tok = self._peek()
        t = tok.type

        if t is T.NUMBER:
            self._advance()
            return self._make_number(tok)

        if t is T.IDENT:
            self._advance()
            if self._peek().type is T.LPAREN:
                return self._parse_call(tok)
            return nodes.Symbol(tok.text, tok.span)

        if t is T.LPAREN:
            self._advance()
            return self._parse_paren(tok)

        if t is T.LBRACK:
            self._advance()
            return self._parse_list(tok)

        if t is T.MINUS:
            self._advance()
            operand = self._parse_expr(_PREFIX_BP)
            return nodes.Neg(operand, tok.span.to(operand.span))

        if t is T.PLUS:
            # Unary plus is the identity; drop it but keep the operand's span.
            self._advance()
            return self._parse_expr(_PREFIX_BP)

        if t is T.EOF:
            raise self._error("unexpected end of input; expected an expression", tok.span)

        raise self._error(f"unexpected {tok.describe()}; expected an expression", tok.span)

    def _make_number(self, tok: Token) -> nodes.Number:
        text = tok.text
        value = float(text) if any(c in text for c in ".eE") else int(text)
        return nodes.Number(value, tok.span, raw=text)

    # -- compound forms -----------------------------------------------------
    def _parse_call(self, name_tok: Token) -> nodes.Call:
        self._advance()  # consume '('
        args: list[Node] = []

        if self._peek().type is T.RPAREN:
            close = self._advance()
            return nodes.Call(name_tok.text, args, name_tok.span.to(close.span))

        while True:
            args.append(self._parse_expr(0))
            tok = self._peek()
            if tok.type is T.COMMA:
                self._advance()
                if self._peek().type is T.RPAREN:
                    raise self._error(
                        "missing argument after ','", self._peek().span
                    )
                continue
            if tok.type is T.RPAREN:
                close = self._advance()
                return nodes.Call(name_tok.text, args, name_tok.span.to(close.span))
            if tok.type is T.EOF:
                raise self._error(
                    "unmatched '(' in function call; expected ')'", name_tok.span
                )
            raise self._error(
                f"unexpected {tok.describe()}; expected ',' or ')' in argument list",
                tok.span,
            )

    def _parse_paren(self, open_tok: Token) -> Node:
        if self._peek().type is T.RPAREN:
            close = self._advance()
            return nodes.Tuple([], open_tok.span.to(close.span))

        elements: list[Node] = []
        had_comma = False
        while True:
            elements.append(self._parse_expr(0))
            tok = self._peek()
            if tok.type is T.COMMA:
                had_comma = True
                self._advance()
                if self._peek().type is T.RPAREN:  # trailing comma -> tuple
                    close = self._advance()
                    return nodes.Tuple(elements, open_tok.span.to(close.span))
                continue
            if tok.type is T.RPAREN:
                close = self._advance()
                span = open_tok.span.to(close.span)
                if had_comma:
                    return nodes.Tuple(elements, span)
                return nodes.Group(elements[0], span)
            if tok.type is T.EOF:
                raise self._error("unmatched '('; expected ')'", open_tok.span)
            raise self._error(
                f"unexpected {tok.describe()}; expected ',' or ')'", tok.span
            )

    def _parse_list(self, open_tok: Token) -> Node:
        """Parse ``[ ... ]``.

        Commas separate elements; a ``;`` separates *rows* and turns the literal
        into a :class:`Matrix` (``[1, 2; 3, 4]``). With no ``;`` the result is a
        plain :class:`List`.
        """
        if self._peek().type is T.RBRACK:
            close = self._advance()
            return nodes.List([], open_tok.span.to(close.span))

        rows: list[list[Node]] = []
        row: list[Node] = []
        is_matrix = False

        while True:
            row.append(self._parse_expr(0))
            tok = self._peek()

            if tok.type is T.COMMA:
                self._advance()
                if self._peek().type in (T.RBRACK, T.SEMI):
                    raise self._error("missing element after ','", self._peek().span)
                continue

            if tok.type is T.SEMI:
                self._advance()
                is_matrix = True
                rows.append(row)
                row = []
                if self._peek().type is T.RBRACK:
                    raise self._error("missing row after ';'", self._peek().span)
                continue

            if tok.type is T.RBRACK:
                close = self._advance()
                rows.append(row)
                span = open_tok.span.to(close.span)
                if not is_matrix:
                    return nodes.List(rows[0], span)
                width = len(rows[0])
                if any(len(r) != width for r in rows):
                    raise self._error(
                        "matrix rows must all have the same length", span
                    )
                return nodes.Matrix(rows, span)

            if tok.type is T.EOF:
                raise self._error("unmatched '['; expected ']'", open_tok.span)
            raise self._error(
                f"unexpected {tok.describe()}; expected ',', ';' or ']'", tok.span
            )


def parse(source: str) -> Node:
    """Parse ``source`` into an AST. Raises :class:`ParseError` on failure."""
    return Parser(source).parse()


def parse_program(source: str) -> list[Node]:
    """Parse ``source`` as a sequence of statements, one per line.

    A notebook cell may hold several statements on separate lines; this splits
    them and parses each, returning a list of ASTs in order. Because the lexer
    treats newlines as whitespace, the split is done on the *token* stream:
    tokens are grouped by their source line, and lines are accumulated into a
    statement until that group parses. So a statement that legitimately spans
    several lines (an unbalanced bracket on the first line, a trailing operator,
    a multi-line matrix) is rejoined automatically, while ``a = 1`` then ``a^2``
    on two lines become two statements.

    All tokens keep the absolute spans from a single tokenisation, so a
    :class:`ParseError` in any statement still reports the correct line/column
    and caret against the whole ``source``.
    """
    real = tokenize(source)[:-1]  # drop the trailing EOF used for grouping
    if not real:
        # Empty / whitespace-only: defer to the single-statement parser so the
        # caller gets the usual "unexpected end of input" error, unchanged.
        return [Parser(source).parse()]

    # Group tokens by the source line their start falls on.
    line_groups: list[list[Token]] = []
    current: list[Token] = []
    current_line = source.count("\n", 0, real[0].span.start)
    for tok in real:
        line = source.count("\n", 0, tok.span.start)
        if line != current_line and current:
            line_groups.append(current)
            current = []
        current_line = line
        current.append(tok)
    if current:
        line_groups.append(current)

    statements: list[Node] = []
    pending: list[Token] = []
    for group in line_groups:
        pending.extend(group)
        try:
            statements.append(_parse_token_group(source, pending))
        except ParseError:
            continue  # group may be an incomplete statement; pull the next line
        pending = []
    if pending:
        # A leftover group that never parsed cleanly: parse it once more so its
        # genuine error propagates to the caller.
        statements.append(_parse_token_group(source, pending))
    return statements


def _parse_token_group(source: str, tokens: list[Token]) -> Node:
    """Parse ``tokens`` (one statement's worth) against the full ``source``."""
    end = tokens[-1].span.end
    eof = Token(T.EOF, "", Span(end, end))
    return Parser(source, tokens=[*tokens, eof]).parse()
