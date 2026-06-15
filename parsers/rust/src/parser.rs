//! Pratt (top-down operator precedence) parser.
//!
//! The parser turns a token stream into an AST. It never evaluates, simplifies,
//! or substitutes — it only records structure.
//!
//! Precedence is encoded as `(left_bp, right_bp)` binding-power pairs. A larger
//! number binds tighter. Left-associative operators use `right_bp = left_bp + 1`
//! (so an equal-precedence operator to the right stops the loop); the
//! right-associative `^` uses `right_bp = left_bp - 1` (so it nests rightward).
//!
//! Implicit multiplication is handled in the infix loop: whenever a fully parsed
//! operand is followed by a token that *starts a new operand* (a number,
//! identifier, `(` or `[`), an invisible `*` is inserted at multiplication
//! precedence. Thus `2x` -> `Mul(2, x)` and `(x+1)(x-1)` ->
//! `Mul(Group(...), Group(...))`.

use crate::ast::{Node, NumValue};
use crate::error::ParseError;
use crate::lexer::tokenize;
use crate::span::Span;
use crate::token::{Token, TokenType as T};

const PREFIX_BP: u8 = 35; // unary +/-: tighter than * but looser than ^
const IMPLICIT_MUL: (u8, u8) = (30, 31);

/// Left/right binding powers for an infix operator, or `None` if `t` is not one.
fn infix_bp(t: T) -> Option<(u8, u8)> {
    match t {
        T::Plus | T::Minus => Some((20, 21)),
        T::Star | T::Slash => Some((30, 31)),
        T::Pow => Some((40, 39)), // right-associative
        _ => None,
    }
}

/// Build the binary-operator node corresponding to `t`.
fn make_binop(t: T, left: Node, right: Node, span: Span) -> Node {
    let (l, r) = (Box::new(left), Box::new(right));
    match t {
        T::Plus => Node::Add(l, r, span),
        T::Minus => Node::Sub(l, r, span),
        T::Star => Node::Mul(l, r, span),
        T::Slash => Node::Div(l, r, span),
        T::Pow => Node::Pow(l, r, span),
        _ => unreachable!("make_binop called with non-operator token"),
    }
}

/// Tokens that can begin an operand -> trigger implicit multiplication.
fn starts_atom(t: T) -> bool {
    matches!(t, T::Number | T::Ident | T::LParen | T::LBrack)
}

/// A reusable parser over one source string.
pub struct Parser<'a> {
    source: &'a str,
    tokens: Vec<Token<'a>>,
    pos: usize,
}

impl<'a> Parser<'a> {
    pub fn new(source: &'a str) -> Result<Self, ParseError> {
        let tokens = tokenize(source)?;
        Ok(Parser {
            source,
            tokens,
            pos: 0,
        })
    }

    // -- token cursor -------------------------------------------------------
    #[inline]
    fn peek(&self) -> Token<'a> {
        self.tokens[self.pos]
    }

    #[inline]
    fn advance(&mut self) -> Token<'a> {
        let tok = self.tokens[self.pos];
        if tok.ttype != T::Eof {
            self.pos += 1;
        }
        tok
    }

    fn error(&self, message: impl Into<String>, span: Span) -> ParseError {
        ParseError::new(message, span, Some(self.source.to_string()))
    }

    // -- entry point --------------------------------------------------------
    /// Parse a single statement and require that the whole input is used.
    pub fn parse(&mut self) -> Result<Node, ParseError> {
        let node = self.parse_statement()?;
        let tok = self.peek();
        if tok.ttype != T::Eof {
            return Err(self.error(
                format!("unexpected {}; expected end of input", tok.describe()),
                tok.span,
            ));
        }
        Ok(node)
    }

    fn parse_statement(&mut self) -> Result<Node, ParseError> {
        let left = self.parse_expr(0)?;

        if self.peek().ttype == T::Define {
            return self.parse_funcdef(left);
        }
        if self.peek().ttype != T::Eq {
            return Ok(left);
        }

        self.advance(); // consume '='
        let right = self.parse_expr(0)?;

        let nxt = self.peek();
        if nxt.ttype == T::Eq {
            return Err(self.error(
                "unexpected '='; chained '=' in a single statement is not allowed",
                nxt.span,
            ));
        }

        let span = left.span().to(right.span());
        if matches!(left, Node::Symbol(..)) {
            Ok(Node::Assignment(Box::new(left), Box::new(right), span))
        } else {
            Ok(Node::Equation(Box::new(left), Box::new(right), span))
        }
    }

    /// Parse `f(x [, y ...]) := body` from an already-parsed signature.
    ///
    /// The left-hand side must be a `Call` whose arguments are all bare symbols
    /// (the parameters). `:=` differs from `=` so a definition is never confused
    /// with an assignment.
    fn parse_funcdef(&mut self, signature: Node) -> Result<Node, ParseError> {
        self.advance(); // consume ':='
        let Node::Call(name, args, sig_span) = signature else {
            return Err(self.error(
                "left of ':=' must be a function signature like 'f(x)'",
                signature.span(),
            ));
        };
        let mut params = Vec::with_capacity(args.len());
        for arg in args {
            if !matches!(arg, Node::Symbol(..)) {
                return Err(self.error(
                    "function parameters must be plain names, e.g. 'f(x, y)'",
                    arg.span(),
                ));
            }
            params.push(arg);
        }

        let body = self.parse_expr(0)?;
        if self.peek().ttype == T::Define {
            return Err(self.error(
                "unexpected ':='; chained ':=' in a single statement is not allowed",
                self.peek().span,
            ));
        }
        let span = sig_span.to(body.span());
        Ok(Node::FunctionDef(name, params, Box::new(body), span))
    }

    // -- expression (Pratt core) -------------------------------------------
    fn parse_expr(&mut self, min_bp: u8) -> Result<Node, ParseError> {
        let mut left = self.nud()?;

        loop {
            let tok = self.peek();
            let t = tok.ttype;

            if let Some((lbp, rbp)) = infix_bp(t) {
                if lbp < min_bp {
                    break;
                }
                self.advance();
                let right = self.parse_expr(rbp)?;
                let span = left.span().to(right.span());
                left = make_binop(t, left, right, span);
            } else if starts_atom(t) {
                let (lbp, rbp) = IMPLICIT_MUL;
                if lbp < min_bp {
                    break;
                }
                let right = self.parse_expr(rbp)?;
                let span = left.span().to(right.span());
                left = Node::Mul(Box::new(left), Box::new(right), span);
            } else {
                break;
            }
        }

        Ok(left)
    }

    // -- prefix / atoms (nud = "null denotation") --------------------------
    fn nud(&mut self) -> Result<Node, ParseError> {
        let tok = self.peek();
        match tok.ttype {
            T::Number => {
                self.advance();
                Ok(self.make_number(tok))
            }
            T::Ident => {
                self.advance();
                if self.peek().ttype == T::LParen {
                    self.parse_call(tok)
                } else {
                    Ok(Node::Symbol(tok.text.to_string(), tok.span))
                }
            }
            T::LParen => {
                self.advance();
                self.parse_paren(tok)
            }
            T::LBrack => {
                self.advance();
                self.parse_list(tok)
            }
            T::Minus => {
                self.advance();
                let operand = self.parse_expr(PREFIX_BP)?;
                let span = tok.span.to(operand.span());
                Ok(Node::Neg(Box::new(operand), span))
            }
            T::Plus => {
                // Unary plus is the identity; drop it but keep the operand's span.
                self.advance();
                self.parse_expr(PREFIX_BP)
            }
            T::Eof => Err(self.error("unexpected end of input; expected an expression", tok.span)),
            _ => Err(self.error(
                format!("unexpected {}; expected an expression", tok.describe()),
                tok.span,
            )),
        }
    }

    fn make_number(&self, tok: Token<'a>) -> Node {
        let text = tok.text;
        let is_float = text.contains('.') || text.contains('e') || text.contains('E');
        let value = if is_float {
            NumValue::Float(text.parse::<f64>().unwrap_or(f64::NAN))
        } else {
            // Fall back to float if the integer overflows i64, preserving `raw`.
            match text.parse::<i64>() {
                Ok(n) => NumValue::Int(n),
                Err(_) => NumValue::Float(text.parse::<f64>().unwrap_or(f64::NAN)),
            }
        };
        Node::Number(value, text.to_string(), tok.span)
    }

    // -- compound forms -----------------------------------------------------
    fn parse_call(&mut self, name_tok: Token<'a>) -> Result<Node, ParseError> {
        self.advance(); // consume '('
        let mut args: Vec<Node> = Vec::new();

        if self.peek().ttype == T::RParen {
            let close = self.advance();
            let span = name_tok.span.to(close.span);
            return Ok(Node::Call(name_tok.text.to_string(), args, span));
        }

        loop {
            args.push(self.parse_expr(0)?);
            let tok = self.peek();
            match tok.ttype {
                T::Comma => {
                    self.advance();
                    if self.peek().ttype == T::RParen {
                        return Err(self.error("missing argument after ','", self.peek().span));
                    }
                }
                T::RParen => {
                    let close = self.advance();
                    let span = name_tok.span.to(close.span);
                    return Ok(Node::Call(name_tok.text.to_string(), args, span));
                }
                T::Eof => {
                    return Err(self.error(
                        "unmatched '(' in function call; expected ')'",
                        name_tok.span,
                    ));
                }
                _ => {
                    return Err(self.error(
                        format!(
                            "unexpected {}; expected ',' or ')' in argument list",
                            tok.describe()
                        ),
                        tok.span,
                    ));
                }
            }
        }
    }

    fn parse_paren(&mut self, open_tok: Token<'a>) -> Result<Node, ParseError> {
        if self.peek().ttype == T::RParen {
            let close = self.advance();
            return Ok(Node::Tuple(vec![], open_tok.span.to(close.span)));
        }

        let mut elements: Vec<Node> = Vec::new();
        let mut had_comma = false;
        loop {
            elements.push(self.parse_expr(0)?);
            let tok = self.peek();
            match tok.ttype {
                T::Comma => {
                    had_comma = true;
                    self.advance();
                    if self.peek().ttype == T::RParen {
                        // trailing comma -> tuple
                        let close = self.advance();
                        return Ok(Node::Tuple(elements, open_tok.span.to(close.span)));
                    }
                }
                T::RParen => {
                    let close = self.advance();
                    let span = open_tok.span.to(close.span);
                    return Ok(if had_comma {
                        Node::Tuple(elements, span)
                    } else {
                        Node::Group(Box::new(elements.into_iter().next().unwrap()), span)
                    });
                }
                T::Eof => return Err(self.error("unmatched '('; expected ')'", open_tok.span)),
                _ => {
                    return Err(self.error(
                        format!("unexpected {}; expected ',' or ')'", tok.describe()),
                        tok.span,
                    ));
                }
            }
        }
    }

    /// Parse `[ ... ]`. Commas separate elements; a `;` separates *rows* and
    /// turns the literal into a [`Node::Matrix`] (`[1, 2; 3, 4]`). With no `;`
    /// the result is a plain [`Node::List`].
    fn parse_list(&mut self, open_tok: Token<'a>) -> Result<Node, ParseError> {
        if self.peek().ttype == T::RBrack {
            let close = self.advance();
            return Ok(Node::List(vec![], open_tok.span.to(close.span)));
        }

        let mut rows: Vec<Vec<Node>> = Vec::new();
        let mut row: Vec<Node> = Vec::new();
        let mut is_matrix = false;

        loop {
            row.push(self.parse_expr(0)?);
            let tok = self.peek();
            match tok.ttype {
                T::Comma => {
                    self.advance();
                    if matches!(self.peek().ttype, T::RBrack | T::Semicolon) {
                        return Err(self.error("missing element after ','", self.peek().span));
                    }
                }
                T::Semicolon => {
                    self.advance();
                    is_matrix = true;
                    rows.push(std::mem::take(&mut row));
                    if self.peek().ttype == T::RBrack {
                        return Err(self.error("missing row after ';'", self.peek().span));
                    }
                }
                T::RBrack => {
                    let close = self.advance();
                    let span = open_tok.span.to(close.span);
                    rows.push(row);
                    if !is_matrix {
                        return Ok(Node::List(rows.into_iter().next().unwrap(), span));
                    }
                    let width = rows[0].len();
                    if rows.iter().any(|r| r.len() != width) {
                        return Err(self.error("matrix rows must all have the same length", span));
                    }
                    return Ok(Node::Matrix(rows, span));
                }
                T::Eof => return Err(self.error("unmatched '['; expected ']'", open_tok.span)),
                _ => {
                    return Err(self.error(
                        format!("unexpected {}; expected ',', ';' or ']'", tok.describe()),
                        tok.span,
                    ));
                }
            }
        }
    }
}

/// Parse `source` into an AST. Returns a [`ParseError`] on failure.
pub fn parse(source: &str) -> Result<Node, ParseError> {
    Parser::new(source)?.parse()
}
