//! Token definitions.

use crate::span::Span;

/// The kind of a lexical token.
///
/// `**` and `^` both lex to [`TokenType::Pow`] so the surface syntax accepts the
/// SymPy spelling as well as the conventional math one.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TokenType {
    Number,
    Ident,
    Plus,
    Minus,
    Star,
    Slash,
    Pow,
    Eq,
    /// `:=` — introduces a function definition (`f(x) := x^2`).
    Define,
    /// `;` — row separator inside a matrix literal (`[1, 2; 3, 4]`).
    Semicolon,
    LParen,
    RParen,
    LBrack,
    RBrack,
    Comma,
    Eof,
}

/// A lexed token. `text` borrows from the source string (zero-copy).
#[derive(Clone, Copy, Debug)]
pub struct Token<'a> {
    pub ttype: TokenType,
    pub text: &'a str,
    pub span: Span,
}

impl<'a> Token<'a> {
    /// Human-readable description used in error messages, matching the spec.
    pub fn describe(&self) -> String {
        match self.ttype {
            TokenType::Number => format!("number '{}'", self.text),
            TokenType::Ident => format!("identifier '{}'", self.text),
            TokenType::Eof => "end of input".to_string(),
            _ => format!("'{}'", self.text),
        }
    }
}
