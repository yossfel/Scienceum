//! Lexer: source string -> vector of tokens.
//!
//! A hand-written, allocation-free scanner (no regex dependency) for speed. It
//! recognizes numbers (integers, decimals and scientific notation), identifiers,
//! the operator/punctuation set, and skips whitespace. Anything else is an
//! "invalid token" error reported with its span.
//!
//! `**` and `^` both lex to [`TokenType::Pow`] so the surface syntax accepts the
//! SymPy spelling as well as the conventional math one.

use crate::error::ParseError;
use crate::span::Span;
use crate::token::{Token, TokenType};

#[inline]
fn is_ident_start(b: u8) -> bool {
    b == b'_' || b.is_ascii_alphabetic()
}

#[inline]
fn is_ident_continue(b: u8) -> bool {
    b == b'_' || b.is_ascii_alphanumeric()
}

/// Tokenize `source`. Returns an `EOF`-terminated vector, or the first
/// [`ParseError`] for an invalid character.
pub fn tokenize(source: &str) -> Result<Vec<Token<'_>>, ParseError> {
    let bytes = source.as_bytes();
    let len = bytes.len();
    // Most tokens are a few bytes; this over-reserves slightly but avoids regrowth.
    let mut tokens: Vec<Token<'_>> = Vec::with_capacity(len / 2 + 1);
    let mut i = 0;

    while i < len {
        let c = bytes[i];

        // -- whitespace (skip) ------------------------------------------------
        if c == b' ' || c == b'\t' || c == b'\n' || c == b'\r' || c == 0x0b || c == 0x0c {
            i += 1;
            continue;
        }

        let start = i;

        // -- number: (\d+\.\d* | \.\d+ | \d+) ([eE][+-]?\d+)? -----------------
        if c.is_ascii_digit() || (c == b'.' && i + 1 < len && bytes[i + 1].is_ascii_digit()) {
            if c.is_ascii_digit() {
                while i < len && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                if i < len && bytes[i] == b'.' {
                    i += 1;
                    while i < len && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                }
            } else {
                // leading '.' followed by at least one digit (checked above)
                i += 1;
                while i < len && bytes[i].is_ascii_digit() {
                    i += 1;
                }
            }
            // optional exponent — only consumed if it fully matches
            if i < len && (bytes[i] == b'e' || bytes[i] == b'E') {
                let mut j = i + 1;
                if j < len && (bytes[j] == b'+' || bytes[j] == b'-') {
                    j += 1;
                }
                if j < len && bytes[j].is_ascii_digit() {
                    while j < len && bytes[j].is_ascii_digit() {
                        j += 1;
                    }
                    i = j;
                }
            }
            tokens.push(tok(TokenType::Number, source, start, i));
            continue;
        }

        // -- identifier: [A-Za-z_][A-Za-z0-9_]* ------------------------------
        if is_ident_start(c) {
            i += 1;
            while i < len && is_ident_continue(bytes[i]) {
                i += 1;
            }
            tokens.push(tok(TokenType::Ident, source, start, i));
            continue;
        }

        // -- operators & punctuation -----------------------------------------
        let (ttype, end) = match c {
            b'*' if i + 1 < len && bytes[i + 1] == b'*' => (TokenType::Pow, i + 2),
            b'*' => (TokenType::Star, i + 1),
            b'^' => (TokenType::Pow, i + 1),
            b'+' => (TokenType::Plus, i + 1),
            b'-' => (TokenType::Minus, i + 1),
            b'/' => (TokenType::Slash, i + 1),
            b':' if i + 1 < len && bytes[i + 1] == b'=' => (TokenType::Define, i + 2),
            b'=' => (TokenType::Eq, i + 1),
            b';' => (TokenType::Semicolon, i + 1),
            b'(' => (TokenType::LParen, i + 1),
            b')' => (TokenType::RParen, i + 1),
            b'[' => (TokenType::LBrack, i + 1),
            b']' => (TokenType::RBrack, i + 1),
            b',' => (TokenType::Comma, i + 1),
            _ => {
                // invalid token — report the offending character (UTF-8 aware so
                // the span lands on a char boundary even for multibyte input).
                let ch = source[start..].chars().next().unwrap();
                let end = start + ch.len_utf8();
                return Err(ParseError::new(
                    format!("invalid token '{ch}'"),
                    Span::new(start, end),
                    Some(source.to_string()),
                ));
            }
        };
        tokens.push(tok(ttype, source, i, end));
        i = end;
    }

    tokens.push(Token {
        ttype: TokenType::Eof,
        text: "",
        span: Span::new(len, len),
    });
    Ok(tokens)
}

#[inline]
fn tok(ttype: TokenType, source: &str, start: usize, end: usize) -> Token<'_> {
    Token {
        ttype,
        text: &source[start..end],
        span: Span::new(start, end),
    }
}
