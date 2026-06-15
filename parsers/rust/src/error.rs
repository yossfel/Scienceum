//! Parser errors.
//!
//! A single error type carries a message plus the [`Span`] it refers to.
//! [`ParseError::render`] produces a human-friendly, caret-annotated view of the
//! offending location so callers can show *exactly* where parsing failed.

use crate::span::Span;
use std::fmt;

/// The one and only error type the lexer/parser produce.
#[derive(Clone, Debug)]
pub struct ParseError {
    pub message: String,
    pub span: Span,
    pub source: Option<String>,
}

impl ParseError {
    pub fn new(message: impl Into<String>, span: Span, source: Option<String>) -> Self {
        ParseError {
            message: message.into(),
            span,
            source,
        }
    }

    /// Attach (or replace) the source so [`render`](Self::render) can show context.
    pub fn with_source(mut self, source: impl Into<String>) -> Self {
        self.source = Some(source.into());
        self
    }

    /// Render a caret-annotated view of the error location.
    ///
    /// ```text
    /// ParseError: unmatched '('; expected ')'
    ///   at line 1, column 1
    /// 1 | (x + 1
    ///   | ^
    /// ```
    pub fn render(&self) -> String {
        self.render_with(self.source.as_deref())
    }

    /// Like [`render`](Self::render) but with an explicit source override.
    pub fn render_with(&self, source: Option<&str>) -> String {
        let Some(source) = source else {
            return format!("ParseError: {}", self.message);
        };

        let (line, col) = self.span.line_col(source);
        let lines: Vec<&str> = {
            let collected: Vec<&str> = source.lines().collect();
            if collected.is_empty() {
                vec![""]
            } else {
                collected
            }
        };
        let text = lines[(line - 1).min(lines.len() - 1)];

        let width = (self.span.end - self.span.start).max(1);
        let mut caret = String::new();
        caret.push_str(&" ".repeat(col - 1));
        caret.push('^');
        caret.push_str(&"~".repeat(width - 1));

        let gutter = format!("{line} | ");
        let pad = format!("{}| ", " ".repeat(gutter.len() - 2));

        format!(
            "ParseError: {}\n  at line {}, column {}\n{}{}\n{}{}",
            self.message, line, col, gutter, text, pad, caret
        )
    }
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.source.is_some() {
            f.write_str(&self.render())
        } else {
            f.write_str(&self.message)
        }
    }
}

impl std::error::Error for ParseError {}
