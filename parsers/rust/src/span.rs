//! Source spans.
//!
//! Every AST node and every token carries a [`Span`] so that later stages
//! (symbolic evaluation, solving, plotting) and error messages can point back
//! to the exact characters in the original source.
//!
//! Offsets are byte offsets into the UTF-8 source string. `start` is inclusive,
//! `end` is exclusive (Rust slice semantics: `&source[start..end]` returns the
//! spanned text). For the ASCII math notation this parser targets, byte offsets
//! coincide with character offsets; span boundaries always land on `char`
//! boundaries, so slicing never panics.

/// A half-open byte range `[start, end)` into the source.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Span {
    pub start: usize,
    pub end: usize,
}

impl Span {
    /// Construct a span. Panics in debug builds if `end < start` (a parser bug).
    #[inline]
    pub fn new(start: usize, end: usize) -> Self {
        debug_assert!(end >= start, "invalid span: ({start}, {end})");
        Span { start, end }
    }

    /// Return the smallest span covering both `self` and `other`.
    #[inline]
    pub fn to(self, other: Span) -> Span {
        Span::new(self.start.min(other.start), self.end.max(other.end))
    }

    /// The spanned slice of `source`.
    #[inline]
    pub fn slice<'a>(&self, source: &'a str) -> &'a str {
        &source[self.start..self.end]
    }

    /// 1-based `(line, column)` of `start` within `source`.
    pub fn line_col(&self, source: &str) -> (usize, usize) {
        let prefix = &source[..self.start];
        let line = prefix.bytes().filter(|&b| b == b'\n').count() + 1;
        let col = match prefix.rfind('\n') {
            // column counted from just after the last newline (1-based)
            Some(nl) => self.start - nl,
            None => self.start + 1,
        };
        (line, col)
    }
}

impl std::fmt::Debug for Span {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Span({}, {})", self.start, self.end)
    }
}
