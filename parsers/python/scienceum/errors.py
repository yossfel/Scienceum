"""Parser errors.

A single exception type carries a message plus the :class:`Span` it refers to.
:meth:`ParseError.render` produces a human-friendly, caret-annotated view of
the offending location so callers can show *exactly* where parsing failed.
"""

from __future__ import annotations

from .span import Span


class ParseError(Exception):
    def __init__(self, message: str, span: Span, source: str | None = None) -> None:
        self.message = message
        self.span = span
        self.source = source
        super().__init__(message)

    def with_source(self, source: str) -> "ParseError":
        """Attach (or replace) the source so :meth:`render` can show context."""
        self.source = source
        return self

    def render(self, source: str | None = None) -> str:
        source = source if source is not None else self.source
        if source is None:
            return f"ParseError: {self.message}"

        line, col = self.span.line_col(source)
        lines = source.splitlines() or [""]
        text = lines[min(line - 1, len(lines) - 1)]

        width = max(1, self.span.end - self.span.start)
        caret = " " * (col - 1) + "^" + "~" * (width - 1)

        gutter = f"{line} | "
        pad = " " * (len(gutter) - 2) + "| "
        return (
            f"ParseError: {self.message}\n"
            f"  at line {line}, column {col}\n"
            f"{gutter}{text}\n"
            f"{pad}{caret}"
        )

    def __str__(self) -> str:
        if self.source is not None:
            return self.render()
        return self.message
