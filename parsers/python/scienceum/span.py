"""Source spans.

Every AST node and every token carries a :class:`Span` so that later stages
(symbolic evaluation, solving, plotting) and error messages can point back to
the exact characters in the original source.

Offsets are 0-based character offsets into the source string. ``start`` is
inclusive, ``end`` is exclusive (Python slice semantics: ``source[start:end]``
returns the spanned text).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Span:
    start: int
    end: int

    def __post_init__(self) -> None:
        if self.start < 0 or self.end < self.start:
            raise ValueError(f"invalid span: ({self.start}, {self.end})")

    def to(self, other: "Span") -> "Span":
        """Return the smallest span covering both ``self`` and ``other``."""
        return Span(min(self.start, other.start), max(self.end, other.end))

    def slice(self, source: str) -> str:
        return source[self.start : self.end]

    def line_col(self, source: str) -> tuple[int, int]:
        """1-based (line, column) of ``start`` within ``source``."""
        line = source.count("\n", 0, self.start) + 1
        last_nl = source.rfind("\n", 0, self.start)
        col = self.start - last_nl  # works even when last_nl == -1
        return line, col

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Span({self.start}, {self.end})"
