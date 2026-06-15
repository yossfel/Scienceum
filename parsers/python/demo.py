"""Runnable showcase: prints the parse tree for a range of inputs, then a few
deliberately broken inputs with their rendered error locations.

    python demo.py
"""

from __future__ import annotations

from scienceum import ParseError, parse

GOOD = [
    "x + 2*y",
    "sin(x^2)",
    "x^2 + 1 = 0",
    "f(x, y) + 3z",
    "(x + 1)(x - 1)",
    "a = x + 1",
    "2x^2 - 3.5e-2",
    "log(x) / (y + 1)",
    "[x, y, T]",
    "(x, y)",
    "-x^2 + 2^3^2",
]

BAD = [
    "(x + 1",
    "x @ y",
    "f(x,)",
    "x = = 0",
    "[1, 2",
]


def main() -> None:
    print("=" * 60)
    print("PARSED SUCCESSFULLY")
    print("=" * 60)
    for src in GOOD:
        print(f"\n  {src}")
        print(f"    -> {parse(src)!r}")

    print("\n" + "=" * 60)
    print("ERRORS")
    print("=" * 60)
    for src in BAD:
        print(f"\n  {src}")
        try:
            parse(src)
        except ParseError as e:
            for line in e.render().splitlines():
                print(f"    {line}")


if __name__ == "__main__":
    main()
