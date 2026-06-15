"""AST visualization -- turn a parse tree into something you can *see*.

Two renderers, both dependency-free:

* :func:`tree_string` -- a Unicode "box-drawing" tree for the terminal, e.g.

      Add
      ├─ Symbol "x"
      └─ Mul
         ├─ Number 2
         └─ Symbol "y"

* :func:`to_dot` -- Graphviz `DOT` source. It emits *text*; you render it with
  the standalone `dot` tool (``dot -Tpng tree.dot -o tree.png``). Producing DOT
  rather than calling a Python graphviz binding keeps this module free of any
  third-party dependency.

Both walk the AST through the generic :pyattr:`Node.children` interface, so they
automatically cover every node type the parser can produce.

Run it directly::

    python -m scienceum.visualize "x + 2*y"          # prints the tree
    python -m scienceum.visualize --dot "sin(x^2)"   # prints DOT source
"""

from __future__ import annotations

import sys

from . import nodes
from .nodes import Node


# --------------------------------------------------------------------------
# Node labels
# --------------------------------------------------------------------------
def label(node: Node) -> str:
    """A short, human-friendly label for a single node (no children).

    Leaves show their payload (``Number 2``, ``Symbol "x"``); operators and
    compound nodes show just their kind -- the children carry the rest.
    """
    if isinstance(node, nodes.Number):
        return f"Number {node.raw}"
    if isinstance(node, nodes.Symbol):
        return f'Symbol "{node.name}"'
    if isinstance(node, nodes.Call):
        return f'Call "{node.name}"'
    # Add, Sub, Mul, Div, Pow, Neg, Group, Tuple, List, Equation, Assignment
    return type(node).__name__


# --------------------------------------------------------------------------
# Unicode tree
# --------------------------------------------------------------------------
def tree_string(node: Node) -> str:
    """Render ``node`` as a multi-line Unicode tree.

    The algorithm is the classic "prefix accumulation" used by ``tree(1)``:
    walking down, each level inherits its parent's prefix and appends either a
    branch connector (``├─``) for a middle child or an elbow (``└─``) for the
    last one; the *continuation* prefix passed to grandchildren is ``│`` under a
    branch and a blank under an elbow, which is what draws the vertical guides.
    """
    out: list[str] = [label(node)]

    def render(children: list[Node], prefix: str) -> None:
        for i, child in enumerate(children):
            last = i == len(children) - 1
            connector = "└─ " if last else "├─ "
            out.append(f"{prefix}{connector}{label(child)}")
            # Children of a last node sit under blank space; otherwise under "│".
            extension = "   " if last else "│  "
            render(child.children, prefix + extension)

    render(node.children, "")
    return "\n".join(out)


# --------------------------------------------------------------------------
# Graphviz DOT
# --------------------------------------------------------------------------
def _dot_escape(text: str) -> str:
    """Escape a label for inclusion in a DOT double-quoted string."""
    return text.replace("\\", "\\\\").replace('"', '\\"')


def to_dot(node: Node, name: str = "AST") -> str:
    """Render ``node`` as Graphviz DOT source.

    Every node becomes a vertex with a stable integer id (assigned in pre-order)
    and an edge to each of its children. The result is plain text -- feed it to
    ``dot`` to get an image.
    """
    lines = [f"digraph {name} {{", "  node [shape=box, fontname=monospace];"]
    counter = [0]  # boxed int so the nested helper can mutate it

    def emit(n: Node) -> int:
        my_id = counter[0]
        counter[0] += 1
        lines.append(f'  n{my_id} [label="{_dot_escape(label(n))}"];')
        for child in n.children:
            child_id = emit(child)
            lines.append(f"  n{my_id} -> n{child_id};")
        return my_id

    emit(node)
    lines.append("}")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    # The tree uses Unicode box-drawing glyphs; force UTF-8 so it prints on
    # consoles whose default encoding (e.g. Windows cp1252) cannot represent them.
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8")

    argv = list(sys.argv[1:] if argv is None else argv)
    as_dot = False
    if argv and argv[0] in ("--dot", "-d"):
        as_dot = True
        argv = argv[1:]

    if not argv:
        print('usage: python -m scienceum.visualize [--dot] "<expression>"', file=sys.stderr)
        return 2

    from .errors import ParseError
    from .parser import parse

    source = " ".join(argv)
    try:
        tree = parse(source)
    except ParseError as err:
        print(err.render(), file=sys.stderr)
        return 1

    print(to_dot(tree) if as_dot else tree_string(tree))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
