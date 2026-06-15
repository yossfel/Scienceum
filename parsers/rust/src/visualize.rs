//! AST visualization — turn a parse tree into something you can *see*.
//!
//! Two renderers, both dependency-free:
//!
//! * [`tree_string`] — a Unicode "box-drawing" tree for the terminal, e.g.
//!
//!   ```text
//!   Add
//!   ├─ Symbol "x"
//!   └─ Mul
//!      ├─ Number 2
//!      └─ Symbol "y"
//!   ```
//!
//! * [`to_dot`] — Graphviz `DOT` source. It returns *text*; you render it with
//!   the standalone `dot` tool (`dot -Tpng tree.dot -o tree.png`). Emitting DOT
//!   rather than calling a graphviz binding keeps this free of dependencies.
//!
//! Both walk the AST through the generic [`Node::children`] interface, so they
//! automatically cover every node variant the parser can produce.

use crate::ast::Node;
use std::fmt::Write as _;

/// A short, human-friendly label for a single node (no children).
///
/// Leaves show their payload (`Number 2`, `Symbol "x"`); operators and compound
/// nodes show just their kind — the children carry the rest.
pub fn label(node: &Node) -> String {
    use Node::*;
    match node {
        Number(_, raw, _) => format!("Number {raw}"),
        Symbol(name, _) => format!("Symbol \"{name}\""),
        Call(name, _, _) => format!("Call \"{name}\""),
        Add(..) => "Add".into(),
        Sub(..) => "Sub".into(),
        Mul(..) => "Mul".into(),
        Div(..) => "Div".into(),
        Pow(..) => "Pow".into(),
        Neg(..) => "Neg".into(),
        Group(..) => "Group".into(),
        Tuple(..) => "Tuple".into(),
        List(..) => "List".into(),
        Matrix(rows, _) => format!("Matrix {}x{}", rows.len(), rows.first().map_or(0, |r| r.len())),
        Equation(..) => "Equation".into(),
        Assignment(..) => "Assignment".into(),
        FunctionDef(name, _, _, _) => format!("FunctionDef \"{name}\""),
    }
}

/// Render `node` as a multi-line Unicode tree.
///
/// The algorithm is the classic "prefix accumulation" used by `tree(1)`: walking
/// down, each level inherits its parent's prefix and appends either a branch
/// connector (`├─`) for a middle child or an elbow (`└─`) for the last one; the
/// *continuation* prefix passed to grandchildren is `│` under a branch and a
/// blank under an elbow, which is what draws the vertical guides.
pub fn tree_string(node: &Node) -> String {
    let mut out = label(node);

    fn render(children: &[&Node], prefix: &str, out: &mut String) {
        let n = children.len();
        for (i, child) in children.iter().enumerate() {
            let last = i == n - 1;
            let connector = if last { "└─ " } else { "├─ " };
            let _ = write!(out, "\n{prefix}{connector}{}", label(child));
            // Children of a last node sit under blank space; otherwise under "│".
            let extension = if last { "   " } else { "│  " };
            let child_prefix = format!("{prefix}{extension}");
            render(&child.children(), &child_prefix, out);
        }
    }

    render(&node.children(), "", &mut out);
    out
}

/// Escape a label for inclusion in a DOT double-quoted string.
fn dot_escape(text: &str) -> String {
    text.replace('\\', "\\\\").replace('"', "\\\"")
}

/// Render `node` as Graphviz DOT source.
///
/// Every node becomes a vertex with a stable integer id (assigned in pre-order)
/// and an edge to each of its children. The result is plain text — feed it to
/// `dot` to get an image.
pub fn to_dot(node: &Node) -> String {
    let mut out = String::from("digraph AST {\n  node [shape=box, fontname=monospace];\n");
    let mut counter: usize = 0;

    fn emit(n: &Node, counter: &mut usize, out: &mut String) -> usize {
        let my_id = *counter;
        *counter += 1;
        let _ = writeln!(out, "  n{my_id} [label=\"{}\"];", dot_escape(&label(n)));
        for child in n.children() {
            let child_id = emit(child, counter, out);
            let _ = writeln!(out, "  n{my_id} -> n{child_id};");
        }
        my_id
    }

    emit(node, &mut counter, &mut out);
    out.push('}');
    out
}
