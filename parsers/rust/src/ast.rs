//! AST node definitions.
//!
//! Design goals
//! ------------
//! * **Lazy / structural only.** Nodes record *what was written*, never a
//!   computed value. `2 + 3` is `Add(Number(2), Number(3))` — it is not folded
//!   to 5.
//! * **Span on every node.** [`Node::span`] points back into the source.
//! * **Clean displays.** `node.to_string()` reproduces the spec's notation
//!   exactly, e.g. `Add(Symbol("x"), Mul(Number(2), Symbol("y")))`. Spans are
//!   intentionally omitted so trees stay readable and easy to assert against.
//! * **Easy to walk.** [`Node::children`] exposes child nodes so a later visitor
//!   / compiler (SymPy, SciPy, NumPy backends) can traverse without
//!   special-casing.
//!
//! [`PartialEq`] compares structure only (spans are ignored), which keeps tests
//! and later rewrite passes simple.

use crate::span::Span;
use std::fmt;

/// A numeric literal value: an exact integer, or a float.
#[derive(Clone, Copy, Debug)]
pub enum NumValue {
    Int(i64),
    Float(f64),
}

impl NumValue {
    /// Canonical textual form, matching Python's `repr` for the spec examples
    /// (integers print bare; integral floats keep a trailing `.0`).
    pub fn repr(&self) -> String {
        match self {
            NumValue::Int(n) => n.to_string(),
            NumValue::Float(x) => {
                let s = format!("{x}");
                if s.contains('.') || s.contains('e') || s.contains('E') || s.contains("inf")
                    || s.contains("NaN")
                {
                    s
                } else {
                    format!("{s}.0")
                }
            }
        }
    }

    /// The value as an `f64` (the kernel evaluates in floating point).
    pub fn as_f64(&self) -> f64 {
        match self {
            NumValue::Int(n) => *n as f64,
            NumValue::Float(x) => *x,
        }
    }
}

impl PartialEq for NumValue {
    fn eq(&self, other: &Self) -> bool {
        // Python compares int vs float numerically (`2 == 2.0`).
        match (self, other) {
            (NumValue::Int(a), NumValue::Int(b)) => a == b,
            _ => self.as_f64() == other.as_f64(),
        }
    }
}

/// An AST node. Every variant carries its source [`Span`] as the final field.
#[derive(Clone, Debug)]
pub enum Node {
    /// A numeric literal. `raw` keeps the original text so no precision/notation
    /// is lost before the backend stage.
    Number(NumValue, String, Span),
    /// A non-numeric identifier.
    Symbol(String, Span),

    Add(Box<Node>, Box<Node>, Span),
    Sub(Box<Node>, Box<Node>, Span),
    Mul(Box<Node>, Box<Node>, Span),
    Div(Box<Node>, Box<Node>, Span),
    Pow(Box<Node>, Box<Node>, Span),
    /// Unary minus.
    Neg(Box<Node>, Span),

    /// A function application, e.g. `sin(x)` or `f(x, y)`.
    Call(String, Vec<Node>, Span),
    /// An explicitly parenthesized expression `( expr )`, kept (not unwrapped) so
    /// later stages can re-render and disambiguate implicit multiplication.
    Group(Box<Node>, Span),
    /// A parenthesized, comma-separated sequence: `(x, y)` or `()`.
    Tuple(Vec<Node>, Span),
    /// A bracketed, comma-separated sequence: `[x, y]` or `[]`.
    List(Vec<Node>, Span),
    /// A bracketed grid with `;` row separators: `[1, 2; 3, 4]`. `rows` is
    /// rectangular (the parser checks every row has the same length).
    Matrix(Vec<Vec<Node>>, Span),

    /// `lhs = rhs` where `lhs` is *not* a bare symbol.
    Equation(Box<Node>, Box<Node>, Span),
    /// `target = value` where `target` is a bare symbol.
    Assignment(Box<Node>, Box<Node>, Span),
    /// `name(params) := body` — a user function definition (uses `:=`, never
    /// `=`, so it is never confused with an assignment).
    FunctionDef(String, Vec<Node>, Box<Node>, Span),
}

impl Node {
    /// The source span of this node.
    pub fn span(&self) -> Span {
        use Node::*;
        match self {
            Number(_, _, s)
            | Symbol(_, s)
            | Neg(_, s)
            | Call(_, _, s)
            | Group(_, s)
            | Tuple(_, s)
            | List(_, s)
            | Matrix(_, s) => *s,
            Add(_, _, s)
            | Sub(_, _, s)
            | Mul(_, _, s)
            | Div(_, _, s)
            | Pow(_, _, s)
            | Equation(_, _, s)
            | Assignment(_, _, s)
            | FunctionDef(_, _, _, s) => *s,
        }
    }

    /// Direct child nodes, in source order, for generic traversal.
    pub fn children(&self) -> Vec<&Node> {
        use Node::*;
        match self {
            Number(..) | Symbol(..) => vec![],
            Add(l, r, _)
            | Sub(l, r, _)
            | Mul(l, r, _)
            | Div(l, r, _)
            | Pow(l, r, _)
            | Equation(l, r, _)
            | Assignment(l, r, _) => vec![l, r],
            Neg(o, _) => vec![o],
            Call(_, a, _) | Tuple(a, _) | List(a, _) => a.iter().collect(),
            Group(e, _) => vec![e],
            Matrix(rows, _) => rows.iter().flatten().collect(),
            FunctionDef(_, params, body, _) => {
                let mut v: Vec<&Node> = params.iter().collect();
                v.push(body);
                v
            }
        }
    }
}

/// Yield `node` and all descendants, depth-first (pre-order).
pub fn walk(node: &Node) -> Vec<&Node> {
    let mut out = Vec::new();
    fn go<'a>(n: &'a Node, out: &mut Vec<&'a Node>) {
        out.push(n);
        for c in n.children() {
            go(c, out);
        }
    }
    go(node, &mut out);
    out
}

impl PartialEq for Node {
    fn eq(&self, other: &Self) -> bool {
        use Node::*;
        match (self, other) {
            (Number(a, _, _), Number(b, _, _)) => a == b,
            (Symbol(a, _), Symbol(b, _)) => a == b,
            (Add(a, b, _), Add(c, d, _)) => a == c && b == d,
            (Sub(a, b, _), Sub(c, d, _)) => a == c && b == d,
            (Mul(a, b, _), Mul(c, d, _)) => a == c && b == d,
            (Div(a, b, _), Div(c, d, _)) => a == c && b == d,
            (Pow(a, b, _), Pow(c, d, _)) => a == c && b == d,
            (Neg(a, _), Neg(b, _)) => a == b,
            (Call(n, a, _), Call(m, b, _)) => n == m && a == b,
            (Group(a, _), Group(b, _)) => a == b,
            (Tuple(a, _), Tuple(b, _)) => a == b,
            (List(a, _), List(b, _)) => a == b,
            (Matrix(a, _), Matrix(b, _)) => a == b,
            (Equation(a, b, _), Equation(c, d, _)) => a == c && b == d,
            (Assignment(a, b, _), Assignment(c, d, _)) => a == c && b == d,
            (FunctionDef(n, p, b, _), FunctionDef(m, q, c, _)) => n == m && p == q && b == c,
            _ => false,
        }
    }
}

fn join(items: &[Node]) -> String {
    items
        .iter()
        .map(|n| n.to_string())
        .collect::<Vec<_>>()
        .join(", ")
}

/// Render matrix rows as `[[a, b], [c, d]]`.
fn join_rows(rows: &[Vec<Node>]) -> String {
    rows.iter()
        .map(|row| format!("[{}]", join(row)))
        .collect::<Vec<_>>()
        .join(", ")
}

impl fmt::Display for Node {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use Node::*;
        match self {
            Number(v, _, _) => write!(f, "Number({})", v.repr()),
            Symbol(n, _) => write!(f, "Symbol(\"{n}\")"),
            Add(l, r, _) => write!(f, "Add({l}, {r})"),
            Sub(l, r, _) => write!(f, "Sub({l}, {r})"),
            Mul(l, r, _) => write!(f, "Mul({l}, {r})"),
            Div(l, r, _) => write!(f, "Div({l}, {r})"),
            Pow(l, r, _) => write!(f, "Pow({l}, {r})"),
            Neg(o, _) => write!(f, "Neg({o})"),
            Call(n, a, _) => write!(f, "Call(\"{n}\", [{}])", join(a)),
            Group(e, _) => write!(f, "Group({e})"),
            Tuple(a, _) => write!(f, "Tuple([{}])", join(a)),
            List(a, _) => write!(f, "List([{}])", join(a)),
            Matrix(rows, _) => write!(f, "Matrix([{}])", join_rows(rows)),
            Equation(l, r, _) => write!(f, "Equation({l}, {r})"),
            Assignment(l, r, _) => write!(f, "Assignment({l}, {r})"),
            FunctionDef(n, p, b, _) => write!(f, "FunctionDef(\"{n}\", [{}], {b})", join(p)),
        }
    }
}
