//! Tests covering the specification's worked examples and the error cases.
//! Ported 1:1 from the Python `tests/test_parser.py`.
//!
//! Run with:  cargo test

use scienceum::{parse, walk, Node};

/// Parse `src` and assert its canonical display matches `expected`.
fn check(src: &str, expected: &str) {
    let node = parse(src).unwrap_or_else(|e| panic!("parse({src:?}) failed: {}", e.message));
    assert_eq!(node.to_string(), expected, "input: {src:?}");
}

// --------------------------------------------------------------------------
// Spec showcase examples (assert on the canonical display).
// --------------------------------------------------------------------------
#[test]
fn showcase() {
    check("x + 2*y", r#"Add(Symbol("x"), Mul(Number(2), Symbol("y")))"#);
    check("sin(x^2)", r#"Call("sin", [Pow(Symbol("x"), Number(2))])"#);
    check(
        "x^2 + 1 = 0",
        r#"Equation(Add(Pow(Symbol("x"), Number(2)), Number(1)), Number(0))"#,
    );
    check(
        "f(x, y) + 3z",
        r#"Add(Call("f", [Symbol("x"), Symbol("y")]), Mul(Number(3), Symbol("z")))"#,
    );
    check(
        "(x + 1)(x - 1)",
        r#"Mul(Group(Add(Symbol("x"), Number(1))), Group(Sub(Symbol("x"), Number(1))))"#,
    );
    check(
        "a = x + 1",
        r#"Assignment(Symbol("a"), Add(Symbol("x"), Number(1)))"#,
    );
}

// --------------------------------------------------------------------------
// Lexing / literals.
// --------------------------------------------------------------------------
#[test]
fn literals() {
    check("42", "Number(42)");
    check("3.14", "Number(3.14)");
    check(".5", "Number(0.5)");
    check("2.", "Number(2.0)");
    check("2.5e-3", "Number(0.0025)");
    check("1E+10", "Number(10000000000.0)");
    check("phi", r#"Symbol("phi")"#);
    check("a1", r#"Symbol("a1")"#);
    check("T", r#"Symbol("T")"#);
}

// --------------------------------------------------------------------------
// Precedence & associativity.
// --------------------------------------------------------------------------
#[test]
fn precedence() {
    check("1 + 2 * 3", "Add(Number(1), Mul(Number(2), Number(3)))");
    check("2^3^2", "Pow(Number(2), Pow(Number(3), Number(2)))");
    check("2*x^2", r#"Mul(Number(2), Pow(Symbol("x"), Number(2)))"#);
    check("1 - 2 - 3", "Sub(Sub(Number(1), Number(2)), Number(3))");
    check("-x^2", r#"Neg(Pow(Symbol("x"), Number(2)))"#);
    check("x**2", r#"Pow(Symbol("x"), Number(2))"#);
    check("2 ** 3 ** 2", "Pow(Number(2), Pow(Number(3), Number(2)))");
}

// --------------------------------------------------------------------------
// Implicit multiplication.
// --------------------------------------------------------------------------
#[test]
fn implicit_multiplication() {
    check("2x", r#"Mul(Number(2), Symbol("x"))"#);
    check("2 sin(x)", r#"Mul(Number(2), Call("sin", [Symbol("x")]))"#);
    check("3z", r#"Mul(Number(3), Symbol("z"))"#);
    check("2x^2", r#"Mul(Number(2), Pow(Symbol("x"), Number(2)))"#);
    check("x^2y", r#"Mul(Pow(Symbol("x"), Number(2)), Symbol("y"))"#);
}

// --------------------------------------------------------------------------
// Lists & tuples.
// --------------------------------------------------------------------------
#[test]
fn lists_tuples() {
    check("[x, y]", r#"List([Symbol("x"), Symbol("y")])"#);
    check("(x, y)", r#"Tuple([Symbol("x"), Symbol("y")])"#);
    check("(x)", r#"Group(Symbol("x"))"#);
    check("()", "Tuple([])");
    check("[]", "List([])");
    check("(x,)", r#"Tuple([Symbol("x")])"#);
}

// --------------------------------------------------------------------------
// Spans point at the right characters.
// --------------------------------------------------------------------------
#[test]
fn spans() {
    let src = "x + 2*y";
    let tree = parse(src).unwrap();
    // whole expression
    assert_eq!(tree.span().slice(src), "x + 2*y");
    // the right operand "2*y" and the literal 2
    if let Node::Add(_, right, _) = &tree {
        assert_eq!(right.span().slice(src), "2*y");
        if let Node::Mul(left, _, _) = right.as_ref() {
            assert_eq!(left.span().slice(src), "2");
        } else {
            panic!("expected Mul on the right");
        }
    } else {
        panic!("expected Add at the root");
    }
}

// --------------------------------------------------------------------------
// Error cases.
// --------------------------------------------------------------------------
#[test]
fn errors() {
    let cases = [
        ("(x + 1", "unmatched '('"),
        ("[x, y", "unmatched '['"),
        ("x + 1)", "expected end of input"),
        ("x @ y", "invalid token"),
        ("f(x,)", "missing argument after ','"),
        ("f(x y,)", "missing argument after ','"),
        ("x = = 0", "expected an expression"),
        ("= 0", "expected an expression"),
        ("x + ", "unexpected end of input"),
        ("x = y = 0", "chained '='"),
        ("(x]", "expected ',' or ')'"),
    ];
    for (src, fragment) in cases {
        match parse(src) {
            Ok(node) => panic!("expected error for {src:?}, got {node}"),
            Err(e) => assert!(
                e.message.contains(fragment),
                "input {src:?}: message {:?} does not contain {fragment:?}",
                e.message
            ),
        }
    }
}

#[test]
fn error_render_has_caret() {
    let e = parse("(x + 1").unwrap_err();
    let rendered = e.render();
    assert!(rendered.contains("ParseError"));
    assert!(rendered.contains('^'));
}

// --------------------------------------------------------------------------
// walk() yields the whole tree, pre-order.
// --------------------------------------------------------------------------
#[test]
fn walk_preorder() {
    let tree = parse("x + 2*y").unwrap();
    let nodes = walk(&tree);
    // Add, Symbol(x), Mul, Number(2), Symbol(y)  ->  5 nodes
    assert_eq!(nodes.len(), 5);
    assert!(matches!(nodes[0], Node::Add(..)));
    assert!(matches!(nodes[1], Node::Symbol(..)));
    assert!(matches!(nodes[2], Node::Mul(..)));
}
