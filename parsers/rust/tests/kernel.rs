//! Tests for the evaluation kernel and the AST visualizer.
//! The companion of the Python `tests/test_kernel.py`.
//!
//! Run with:  cargo test

use scienceum::{evaluate, parse, to_dot, tree_string, Kernel, Value};

/// Evaluate `src` in a kernel pre-seeded with `x = 2`, expecting a scalar.
fn eval_with_x(src: &str) -> f64 {
    let mut k = Kernel::new();
    k.eval("x = 2").unwrap();
    match k.eval(src).unwrap() {
        Value::Num(n) => n,
        other => panic!("expected a number from {src:?}, got {other}"),
    }
}

// --------------------------------------------------------------------------
// Arithmetic, precedence and associativity.
// --------------------------------------------------------------------------
#[test]
fn arithmetic() {
    assert_eq!(eval_with_x("1 + 2 * 3"), 7.0);
    assert_eq!(eval_with_x("(1 + 2) * 3"), 9.0);
    assert_eq!(eval_with_x("2^3^2"), 512.0); // right-assoc: 2^(3^2)
    assert_eq!(eval_with_x("1 - 2 - 3"), -4.0); // left-assoc
    assert_eq!(eval_with_x("-x^2"), -4.0); // -(2^2)
    assert_eq!(eval_with_x("2x + 1"), 5.0); // implicit multiplication
    assert_eq!(eval_with_x("10 / 4"), 2.5);
    assert_eq!(eval_with_x("2 * -3"), -6.0);
}

// --------------------------------------------------------------------------
// Built-in functions and constants.
// --------------------------------------------------------------------------
#[test]
fn functions_and_constants() {
    assert_eq!(evaluate("sin(0)").unwrap(), Value::Num(0.0));
    assert_eq!(evaluate("cos(0)").unwrap(), Value::Num(1.0));
    assert_eq!(evaluate("sqrt(16)").unwrap(), Value::Num(4.0));
    assert_eq!(evaluate("log(e)").unwrap(), Value::Num(1.0));
    assert_eq!(evaluate("log(8, 2)").unwrap(), Value::Num(3.0));
    assert_eq!(evaluate("max(1, 5, 3)").unwrap(), Value::Num(5.0));
    assert_eq!(evaluate("abs(-7)").unwrap(), Value::Num(7.0));

    if let Value::Num(v) = evaluate("sin(pi/2)").unwrap() {
        assert!((v - 1.0).abs() < 1e-12);
    } else {
        panic!("expected a number");
    }
}

// --------------------------------------------------------------------------
// Sequences.
// --------------------------------------------------------------------------
#[test]
fn sequences() {
    assert_eq!(
        evaluate("[1, 2, 3]").unwrap(),
        Value::List(vec![Value::Num(1.0), Value::Num(2.0), Value::Num(3.0)])
    );
    assert_eq!(
        evaluate("(1, 2)").unwrap(),
        Value::Tuple(vec![Value::Num(1.0), Value::Num(2.0)])
    );
}

// --------------------------------------------------------------------------
// A kernel keeps state: assignments persist across eval() calls.
// --------------------------------------------------------------------------
#[test]
fn assignment_persists() {
    let mut k = Kernel::new();
    assert_eq!(k.eval("a = 3").unwrap(), Value::Num(3.0));
    assert_eq!(k.eval("b = a^2 + 1").unwrap(), Value::Num(10.0));
    assert_eq!(k.env()["a"], 3.0);
    assert_eq!(k.env()["b"], 10.0);
}

// --------------------------------------------------------------------------
// Equations are *checked*, not solved.
// --------------------------------------------------------------------------
#[test]
fn equation_checking() {
    let mut k = Kernel::new();
    k.eval("x = 3").unwrap();
    match k.eval("x^2 + 1 = 10").unwrap() {
        Value::Eq(r) => {
            assert!(r.satisfied);
            assert_eq!(r.residual, 0.0);
        }
        other => panic!("expected an equation result, got {other}"),
    }
    match k.eval("x^2 = 10").unwrap() {
        Value::Eq(r) => assert!(!r.satisfied),
        other => panic!("expected an equation result, got {other}"),
    }
}

// --------------------------------------------------------------------------
// Errors are located (carry a span) and render with a caret.
// --------------------------------------------------------------------------
#[test]
fn errors() {
    let cases = [
        ("x + 1", "undefined symbol 'x'"),
        ("1 / 0", "division by zero"),
        ("sqrt(-1)", "domain"),
        ("foo(1)", "unknown function 'foo'"),
        ("sin(1, 2)", "takes 1 argument"),
        ("[1,2] + 1", "expected a number"),
    ];
    for (src, fragment) in cases {
        match evaluate(src) {
            Ok(v) => panic!("expected error for {src:?}, got {v}"),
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
    let e = evaluate("1 / 0").unwrap_err();
    let rendered = e.render();
    assert!(rendered.contains("EvalError"));
    assert!(rendered.contains('^'));
}

#[test]
fn error_span_points_at_subexpression() {
    let e = evaluate("2 + 1 / 0").unwrap_err();
    assert_eq!(e.span.slice("2 + 1 / 0"), "1 / 0");
}

// --------------------------------------------------------------------------
// Visualizer: Unicode tree.
// --------------------------------------------------------------------------
#[test]
fn tree_rendering() {
    let tree = parse("x + 2*y").unwrap();
    let expected = "Add\n├─ Symbol \"x\"\n└─ Mul\n   ├─ Number 2\n   └─ Symbol \"y\"";
    assert_eq!(tree_string(&tree), expected);
}

#[test]
fn tree_rendering_nested() {
    let tree = parse("sin(x^2)").unwrap();
    let expected = "Call \"sin\"\n└─ Pow\n   ├─ Symbol \"x\"\n   └─ Number 2";
    assert_eq!(tree_string(&tree), expected);
}

// --------------------------------------------------------------------------
// Visualizer: Graphviz DOT.
// --------------------------------------------------------------------------
#[test]
fn dot_is_wellformed() {
    let dot = to_dot(&parse("x + 2*y").unwrap());
    assert!(dot.starts_with("digraph AST {"));
    assert!(dot.trim_end().ends_with('}'));
    assert_eq!(dot.matches("[label=").count(), 5); // 5 nodes
    assert_eq!(dot.matches("->").count(), 4); // 4 edges
}
