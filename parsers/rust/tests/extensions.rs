//! Tests for the language extensions: function definitions (`:=`) and matrices.
//! Mirrors the Python `tests/test_extensions.py`.
//!
//! Run with:  cargo test

use scienceum::kernel::Value;
use scienceum::{evaluate, parse, Kernel};

// --------------------------------------------------------------------------
// Parser
// --------------------------------------------------------------------------
#[test]
fn funcdef_parses() {
    assert_eq!(
        parse("f(x) := x^2").unwrap().to_string(),
        r#"FunctionDef("f", [Symbol("x")], Pow(Symbol("x"), Number(2)))"#
    );
    assert_eq!(
        parse("g(x, y) := x*y").unwrap().to_string(),
        r#"FunctionDef("g", [Symbol("x"), Symbol("y")], Mul(Symbol("x"), Symbol("y")))"#
    );
}

#[test]
fn assignment_still_uses_eq() {
    assert_eq!(
        parse("a = x + 1").unwrap().to_string(),
        r#"Assignment(Symbol("a"), Add(Symbol("x"), Number(1)))"#
    );
}

#[test]
fn funcdef_rejects_non_signature() {
    assert!(parse("a := 5").unwrap_err().message.contains("function signature"));
    assert!(parse("f(2) := x").unwrap_err().message.contains("plain names"));
}

#[test]
fn matrix_parses() {
    assert_eq!(
        parse("[1, 2; 3, 4]").unwrap().to_string(),
        "Matrix([[Number(1), Number(2)], [Number(3), Number(4)]])"
    );
    // column vector
    assert_eq!(
        parse("[1; 2; 3]").unwrap().to_string(),
        "Matrix([[Number(1)], [Number(2)], [Number(3)]])"
    );
}

#[test]
fn list_without_semicolon_stays_list() {
    assert_eq!(
        parse("[1, 2, 3]").unwrap().to_string(),
        "List([Number(1), Number(2), Number(3)])"
    );
}

#[test]
fn matrix_errors() {
    assert!(parse("[1, 2; 3]").unwrap_err().message.contains("same length"));
    assert!(parse("[1, 2; ]").unwrap_err().message.contains("missing row"));
}

// --------------------------------------------------------------------------
// Kernel
// --------------------------------------------------------------------------
#[test]
fn user_function_eval() {
    let mut k = Kernel::new();
    assert!(matches!(k.eval("f(x) := x^2 + 1").unwrap(), Value::Func(_)));
    assert_eq!(k.eval("f(3)").unwrap(), Value::Num(10.0));
    assert_eq!(k.eval("f(0)").unwrap(), Value::Num(1.0));
}

#[test]
fn user_function_two_args() {
    let mut k = Kernel::new();
    k.eval("h(a, b) := sqrt(a^2 + b^2)").unwrap();
    assert_eq!(k.eval("h(3, 4)").unwrap(), Value::Num(5.0));
}

#[test]
fn user_function_arity_error() {
    let mut k = Kernel::new();
    k.eval("f(x) := x").unwrap();
    assert!(k.eval("f(1, 2)").unwrap_err().message.contains("takes 1 argument"));
}

#[test]
fn user_function_params_do_not_leak() {
    let mut k = Kernel::new();
    k.eval("f(x) := x^2").unwrap();
    k.eval("f(3)").unwrap();
    assert!(k.eval("x").unwrap_err().message.contains("undefined symbol"));
}

#[test]
fn matrix_value() {
    assert_eq!(
        evaluate("[1, 2; 3, 4]").unwrap(),
        Value::Matrix(vec![vec![1.0, 2.0], vec![3.0, 4.0]])
    );
}
