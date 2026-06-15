//! Runnable kernel demo: evaluate a sequence of inputs in one stateful kernel
//! (so assignments persist), then show a few located evaluation errors.
//!
//!     cargo run --example kernel

use scienceum::{Kernel, Value};

fn main() {
    let mut k = Kernel::new();

    println!("{}", "=".repeat(60));
    println!("EVALUATED (shared environment, assignments persist)");
    println!("{}", "=".repeat(60));
    for src in [
        "a = 3",
        "b = a^2 + 1",
        "sqrt(b) + a",
        "1 + 2 * 3",
        "2^3^2",
        "sin(pi / 2)",
        "log(8, 2)",
        "[a, b, a + b]",
        "a^2 + 1 = 10",
    ] {
        match k.eval(src) {
            Ok(Value::Eq(r)) => println!("  {src:<16} -> {r}"),
            Ok(v) => println!("  {src:<16} -> {v}"),
            Err(e) => println!("  {src:<16} !! {}", e.message),
        }
    }

    println!("\n{}", "=".repeat(60));
    println!("ERRORS (located, with caret)");
    println!("{}", "=".repeat(60));
    for src in ["x + 1", "1 / 0", "sqrt(-1)", "foo(1)", "[1, 2] + 1"] {
        println!("\n  {src}");
        if let Err(e) = k.eval(src) {
            for line in e.render().lines() {
                println!("    {line}");
            }
        }
    }
}
