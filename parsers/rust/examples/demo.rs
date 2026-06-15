//! Runnable showcase: prints the parse tree for a range of inputs, then a few
//! deliberately broken inputs with their rendered error locations.
//!
//!     cargo run --example demo

use scienceum::parse;

const GOOD: &[&str] = &[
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
];

const BAD: &[&str] = &["(x + 1", "x @ y", "f(x,)", "x = = 0", "[1, 2"];

fn main() {
    println!("{}", "=".repeat(60));
    println!("PARSED SUCCESSFULLY");
    println!("{}", "=".repeat(60));
    for src in GOOD {
        println!("\n  {src}");
        match parse(src) {
            Ok(node) => println!("    -> {node}"),
            Err(e) => println!("    !! {}", e.message),
        }
    }

    println!("\n{}", "=".repeat(60));
    println!("ERRORS");
    println!("{}", "=".repeat(60));
    for src in BAD {
        println!("\n  {src}");
        if let Err(e) = parse(src) {
            for line in e.render().lines() {
                println!("    {line}");
            }
        }
    }
}
