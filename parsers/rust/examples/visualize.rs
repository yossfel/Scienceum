//! Visualize the AST of an expression.
//!
//!     cargo run --example visualize -- "x + 2*y"
//!     cargo run --example visualize -- --dot "sin(x^2)"
//!
//! With `--dot` it prints Graphviz source; pipe it to `dot` to get an image:
//!
//!     cargo run --example visualize -- --dot "sin(x^2)" | dot -Tpng -o tree.png

use scienceum::{parse, to_dot, tree_string};

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();

    let as_dot = matches!(args.first().map(String::as_str), Some("--dot" | "-d"));
    if as_dot {
        args.remove(0);
    }

    if args.is_empty() {
        eprintln!("usage: cargo run --example visualize -- [--dot] \"<expression>\"");
        std::process::exit(2);
    }

    let source = args.join(" ");
    match parse(&source) {
        Ok(tree) => {
            if as_dot {
                println!("{}", to_dot(&tree));
            } else {
                println!("{}", tree_string(&tree));
            }
        }
        Err(e) => {
            eprintln!("{}", e.render());
            std::process::exit(1);
        }
    }
}
