# Scienceum parser (Rust)

A lazy, span-aware parser for SymPy-flavored mathematical notation — a Rust port
of the Python `scienceum` package. It builds a structural AST and does **no**
evaluation, ready to feed SymPy / SciPy / NumPy-style backends.

```rust
use scienceum::parse;

let tree = parse("x + 2*y").unwrap();
assert_eq!(
    tree.to_string(),
    r#"Add(Symbol("x"), Mul(Number(2), Symbol("y")))"#,
);
```

## Why Rust

* **Robustness** — the AST is a closed `enum`; the borrow checker and exhaustive
  `match`es make malformed states unrepresentable. A single `Result<Node,
  ParseError>` is the contract; nothing panics on bad input.
* **Speed** — a hand-written, allocation-free lexer (no regex dependency) feeds a
  Pratt parser. Tokens borrow `&str` slices from the source (zero-copy); only the
  surviving AST owns its strings. `release` builds use LTO + a single codegen
  unit.

## Beyond parsing: kernel + visualizer

This port also carries the two stages built on top of the parser (see the
top-level [`README`](../README.md) for the algorithms):

* **Kernel** (`kernel.rs`) — a tree-walking evaluator. A `match` over the `Node`
  enum (kept exhaustive by the compiler) reduces an AST to a `Value` (`Num`,
  `List`, `Tuple`, or `Eq`). A `Kernel` holds an environment seeded with `pi`,
  `e`, `tau`, `inf` and grown by assignments, so it works like a tiny REPL.

  ```rust
  use scienceum::{Kernel, Value};
  let mut k = Kernel::new();
  k.eval("a = 3").unwrap();
  assert_eq!(k.eval("a^2 + 1").unwrap(), Value::Num(10.0));
  ```

* **Visualizer** (`visualize.rs`) — `tree_string(&node)` for a Unicode tree and
  `to_dot(&node)` for Graphviz `DOT`, both dependency-free.

### What about plotting / CAS?

This port is deliberately **zero-dependency**: parser + a *numeric* kernel + a
visualizer, no SymPy/SciPy/Matplotlib. Symbolic algebra, calculus, equation
solving and **all plotting** (`plot` · `scatter` · `parametric` · `contour` ·
`plot3d`, accumulation, `separate`) live in the Python symbolic kernel —
[`../python`](../python) — because the same grammar parses those calls, only the
backend differs. See the [plot gallery](../../README.md#gallery) and the
[language reference](../../docs/LANGUAGE.md#plotting) for what that side renders.

## Layout

```
src/
  span.rs       Span (byte offsets, line/col, slicing)
  token.rs      TokenType, Token
  lexer.rs      tokenize(): hand-written scanner with spans
  error.rs      ParseError + caret rendering
  ast.rs        Node enum + Display (canonical repr) + walk()
  parser.rs     Pratt parser (the core) + parse()
  kernel.rs     tree-walking evaluator (Kernel, Value, EvalError)
  visualize.rs  Unicode tree + Graphviz DOT
  lib.rs        public API re-exports
tests/parser.rs      ported parser test suite
tests/kernel.rs      kernel + visualizer tests
examples/demo.rs     parser showcase
examples/kernel.rs   evaluation showcase
examples/visualize.rs  AST visualizer CLI
```

## Commands

```
cargo test                      # parser + kernel + visualizer + doctests
cargo run --example demo        # parser showcase + rendered errors
cargo run --example kernel      # evaluation showcase
cargo run --example visualize -- "x + 2*y"
cargo build --release           # optimized library
```

## What it supports

numbers (int / decimal / scientific) · symbols · `+ - * / ^` (and `**`) ·
parentheses · function calls · equations · assignments · lists `[ ]` · tuples
`( )` · implicit multiplication (`2x`, `(x+1)(x-1)`) · standard precedence &
associativity · a source span on every node.

See the top-level [`SPEC.md`](../SPEC.md) for the grammar, AST design, precedence
table, and error catalog — the Rust port matches it (including the rendered error
output) 1:1.

## Notes on the port

* AST node `to_string()` reproduces the same canonical notation as Python's
  `repr` (e.g. integral floats keep a trailing `.0`: `Number(2.0)`).
* Spans are UTF-8 **byte** offsets, which coincide with character offsets for the
  ASCII math notation this targets; span boundaries always land on `char`
  boundaries.
* Integer literals that overflow `i64` fall back to `f64` while preserving the
  original `raw` text on the node.
```
