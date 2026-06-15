//! # Scienceum parser (Rust)
//!
//! A lazy, span-aware parser for SymPy-flavored mathematical notation. It builds
//! a structural AST and performs *no* evaluation — ready to feed SymPy / SciPy /
//! NumPy backends in later stages.
//!
//! ```
//! use scienceum::parse;
//!
//! let tree = parse("x + 2*y").unwrap();
//! assert_eq!(tree.to_string(), "Add(Symbol(\"x\"), Mul(Number(2), Symbol(\"y\")))");
//! ```
//!
//! Two-stage pipeline: a hand-written [`lexer`] feeds a [`Pratt parser`](parser)
//! that produces an [`ast::Node`]. Every node and token carries a [`Span`], and
//! failures surface as a single [`ParseError`] with caret-annotated rendering.

pub mod ast;
pub mod error;
pub mod kernel;
pub mod lexer;
pub mod parser;
pub mod span;
pub mod token;
pub mod visualize;

pub use ast::{walk, Node, NumValue};
pub use error::ParseError;
pub use kernel::{evaluate, EqResult, EvalError, Kernel, Value};
pub use lexer::tokenize;
pub use parser::{parse, Parser};
pub use span::Span;
pub use token::{Token, TokenType};
pub use visualize::{to_dot, tree_string};
