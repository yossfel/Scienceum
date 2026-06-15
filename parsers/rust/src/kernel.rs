//! The evaluation **kernel** (Rust port).
//!
//! The parser (see [`crate::parser`]) is deliberately *lazy*: it commits to
//! syntax only and produces a structural AST without computing anything. The
//! kernel is the stage that gives that AST *meaning* — it walks the tree and
//! turns it into a concrete [`Value`].
//!
//! # Design in one sentence
//! The kernel is a **tree-walking evaluator**: one recursive method,
//! [`Kernel::eval_node`], matches on the *variant* of each AST node and combines
//! the values of its children. There is no bytecode and no separate compile pass
//! — the AST *is* the program. The `match` mirrors the [`Node`] enum one-to-one,
//! which keeps parser and kernel in lockstep (and the compiler enforces that we
//! handle every variant).
//!
//! # What the kernel computes
//! * `Number`                  → the floating-point value.
//! * `Symbol`                  → looked up in the *environment* (variables +
//!                               constants); an unknown name is an error.
//! * `Add/Sub/Mul/Div/Pow/Neg` → the obvious floating-point arithmetic.
//! * `Call`                    → a built-in function applied to its arguments.
//! * `Group`                   → the value of the inner expression.
//! * `Tuple` / `List`          → a sequence of element values.
//! * `Assignment`              → evaluates the RHS, *binds* it to the target name,
//!                               and returns it (so `a = 3` makes `a` usable
//!                               later).
//! * `Equation`                → an [`EqResult`]: the kernel *checks* equations,
//!                               it does not *solve* them.
//!
//! # The environment
//! A [`Kernel`] owns a mutable `env` map seeded with constants (`pi`, `e`, `tau`,
//! `inf`) and grown by assignments, so it behaves like a tiny REPL session that
//! remembers state between [`Kernel::eval`] calls.

use std::collections::HashMap;
use std::fmt;

use crate::ast::Node;
use crate::error::ParseError;
use crate::parser::parse;
use crate::span::Span;

// ==========================================================================
// Values
// ==========================================================================

/// The result of evaluating an AST: a scalar, a sequence, or an equation check.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    /// A scalar. The kernel evaluates in floating point throughout.
    Num(f64),
    /// A bracketed sequence `[ ... ]`.
    List(Vec<Value>),
    /// A parenthesized sequence `( ... )`.
    Tuple(Vec<Value>),
    /// A dense numeric matrix from a `[a, b; c, d]` literal (row-major).
    Matrix(Vec<Vec<f64>>),
    /// A user function defined with `:=`; carries its display signature.
    Func(String),
    /// The outcome of checking `lhs = rhs`.
    Eq(EqResult),
}

impl Value {
    /// Borrow the scalar inside, or `None` if this value is not a number.
    fn as_num(&self) -> Option<f64> {
        match self {
            Value::Num(x) => Some(*x),
            _ => None,
        }
    }

    /// A short type name, used in "expected a number, got …" messages.
    fn kind(&self) -> &'static str {
        match self {
            Value::Num(_) => "number",
            Value::List(_) => "list",
            Value::Tuple(_) => "tuple",
            Value::Matrix(_) => "matrix",
            Value::Func(_) => "function",
            Value::Eq(_) => "equation",
        }
    }
}

fn join(items: &[Value]) -> String {
    items
        .iter()
        .map(|v| v.to_string())
        .collect::<Vec<_>>()
        .join(", ")
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            // `{}` on f64 prints integral values without a trailing `.0`
            // (e.g. `7`), which reads naturally for arithmetic results.
            Value::Num(x) => write!(f, "{x}"),
            Value::List(a) => write!(f, "[{}]", join(a)),
            Value::Tuple(a) => write!(f, "({})", join(a)),
            Value::Matrix(rows) => {
                let body = rows
                    .iter()
                    .map(|r| {
                        r.iter()
                            .map(|x| x.to_string())
                            .collect::<Vec<_>>()
                            .join(", ")
                    })
                    .collect::<Vec<_>>()
                    .join("; ");
                write!(f, "[{body}]")
            }
            Value::Func(sig) => write!(f, "<function {sig}>"),
            Value::Eq(r) => write!(f, "{r}"),
        }
    }
}

/// The outcome of evaluating `lhs = rhs`.
///
/// The kernel does not *solve* equations (that needs a symbolic backend); it
/// only *checks* the one it was handed by substituting the current environment
/// into both sides and comparing the resulting numbers.
#[derive(Clone, Debug)]
pub struct EqResult {
    pub lhs: f64,
    pub rhs: f64,
    /// `lhs - rhs`; zero when the equation holds exactly.
    pub residual: f64,
    /// Whether the two sides are equal within a small tolerance.
    pub satisfied: bool,
}

impl EqResult {
    fn new(lhs: f64, rhs: f64) -> Self {
        let residual = lhs - rhs;
        // Tolerant comparison, mirroring Python's math.isclose, to absorb the
        // rounding error inherent in floating-point arithmetic.
        let satisfied = (lhs - rhs).abs() <= 1e-9 * lhs.abs().max(rhs.abs()).max(1e-12);
        EqResult {
            lhs,
            rhs,
            residual,
            satisfied,
        }
    }
}

// Equality ignores the derived `residual`/`satisfied` (they are functions of the
// sides) so two EqResults compare equal iff their sides do.
impl PartialEq for EqResult {
    fn eq(&self, other: &Self) -> bool {
        self.lhs == other.lhs && self.rhs == other.rhs
    }
}

impl fmt::Display for EqResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let verdict = if self.satisfied {
            "satisfied"
        } else {
            "not satisfied"
        };
        write!(
            f,
            "EqResult({} == {}: {}, residual={})",
            self.lhs, self.rhs, verdict, self.residual
        )
    }
}

// ==========================================================================
// Errors
// ==========================================================================

/// Raised when an otherwise well-formed AST cannot be evaluated.
///
/// Mirrors [`ParseError`]: it remembers the [`Span`] of the sub-expression that
/// went wrong plus (optionally) the source text, so [`EvalError::render`] can
/// show the user precisely where the problem is.
#[derive(Clone, Debug)]
pub struct EvalError {
    pub message: String,
    pub span: Span,
    pub source: Option<String>,
}

impl EvalError {
    fn new(message: impl Into<String>, span: Span) -> Self {
        EvalError {
            message: message.into(),
            span,
            source: None,
        }
    }

    /// A caret-annotated view of the failing location (same shape as the
    /// parser's error rendering, so the two are visually consistent).
    pub fn render(&self) -> String {
        let Some(source) = self.source.as_deref() else {
            return format!("EvalError: {}", self.message);
        };
        let (line, col) = self.span.line_col(source);
        let collected: Vec<&str> = source.lines().collect();
        let lines = if collected.is_empty() {
            vec![""]
        } else {
            collected
        };
        let text = lines[(line - 1).min(lines.len() - 1)];

        let width = (self.span.end - self.span.start).max(1);
        let mut caret = " ".repeat(col - 1);
        caret.push('^');
        caret.push_str(&"~".repeat(width - 1));

        let gutter = format!("{line} | ");
        let pad = format!("{}| ", " ".repeat(gutter.len() - 2));
        format!(
            "EvalError: {}\n  at line {}, column {}\n{}{}\n{}{}",
            self.message, line, col, gutter, text, pad, caret
        )
    }
}

impl fmt::Display for EvalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.source.is_some() {
            f.write_str(&self.render())
        } else {
            f.write_str(&self.message)
        }
    }
}

impl std::error::Error for EvalError {}

// A parse failure during `Kernel::eval` is surfaced as an EvalError carrying the
// original parser message and span, so callers handle a single error type.
impl From<ParseError> for EvalError {
    fn from(e: ParseError) -> Self {
        EvalError {
            message: e.message,
            span: e.span,
            source: e.source,
        }
    }
}

// ==========================================================================
// Built-in functions
// ==========================================================================

/// Apply the built-in named `name` to already-evaluated `args`.
///
/// Arity is checked here so the error names the function (`sin() takes 1
/// argument`) instead of producing a confusing result deep inside `f64` maths.
/// Domain errors (`sqrt(-1)`, `log(0)`) are detected by checking for a NaN /
/// infinite result and reported against `span`.
fn call_builtin(name: &str, args: &[f64], span: Span) -> Result<f64, EvalError> {
    // Helper: require exactly `n` arguments.
    let arity = |n: usize| -> Result<(), EvalError> {
        if args.len() == n {
            Ok(())
        } else {
            let plural = if n == 1 { "argument" } else { "arguments" };
            Err(EvalError::new(
                format!("{name}() takes {n} {plural}, got {}", args.len()),
                span,
            ))
        }
    };
    // Helper: require at least `n` arguments (for variadic min/max/hypot).
    let at_least = |n: usize| -> Result<(), EvalError> {
        if args.len() >= n {
            Ok(())
        } else {
            Err(EvalError::new(
                format!("{name}() takes at least {n} arguments, got {}", args.len()),
                span,
            ))
        }
    };

    let value = match name {
        // trigonometry
        "sin" => arity(1).map(|_| args[0].sin())?,
        "cos" => arity(1).map(|_| args[0].cos())?,
        "tan" => arity(1).map(|_| args[0].tan())?,
        "asin" => arity(1).map(|_| args[0].asin())?,
        "acos" => arity(1).map(|_| args[0].acos())?,
        "atan" => arity(1).map(|_| args[0].atan())?,
        "atan2" => arity(2).map(|_| args[0].atan2(args[1]))?,
        // hyperbolic
        "sinh" => arity(1).map(|_| args[0].sinh())?,
        "cosh" => arity(1).map(|_| args[0].cosh())?,
        "tanh" => arity(1).map(|_| args[0].tanh())?,
        // exponential / logarithmic
        "exp" => arity(1).map(|_| args[0].exp())?,
        "ln" => arity(1).map(|_| args[0].ln())?,
        "log2" => arity(1).map(|_| args[0].log2())?,
        "log10" => arity(1).map(|_| args[0].log10())?,
        // log(x) is natural; log(x, b) is base-b. (Matches the Python kernel.)
        "log" => match args.len() {
            1 => args[0].ln(),
            2 => args[0].log(args[1]),
            n => {
                return Err(EvalError::new(
                    format!("log() takes 1 or 2 arguments, got {n}"),
                    span,
                ))
            }
        },
        "sqrt" => arity(1).map(|_| args[0].sqrt())?,
        "cbrt" => arity(1).map(|_| args[0].cbrt())?,
        // rounding / sign / misc
        "abs" => arity(1).map(|_| args[0].abs())?,
        "sign" => arity(1).map(|_| {
            if args[0] == 0.0 {
                0.0
            } else {
                args[0].signum()
            }
        })?,
        "floor" => arity(1).map(|_| args[0].floor())?,
        "ceil" => arity(1).map(|_| args[0].ceil())?,
        "round" => arity(1).map(|_| args[0].round())?,
        "pow" => arity(2).map(|_| args[0].powf(args[1]))?,
        "hypot" => arity(2).map(|_| args[0].hypot(args[1]))?,
        "degrees" => arity(1).map(|_| args[0].to_degrees())?,
        "radians" => arity(1).map(|_| args[0].to_radians())?,
        "min" => at_least(1).map(|_| args.iter().copied().fold(f64::INFINITY, f64::min))?,
        "max" => at_least(1).map(|_| args.iter().copied().fold(f64::NEG_INFINITY, f64::max))?,
        _ => return Err(EvalError::new(format!("unknown function '{name}'"), span)),
    };

    // A NaN out of a non-NaN input means we left the function's domain
    // (e.g. sqrt(-1), log(0) -> -inf, asin(2)). Report it where it happened.
    if value.is_nan() && !args.iter().any(|a| a.is_nan()) {
        return Err(EvalError::new(
            format!("{name}(): argument outside the function's domain"),
            span,
        ));
    }
    Ok(value)
}

// ==========================================================================
// The kernel
// ==========================================================================

/// A stateful evaluator over Scienceum ASTs.
///
/// The instance holds an environment that persists across [`eval`](Self::eval)
/// calls, so assignments made in one call are visible in the next.
pub struct Kernel {
    env: HashMap<String, f64>,
    /// User functions defined with `:=` (name -> (parameter names, body AST)).
    /// Kept apart from `env` so a value binding never collides with a callable.
    funcs: HashMap<String, (Vec<String>, Node)>,
}

impl Default for Kernel {
    fn default() -> Self {
        Self::new()
    }
}

impl Kernel {
    /// A fresh kernel whose environment holds the mathematical constants.
    pub fn new() -> Self {
        let mut env = HashMap::new();
        env.insert("pi".to_string(), std::f64::consts::PI);
        env.insert("e".to_string(), std::f64::consts::E);
        env.insert("tau".to_string(), std::f64::consts::TAU);
        env.insert("inf".to_string(), f64::INFINITY);
        Kernel {
            env,
            funcs: HashMap::new(),
        }
    }

    /// Read-only view of the current bindings (constants + assignments).
    pub fn env(&self) -> &HashMap<String, f64> {
        &self.env
    }

    /// Parse and evaluate `src`. A parse failure is surfaced as an [`EvalError`]
    /// (via `From<ParseError>`) so callers handle one error type.
    pub fn eval(&mut self, src: &str) -> Result<Value, EvalError> {
        let node = parse(src)?;
        self.eval_node(&node).map_err(|mut e| {
            // Attach the source text so the error renders with a caret.
            if e.source.is_none() {
                e.source = Some(src.to_string());
            }
            e
        })
    }

    /// The dispatcher: one `match` arm per node variant.
    pub fn eval_node(&mut self, node: &Node) -> Result<Value, EvalError> {
        use Node::*;
        match node {
            // --- leaves ---------------------------------------------------
            Number(v, _, _) => Ok(Value::Num(v.as_f64())),
            Symbol(name, span) => self
                .env
                .get(name)
                .copied()
                .map(Value::Num)
                .ok_or_else(|| EvalError::new(format!("undefined symbol '{name}'"), *span)),

            // --- binary arithmetic ---------------------------------------
            // Operands are evaluated first (and required to be scalars), then
            // combined; the one possible runtime fault (division by zero) is
            // pinned to this node's span.
            Add(l, r, _) => Ok(Value::Num(self.num(l)? + self.num(r)?)),
            Sub(l, r, _) => Ok(Value::Num(self.num(l)? - self.num(r)?)),
            Mul(l, r, _) => Ok(Value::Num(self.num(l)? * self.num(r)?)),
            Div(l, r, span) => {
                let denom = self.num(r)?;
                if denom == 0.0 {
                    return Err(EvalError::new("division by zero", *span));
                }
                Ok(Value::Num(self.num(l)? / denom))
            }
            Pow(l, r, span) => {
                let (base, exp) = (self.num(l)?, self.num(r)?);
                let result = base.powf(exp);
                // A fractional power of a negative base is complex; powf yields
                // NaN there. The kernel is real-valued, so reject it (located).
                if result.is_nan() && !base.is_nan() && !exp.is_nan() {
                    return Err(EvalError::new(
                        "power produced a complex result (negative base, fractional exponent)",
                        *span,
                    ));
                }
                Ok(Value::Num(result))
            }
            Neg(o, _) => Ok(Value::Num(-self.num(o)?)),

            // --- grouping & sequences ------------------------------------
            Group(e, _) => self.eval_node(e), // parentheses are value-transparent
            Tuple(items, _) => Ok(Value::Tuple(self.eval_each(items)?)),
            List(items, _) => Ok(Value::List(self.eval_each(items)?)),
            Matrix(rows, _) => {
                let mut out = Vec::with_capacity(rows.len());
                for row in rows {
                    let mut r = Vec::with_capacity(row.len());
                    for e in row {
                        r.push(self.num(e)?);
                    }
                    out.push(r);
                }
                Ok(Value::Matrix(out))
            }

            // --- function application ------------------------------------
            Call(name, args, span) => {
                // A user function defined with `:=` takes precedence over the
                // built-ins, so `f(x) := ...` then `f(3)` calls the definition.
                if self.funcs.contains_key(name) {
                    return self.call_user(name, args, *span);
                }
                let mut values = Vec::with_capacity(args.len());
                for arg in args {
                    values.push(self.num(arg)?);
                }
                Ok(Value::Num(call_builtin(name, &values, *span)?))
            }

            // --- statements ----------------------------------------------
            Assignment(target, value, _) => {
                let v = self.num(value)?;
                if let Symbol(name, _) = target.as_ref() {
                    self.env.insert(name.clone(), v); // the binding side effect
                }
                Ok(Value::Num(v))
            }
            FunctionDef(name, params, body, _) => {
                let param_names: Vec<String> = params
                    .iter()
                    .map(|p| match p {
                        Symbol(n, _) => n.clone(),
                        _ => unreachable!("parser guarantees parameters are symbols"),
                    })
                    .collect();
                let sig = format!("{name}({})", param_names.join(", "));
                self.funcs
                    .insert(name.clone(), (param_names, (**body).clone()));
                Ok(Value::Func(sig))
            }
            Equation(lhs, rhs, _) => {
                let (l, r) = (self.num(lhs)?, self.num(rhs)?);
                Ok(Value::Eq(EqResult::new(l, r)))
            }
        }
    }

    /// Call a `:=`-defined function: bind args to params, evaluate the body.
    fn call_user(&mut self, name: &str, args: &[Node], span: Span) -> Result<Value, EvalError> {
        // Clone the definition out so we don't hold a borrow on `self.funcs`
        // while evaluating (the body may itself reference other functions).
        let (params, body) = self.funcs.get(name).cloned().unwrap();
        if args.len() != params.len() {
            let plural = if params.len() == 1 { "argument" } else { "arguments" };
            return Err(EvalError::new(
                format!("{name}() takes {} {plural}, got {}", params.len(), args.len()),
                span,
            ));
        }
        // Evaluate arguments in the caller's scope first.
        let mut values = Vec::with_capacity(args.len());
        for arg in args {
            values.push(self.num(arg)?);
        }
        // Bind parameters in a temporary scope, then restore shadowed names.
        let saved: Vec<(String, Option<f64>)> = params
            .iter()
            .zip(&values)
            .map(|(p, &v)| {
                let old = self.env.insert(p.clone(), v);
                (p.clone(), old)
            })
            .collect();
        let result = self.eval_node(&body);
        for (p, old) in saved {
            match old {
                Some(v) => {
                    self.env.insert(p, v);
                }
                None => {
                    self.env.remove(&p);
                }
            }
        }
        result
    }

    /// Evaluate `node` and insist the result is a scalar.
    ///
    /// Arithmetic and functions only make sense on numbers, so this turns
    /// "tried to add a list" into a clear, located error.
    fn num(&mut self, node: &Node) -> Result<f64, EvalError> {
        let value = self.eval_node(node)?;
        value
            .as_num()
            .ok_or_else(|| EvalError::new(format!("expected a number here, got {}", value.kind()), node.span()))
    }

    /// Evaluate every element of a sequence.
    fn eval_each(&mut self, items: &[Node]) -> Result<Vec<Value>, EvalError> {
        items.iter().map(|n| self.eval_node(n)).collect()
    }
}

/// Parse and evaluate `src` in a throwaway kernel.
///
/// ```
/// use scienceum::kernel::{evaluate, Value};
/// assert_eq!(evaluate("2^10").unwrap(), Value::Num(1024.0));
/// ```
pub fn evaluate(src: &str) -> Result<Value, EvalError> {
    Kernel::new().eval(src)
}
