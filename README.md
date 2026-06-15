# Scienceum

A small toolkit for **SymPy-flavored mathematical notation**, implemented twice —
once in **Python** (`scienceum/`) and once as a **Rust** port (`scienceum-rs/`),
with the two kept in lockstep (same grammar, same AST, same error rendering).

It has these layers:

```
 source text ─► PARSER ─►  AST  ─►  KERNEL  ─► value
               (syntax) (structure) (meaning)
                            │
                            ├─► NUMERIC kernel    ─► float            (stdlib only)
                            ├─► SYMBOLIC kernel   ─► SymPy / SciPy / plot
                            └─► VISUALIZER        ─► tree / Graphviz
```

1. **Parser** — turns text into a structural AST. It commits to *syntax only* and
   does **no** evaluation. (Full grammar, precedence and error catalog in
   [`SPEC.md`](SPEC.md).)
2. **Numeric kernel** — a tree-walking evaluator that reduces the AST to a number:
   built-in functions, variable bindings, equation checks. Pure standard library;
   mirrored in Rust.
3. **Symbolic kernel** *(Python, optional)* — a CAS backend that reduces the AST
   to a **SymPy** expression and can do calculus, solve equations / ODEs / PDEs
   symbolically, fall back to **SciPy** numerically, and **plot** with matplotlib.
4. **Visualizer** — renders any AST as a Unicode tree or as Graphviz `DOT`.

```python
from scienceum import parse, evaluate, Kernel, tree_string

parse("x + 2*y")            # Add(Symbol("x"), Mul(Number(2), Symbol("y")))
evaluate("2^10")            # 1024

k = Kernel()
k.eval("a = 3")             # 3      (binds a)
k.eval("a^2 + sqrt(16)")    # 13

print(tree_string(parse("sin(x^2)")))
# Call "sin"
# └─ Pow
#    ├─ Symbol "x"
#    └─ Number 2
```

```python
from scienceum import SymbolicKernel       # needs: pip install -r requirements-symbolic.txt

k = SymbolicKernel()
k.eval("diff(sin(x^2), x)")                 # 2*x*cos(x**2)
k.eval("integrate(exp(-x^2), (x, -oo, oo))")# sqrt(pi)
k.eval("solve(x^2 - 1, x)")                 # [-1, 1]            (symbolic)
k.eval("solve(cos(x) - x, x)")              # [0.739085...]      (SciPy fallback)
k.eval("dsolve(diff(y(x), x) - y(x), y(x))")# Eq(y(x), C1*exp(x)) (ODE)
k.eval("plot(sin(x), cos(x), (x, -pi, pi))")# 'scienceum_plot.png'
```

---

## The parser algorithm

A two-stage pipeline: **lexer → Pratt parser**.

### 1. Lexer (`source → tokens`)

A linear scan splits the source into tokens (`NUMBER`, `IDENT`, `+ - * / ^`,
`( ) [ ] ,`, `=`), each tagged with a **span** (its character offsets in the
source). Whitespace is skipped; any unrecognized character is an immediate
*invalid token* error. Both `^` and `*`* lex to the same `POW` token, so the
conventional and the SymPy power spellings are accepted.

- Python (`lexer.py`) drives it with one master regex.
- Rust (`lexer.rs`) is a hand-written, allocation-free scanner whose tokens
borrow `&str` slices from the source (zero-copy).

### 2. Pratt parser (`tokens → AST`)

The core is a **Pratt parser** (top-down operator-precedence). It was chosen over
a hand-written recursive-descent grammar because precedence, associativity,
prefix operators **and implicit multiplication** all fall out of one small uniform
loop driven by *binding-power* tables — adding an operator is one table entry.

Each operator has a `(left_bp, right_bp)` binding-power pair (higher = binds
tighter):

- **left-associative** ops (`+ - * /`) use `right_bp = left_bp + 1`, so an
equal-precedence operator to the right *stops* the loop and the tree leans left
(`1 - 2 - 3` → `Sub(Sub(1, 2), 3)`);
- **right-associative** `^` uses `right_bp = left_bp - 1`, so it nests rightward
(`2^3^2` → `Pow(2, Pow(3, 2))`).

The loop:

```
parse_expr(min_bp):
    left = parse_atom_or_prefix()          # "nud": number, symbol, (...), -x, ...
    loop:
        op = peek()
        if op is an infix operator and op.left_bp >= min_bp:
            advance()
            right = parse_expr(op.right_bp) # recurse with the operator's right bp
            left  = BinOp(op, left, right)
        elif op starts a new operand:       # number / ident / ( / [
            # IMPLICIT MULTIPLICATION: insert an invisible '*'
            right = parse_expr(mul_right_bp)
            left  = Mul(left, right)
        else:
            break
    return left
```

That single "starts a new operand → insert `*`" rule is what makes `2x`,
`2 sin(x)` and `(x+1)(x-1)` parse as products. An identifier immediately followed
by `(` is parsed as a `Call` instead; the parser keeps that structure rather than
guessing whether the name is a function (the deferred semantic pass decides).

Every node carries the **span** covering it, and every failure is a single
`ParseError` that renders a caret pointing at the exact offending characters.

---

## The kernel algorithm

This is the **numeric kernel** (`Kernel` in `kernel.py`, ported 1:1 to
`kernel.rs`) — the zero-dependency default that `import scienceum` gives you.
It reduces an AST straight to a Python `float` (or `Matrix`/`Tuple`/`EqResult`)
using only the standard library.

It is a **tree-walking evaluator** (a "definitional interpreter"): one
recursive function dispatches on the *type* of each AST node and combines the
values of its children. There is no bytecode and no separate compile pass — the
AST *is* the program, so the evaluator's shape mirrors the node definitions
one-to-one.

```
eval(node):
    match node:
        Number(v)            -> v
        Symbol(name)         -> env[name]            # error if unbound
        Add(l, r)            -> eval(l) + eval(r)
        Sub / Mul / Div / Pow / Neg  -> the obvious arithmetic
        Group(e)             -> eval(e)              # parentheses are transparent
        Tuple/List(items)    -> [eval(i) for i in items]
        Call(name, args)     -> builtin[name](eval(a) for a in args)
        Assignment(t, v)     -> env[t] = eval(v); return it     # side effect
        Equation(l, r)       -> EqResult(eval(l), eval(r))      # check, don't solve
```

Key design points:

- **The environment.** A `Kernel` owns a mutable map of name → value, seeded with
constants (`pi`, `e`, `tau`, `inf`) and grown by assignments. Because it
persists between `eval` calls, a kernel behaves like a tiny REPL session:
`a = 3` then `a^2 + 1` → `10`.
- **Built-in functions.** `sin cos tan asin acos atan atan2 sinh cosh tanh exp log ln log2 log10 sqrt cbrt abs sign floor ceil round min max hypot pow degrees radians factorial`. Each call is **arity-checked** up front so the
error names the function, and domain faults (`sqrt(-1)`, `log(0)`) are reported
against the call's span.
- **Equations are checked, not solved.** `Equation` substitutes the current
environment into both sides and returns an `EqResult` with the residual
`lhs - rhs` and a tolerant `satisfied` flag. Solving needs a symbolic backend
and is intentionally out of scope.
- **No automatic fallback to the symbolic kernel.** The numeric kernel and the
symbolic kernel are independent — the numeric kernel never reaches for SymPy.
If a node can't be reduced to a number (an unbound symbol, `solve(...)`,
`diff(...)`, a plot command, …), it raises an `EvalError` rather than silently
switching backends. Callers who need symbolic/CAS features must explicitly use
`SymbolicKernel` instead.
- **Located errors.** Every failure is an `EvalError` carrying the offending
node's span; `.render()` prints the same caret-annotated view as the parser, so
`1 / 0` points right at the division.

The Rust kernel (`kernel.rs`) is a 1:1 port: a `match` over the `Node` enum that
the compiler forces to stay exhaustive, returning a `Value` (`Num`, `List`,
`Tuple`, or `Eq`).

---

## The symbolic kernel (CAS backend)

`scienceum/symbolic.py` is a second, **optional**, fully independent kernel —
not a fallback or extension of the numeric one — that walks the *same* AST but
reduces it to a **SymPy** object instead of a float, turning Scienceum into a
small computer-algebra front end. This is the kernel the desktop app
(`app/`) uses exclusively, via `app/kernel_server.py`. Install the extras
first:

```bash
pip install -r requirements-symbolic.txt   # sympy + scipy + numpy + matplotlib
```

```python
from scienceum import SymbolicKernel
k = SymbolicKernel()
```

It is a separate kernel (not a replacement) on purpose: the numeric kernel and
the Rust port stay zero-dependency, and `import scienceum` never requires SymPy
(the symbolic names are imported lazily).

### Algorithm

The core is the same tree-walk, but the translation target is SymPy. The
recursive `_convert(node)` mirrors the node types, and **function-style nodes are
dispatched in three tiers**:

1. **Commands** — `solve nsolve dsolve pdsolve diff integrate limit series
   simplify expand factor together apart cancel trigsimp subs N/evalf plot
   scatter parametric contour plot3d separate`.
   These are intercepted *before* conversion because their arguments are not
   plain expressions (a range `(x, 0, 1)`, a variable list, an initial guess).
2. **Known math functions** — `sin`, `log`, `sqrt`, … mapped to their SymPy
   counterparts.
3. **Anything else** — an *undefined function application* `Function(name)(...)`.
   This is what makes `y(x)` mean "the unknown function y of x", so ODE/PDE input
   parses naturally.

### What it does

| You write | Result |
|-----------|--------|
| `sqrt(2)`, `1/3 + 1/6` | exact symbolic value (`sqrt(2)`, `1/2`) |
| `N(pi, 30)` | numeric value to N digits |
| `diff(sin(x^2), x)` | `2*x*cos(x**2)` |
| `integrate(exp(-x^2), (x, -oo, oo))` | `sqrt(pi)` |
| `limit(sin(x)/x, x, 0)` | `1` |
| `solve(x^2 - 1, x)` | `[-1, 1]` (symbolic) |
| `solve(cos(x) - x, x)` | `[0.739…]` (**SciPy** fallback, see below) |
| `nsolve(x^3 - 2x - 5, x, 2)` | `2.0945…` (**SciPy** root from a guess) |
| `dsolve(diff(y(x), x) - y(x), y(x))` | `Eq(y(x), C1*exp(x))` (ODE) |
| `pdsolve(x*diff(f(x,y),x) - y*diff(f(x,y),y))` | `Eq(f(x, y), F(x*y))` (PDE) |
| `plot(sin(x), cos(x), (x, -pi, pi))` | writes `scienceum_plot.png` |

### Symbolic first, numeric when needed

* **`solve`** tries SymPy. If SymPy returns nothing (or raises
  `NotImplementedError`) *and* the problem has a single variable, the kernel
  lambdifies the expression and **scans for real roots with SciPy's `brentq`** —
  so transcendental equations like `cos(x) = x` still get an answer.
* **`nsolve(expr, x, guess)`** *always* goes numeric: `scipy.optimize.fsolve`
  from the initial guess.

### Grammar note

The parser only builds an `Equation` at the top level of a statement (`=` is not
allowed inside a call). So inside a command you use the standard "= 0"
convention: solve `x^2 = 1` by writing **`solve(x^2 - 1, x)`**, and give an ODE
as the expression that equals zero (`diff(y(x), x) - y(x)`).

### Plotting

The kernel renders headless (matplotlib's `Agg` backend), writes a PNG, and
returns its **relative** filename — no absolute path is ever produced
(privacy-safe). Six plotting verbs share one model:

| Command | Draws |
|---------|-------|
| `plot(e1, e2, …, (x, a, b))` | one or more curves of single-variable expressions |
| `scatter([x…], [y…])` | explicit points |
| `parametric(fx, fy, (t, a, b))` | a 2-D parametric curve `(fx(t), fy(t))` |
| `contour(f, (x, a, b), (y, c, d))` | a filled contour map of `f(x, y)` |
| `plot3d(f, (x, a, b), (y, c, d))` | a 3-D surface `z = f(x, y)` |
| `separate` | close the running figure; the next plot starts fresh |

**Accumulation.** `plot` / `scatter` / `parametric` *add* to a single shared
figure held on the kernel, so successive cells overlay — you build a picture up
across the notebook. A bare `separate` (or `separate()`) closes that figure so
the next plot is a clean slate. `contour` and `plot3d` are whole-canvas plots:
each renders its own standalone figure. A range `(var, lo, hi)` is optional for
`plot` (it auto-picks the free variable over `[-10, 10]`) and required for the
others.

```
plot(sin(x), (x, -2pi, 2pi))     # figure: sin
plot(cos(x), (x, -2pi, 2pi))     # SAME figure: sin + cos
separate                         # start a new figure
contour(sin(x)*cos(y), (x, -3, 3), (y, -3, 3))
```

#### Gallery

Every image below is produced by the commands shown — regenerate them all with
`python docs/make_images.py`.

| `plot` (accumulated) | `scatter` on a curve | `parametric` |
|:---:|:---:|:---:|
| ![overlay](docs/images/overlay.png) | ![scatter](docs/images/scatter.png) | ![parametric](docs/images/parametric.png) |
| three curves overlaid | points on `x²` | a Lissajous figure |

| `contour` | `plot3d` |
|:---:|:---:|
| ![contour](docs/images/contour.png) | ![plot3d](docs/images/plot3d.png) |
| `sin(x)·cos(y)` | `sin(√(x²+y²))` |

See [`docs/LANGUAGE.md`](docs/LANGUAGE.md#plotting) for the full plotting walk-through.

---

## Visualizing an AST

Both languages ship a dependency-free visualizer with two outputs:

- **Unicode tree** — `tree_string(node)`, drawn with `tree(1)`-style prefix
accumulation (`├─`, `└─`, `│`).
- **Graphviz DOT** — `to_dot(node)`, plain text you render with the standalone
`dot` tool. (Producing DOT text rather than calling a graphviz binding is what
keeps the dependency count at zero.)

```bash
# Python
python -m scienceum.visualize "x^2 + 1 = 0"          # Unicode tree
python -m scienceum.visualize --dot "sin(x^2)" > t.dot && dot -Tpng t.dot -o t.png

# Rust
cargo run --example visualize -- "x^2 + 1 = 0"
cargo run --example visualize -- --dot "sin(x^2)" | dot -Tpng -o t.png
```

```
Equation
├─ Add
│  ├─ Pow
│  │  ├─ Symbol "x"
│  │  └─ Number 2
│  └─ Number 1
└─ Number 0
```

---

## Running it

The repo is split into the **parsers** (the language) and the **app** (a UI
over it):

```
parsers/python   the Python parser + numeric + symbolic (SymPy) kernels
parsers/rust     a standalone Rust port (parser + numeric kernel)
app              the Tauri notebook desktop app
```

### Python parser (3.10+) — `parsers/python`

```bash
cd parsers/python
python demo.py                     # parser showcase + rendered errors
python -m pytest                   # full suite (parser + kernel + symbolic + extensions)
python -m scienceum.visualize "2x^2 - 1"

# symbolic extras (optional)
pip install -r requirements-symbolic.txt
python demo_symbolic.py            # CAS showcase: calculus, solve, ODE/PDE, plot
```

### Rust parser (stable) — `parsers/rust`

```bash
cd parsers/rust
cargo test                         # parser + kernel + visualizer + doctests
cargo run --example demo           # parser showcase
cargo run --example kernel         # evaluation showcase
cargo run --example visualize -- "x + 2*y"
```

### Desktop notebook (Pluto-style, light mode) — `app`

A Tauri app that drives the symbolic kernel from a reactive, cell-based UI
(LaTeX output via KaTeX, inline Matplotlib plots, a shared stateful session).

```bash
cd app
npm install
npm run dev
```

See [`app/README.md`](app/README.md) for the architecture, and the language
reference in [`docs/LANGUAGE.md`](docs/LANGUAGE.md).

Both parsers support **function definitions** (`f(x) := x^2`) and **matrices**
(`[1, 2; 3, 4]`); the symbolic kernel does the real linear algebra.

---

## Layout

```
parsers/
  python/                  Python package + its tools
    scienceum/
      span.py / tokens.py  spans and tokens
      lexer.py             regex lexer
      nodes.py             AST node classes + walk()
      parser.py            Pratt parser (the core)
      errors.py            ParseError + caret rendering
      kernel.py            numeric tree-walking evaluator
      symbolic.py          SymPy/SciPy/matplotlib CAS kernel (optional)
      visualize.py         Unicode tree + DOT
    tests/                 pytest suite (parser, kernel, symbolic, extensions)
    demo.py · demo_symbolic.py · SPEC.md · requirements-symbolic.txt
  rust/                    Rust port (parser + numeric kernel + visualizer)
    src/…  examples/…  tests/…
app/                       Tauri notebook app (Pluto-style, light mode)
  kernel_server.py         Python stdio bridge wrapping SymbolicKernel
  src/…                    frontend (index.html · main.js · styles.css)
  src-tauri/…              Rust shell
docs/LANGUAGE.md           short language reference with examples
```

---

## Roadmap / possible future improvements

Scienceum's goal is to make working with **mathematical algebra and physics**
simpler — a notation close to pen-and-paper math, backed by a real CAS (Symbolic). Some
directions that fit that goal and aren't implemented yet:

- **Control flow in the language** — `if` / `else` expressions and `for` /
  `while` loops, so a cell can express short iterative or conditional
  computations (e.g. a piecewise definition, or a simple numerical loop)
  instead of relying purely on single-expression statements. This would touch
  the grammar (`SPEC.md`), both parsers, and both kernels (numeric + symbolic).
- **A physics-oriented package**, built on top of the symbolic kernel — units
  and dimensional analysis, vectors, and a library of common physics formulas
  (kinematics, energy, electromagnetism, …) expressed in Scienceum notation.
  This is a "maybe": it's a natural extension of the existing CAS layer, not a
  committed feature.
- Broader built-in function coverage and more descriptive error messages for
  the numeric kernel.
- More plotting verbs / styling options in the symbolic kernel and desktop app.

---



