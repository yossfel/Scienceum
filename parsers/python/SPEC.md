# Scienceum Parser — Technical Specification

A **lazy, span-aware parser** for SymPy-flavored mathematical notation. It turns
source text into a structured AST and performs **no evaluation, simplification,
or substitution**. The AST is the contract handed to later stages (SymPy /
SciPy / NumPy backends) which decide *how* and *whether* to evaluate.

> Design stance: the parser commits to *syntax* only. Every semantic decision
> ("is `x` a function or a variable here?", "should this equation be solved?")
> is deferred to a later pass that has the symbol table and the backend. The AST
> preserves structure faithfully so those passes have everything they need.

---

## 1. Parsing strategy

A two-stage pipeline:

```
source ──▶ Lexer ──▶ tokens ──▶ Pratt parser ──▶ AST
            (regex)              (precedence-climbing)
```

* **Lexer** (`lexer.py`): a single master regex scans the source into tokens,
  each tagged with a `Span` (character offsets). Whitespace is skipped (but its
  positions are still reflected in spans). Any unrecognized character is an
  immediate *invalid token* error. `**` and `^` both lex to `POW`, so both the
  SymPy and the conventional power spellings are accepted.

* **Parser** (`parser.py`): a **Pratt / top-down operator-precedence parser**.
  This was chosen over a recursive-descent grammar because precedence,
  associativity, prefix operators, and **implicit multiplication** all fall out
  of one small uniform loop driven by *binding-power* tables — which makes the
  parser trivial to extend later (add an operator = add one table entry).

### Grammar (informal EBNF)

The Pratt loop *implements* this grammar; the EBNF is the reference view.

```
statement   ::= expr ( "=" expr )?            # at most one '='
expr        ::= prefix ( infix prefix )*       # precedence via binding powers
prefix      ::= ("-" | "+") prefix | atom
atom        ::= NUMBER
              | IDENT "(" arglist ")"          # function call
              | IDENT                           # symbol
              | "(" expr ")"                    # group
              | "(" exprlist ")"                # tuple   (>=1 comma, or "()")
              | "[" exprlist "]"                # list
infix       ::= "+" | "-" | "*" | "/" | "^" | <implicit "*">
arglist     ::= ( expr ( "," expr )* )?         # no trailing comma
exprlist    ::= ( expr ( "," expr )* ","? )?    # trailing comma allowed
NUMBER      ::= (\d+\.\d* | \.\d+ | \d+) ([eE][+-]?\d+)?
IDENT       ::= [A-Za-z_][A-Za-z0-9_]*
```

---

## 2. AST node design

Every node subclasses `Node` and carries a `.span`. `repr(node)` reproduces the
canonical notation below (spans are deliberately omitted from `repr` to keep
trees readable and easy to assert against). `node.children` exposes child nodes
for generic traversal (`walk(node)` yields the whole tree pre-order). `__eq__`
is **structural** and span-independent.

| Node           | Fields                       | `repr` form                               |
|----------------|------------------------------|-------------------------------------------|
| `Number`       | `value: int\|float`, `raw`   | `Number(2)`, `Number(3.14)`               |
| `Symbol`       | `name: str`                  | `Symbol("x")`                             |
| `Add` / `Sub`  | `left, right`                | `Add(<l>, <r>)`                           |
| `Mul` / `Div`  | `left, right`                | `Mul(<l>, <r>)`                           |
| `Pow`          | `left, right`                | `Pow(<l>, <r>)`                           |
| `Neg`          | `operand`                    | `Neg(<x>)`                                |
| `Call`         | `name: str`, `args: [Node]`  | `Call("sin", [<a>, ...])`                 |
| `Group`        | `expr`                       | `Group(<e>)`                              |
| `Tuple`        | `elements: [Node]`           | `Tuple([<a>, ...])`                       |
| `List`         | `elements: [Node]`           | `List([<a>, ...])`                        |
| `Equation`     | `lhs, rhs`                   | `Equation(<l>, <r>)`                      |
| `Assignment`   | `target: Symbol, value`      | `Assignment(Symbol("a"), <v>)`            |

Notes on deliberate choices:

* **`Number` keeps `raw`.** The original text is preserved alongside the parsed
  value so the backend can choose exact rational vs. float interpretation
  (`sympy.Integer` vs `sympy.Float`) without re-lexing.
* **`Group` is not unwrapped.** Author-inserted parentheses are retained so a
  later pass can faithfully re-render and can resolve implicit-multiplication
  ambiguity (see §6).
* **`Add`/`Sub`/`Mul`/`Div`/`Pow` are distinct classes** (not a single
  `BinOp(op=...)`) so the repr names match the spec and so a backend visitor can
  `dispatch` on type directly to `sympy.Add`, `sympy.Mul`, etc.
* **`Equation` vs `Assignment`** — both come from `=`. The rule: if the LHS is a
  *bare* `Symbol`, it is an `Assignment`; otherwise an `Equation`. So
  `a = x + 1` → `Assignment`, but `x^2 + 1 = 0` → `Equation`. This is a
  parser-level heuristic and is documented as such; a binding context can
  override it downstream.

---

## 3. Precedence & associativity

Precedence is encoded as `(left_bp, right_bp)` binding-power pairs — higher binds
tighter. Left-associative ops use `right_bp = left_bp + 1`; the
right-associative `^` uses `right_bp = left_bp - 1`.

| Construct                         | Binding power | Associativity      |
|-----------------------------------|---------------|--------------------|
| `=` (equation/assignment)         | lowest        | non-assoc (one `=`)|
| `+`  `-`  (binary)                | 20            | left               |
| `*`  `/`  and **implicit `*`**    | 30            | left               |
| unary `-`  `+`  (prefix)          | 35            | prefix             |
| `^`  (`**`)                       | 40            | **right**          |
| function call / grouping / atoms  | highest       | —                  |

Consequences (all covered by tests):

* `1 + 2 * 3` → `Add(1, Mul(2, 3))`
* `2^3^2` → `Pow(2, Pow(3, 2))`  (right-assoc)
* `1 - 2 - 3` → `Sub(Sub(1, 2), 3)`  (left-assoc)
* `-x^2` → `Neg(Pow(x, 2))`  (unary `-` looser than `^`)
* `2x^2` → `Mul(2, Pow(x, 2))`  (implicit `*` shares `*` precedence; `^` tighter)

---

## 4. Error-handling strategy

* **One exception type**, `ParseError(message, span, source)`. It fails fast at
  the first error (no error recovery — appropriate for a math expression line).
* Every error carries the **exact `Span`** of the offending token (or the
  unclosed opener, for bracket mismatches).
* `ParseError.render()` produces a caret-annotated view:

  ```
  ParseError: unmatched '('; expected ')'
    at line 1, column 1
  1 | (x + 1
    | ^
  ```

* Errors are phrased in terms of what was expected: *"unexpected `=`; expected
  an expression"*, *"expected `,` or `)` in argument list"*.

Specific diagnostics:

| Situation                       | Example      | Message fragment                    |
|---------------------------------|--------------|-------------------------------------|
| unmatched parenthesis           | `(x + 1`     | `unmatched '('`                     |
| unmatched bracket               | `[x, y`      | `unmatched '['`                     |
| stray closing / trailing tokens | `x + 1)`     | `expected end of input`             |
| invalid token                   | `x @ y`      | `invalid token '@'`                 |
| missing argument after comma    | `f(x,)`      | `missing argument after ','`        |
| invalid call / arg syntax       | `f(x y,)`    | `missing argument after ','`        |
| malformed equation              | `x = = 0`    | `expected an expression`            |
| empty LHS                       | `= 0`        | `expected an expression`            |
| dangling operator               | `x + `       | `unexpected end of input`           |
| chained equals                  | `x = y = 0`  | `chained '=' ... not allowed`       |
| bracket mismatch                | `(x]`        | `expected ',' or ')'`               |

---

## 5. Worked examples

### Successful parses

| Input            | AST                                                                                  |
|------------------|--------------------------------------------------------------------------------------|
| `x + 2*y`        | `Add(Symbol("x"), Mul(Number(2), Symbol("y")))`                                      |
| `sin(x^2)`       | `Call("sin", [Pow(Symbol("x"), Number(2))])`                                         |
| `x^2 + 1 = 0`    | `Equation(Add(Pow(Symbol("x"), Number(2)), Number(1)), Number(0))`                   |
| `f(x, y) + 3z`   | `Add(Call("f", [Symbol("x"), Symbol("y")]), Mul(Number(3), Symbol("z")))`            |
| `(x + 1)(x - 1)` | `Mul(Group(Add(Symbol("x"), Number(1))), Group(Sub(Symbol("x"), Number(1))))`        |
| `a = x + 1`      | `Assignment(Symbol("a"), Add(Symbol("x"), Number(1)))`                               |
| `2x^2 - 3.5e-2`  | `Sub(Mul(Number(2), Pow(Symbol("x"), Number(2))), Number(0.035))`                    |
| `[x, y, T]`      | `List([Symbol("x"), Symbol("y"), Symbol("T")])`                                      |
| `(x, y)`         | `Tuple([Symbol("x"), Symbol("y")])`                                                  |

### Errors (rendered)

```
(x + 1            x @ y             f(x,)             x = = 0
ParseError:       ParseError:       ParseError:       ParseError:
unmatched '('     invalid token     missing argument  unexpected '=';
                  '@'               after ','         expected an expression
1 | (x + 1        1 | x @ y         1 | f(x,)         1 | x = = 0
  | ^                 |   ^             |     ^            |     ^
```

Run `python demo.py` for the full set, and `python -m pytest` for the test suite
(46 cases).

---

## 6. The implicit-multiplication / call ambiguity

`sin(x)`, `f(x, y)`, and `x(y+1)` are all *identifier-then-parenthesis*. There is
no purely syntactic way to know that `f` is a function but `x` is a variable.

**Parser rule:** an identifier immediately followed by `(` is parsed as a
`Call`. This is unambiguous, matches the spec's `Call` examples exactly, and —
critically — **preserves structure for the deferred semantic pass**. A later
stage that holds the symbol table can rewrite `Call("x", [e])` into
`Mul(Symbol("x"), Group(e))` once it knows `x` is not a function. This is exactly
the "preserve structure, let later stages decide" mandate.

Implicit multiplication *is* inserted directly for the unambiguous cases, where
the left operand cannot possibly be called: number-then-operand (`2x`,
`2 sin(x)`), group/list-then-operand (`(x+1)(x-1)`), and operand-then-group.

**Extension hooks** (intentionally easy to add later):

* a `function_names` set so known functions (`sin`, `cos`, …) force `Call` and
  everything else becomes implicit `Mul` at parse time; or
* whitespace sensitivity (`f(x)` = call vs `f (x)` = product).

Both are localized to `_nud` in `parser.py`.

---

## 7. Extending toward the backends

The AST is a clean target for a visitor. A SymPy backend, for instance, is a
type-dispatched walk:

```python
def to_sympy(node):
    match node:
        case Number():     return sympy.Integer(node.raw) if "." not in node.raw else sympy.Float(node.raw)
        case Symbol():     return sympy.Symbol(node.name)
        case Add():        return to_sympy(node.left) + to_sympy(node.right)
        case Pow():        return to_sympy(node.left) ** to_sympy(node.right)
        case Call():       return getattr(sympy, node.name)(*map(to_sympy, node.args))
        case Equation():   return sympy.Eq(to_sympy(node.lhs), to_sympy(node.rhs))
        ...
```

Because spans survive on every node, a backend error ("unknown function `fooo`")
can still point at the exact source columns. The parser itself never imports
SymPy/SciPy/NumPy and never evaluates.
```

## File map

```
scienceum/
  __init__.py    public API: parse(), Parser, node classes, ParseError, Span
  span.py        Span (char offsets, line/col, slicing)
  errors.py      ParseError + caret rendering
  tokens.py      TokenType, Token
  lexer.py       tokenize(): regex lexer with spans
  nodes.py       AST node classes + walk()
  parser.py      Pratt parser (the core)
tests/test_parser.py   46 cases (showcase, precedence, implicit mul, errors, spans)
demo.py          runnable showcase
```
