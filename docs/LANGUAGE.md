# The Scienceum Language — Essentials

Scienceum is a tiny notation for doing mathematics. You write maths the way you'd
write it on paper; the kernel turns it into exact symbolic results (via SymPy),
numbers (SciPy/NumPy), or plots (Matplotlib).

**A cell is one or more statements, one per line.** Run a cell to evaluate every
line in order; the **last line's value** is shown (like a Jupyter / Pluto cell).
Assignments are remembered and reused by later lines *and* later cells (a shared
session). So both of these work:

```
x^2 + 1            # a single line — its value is shown

a = 3              # several lines in one cell:
b = 4              #   each runs in order,
a + b              #   and the last line's value (7) is shown
```

A statement that genuinely spans several lines (an unbalanced bracket, a trailing
operator, or a multi-line matrix) is rejoined automatically, so you can write

```
A = [1, 2;
     3, 4]
det(A)
```

without the line break breaking it.

---

## 1. Expressions

Ordinary arithmetic with the usual precedence:

| You write | Means | Result |
|-----------|-------|--------|
| `2 + 3*4` | `2 + (3·4)` | `14` |
| `2^10` | power (`^` or `**`) | `1024` |
| `1/3 + 1/6` | exact fractions | `1/2` |
| `2x^2 - 3` | **implicit ×** (`2x` = `2*x`) | `2*x**2 - 3` |
| `(x+1)(x-1)` | implicit × of groups | `x**2 - 1` after `expand` |

- `^` and `**` both mean power. `^` is **right-associative**: `2^3^2 = 2^(3^2)`.
- Unary minus binds looser than power: `-x^2` is `-(x^2)`.
- **Symbolic by default**: `sqrt(2)` stays `sqrt(2)`. Ask for a number with `N(...)`.

## 2. Names, constants, lists

```
a = x^2 - 2        # assignment — 'a' is reusable in later cells
[x, y, T]          # a list (e.g. variables to solve for)
(x, 0, 1)          # a tuple — used for ranges: (variable, from, to)
```

Built-in constants: `pi`, `e`, `tau`, `oo` (or `inf`) for ∞, `I` for the
imaginary unit.

## 3. Functions

Common functions are known to the kernel:

```
sin cos tan   asin acos atan atan2   sinh cosh tanh
exp  log ln   log2 log10   sqrt cbrt
abs sign floor ceil   factorial gamma erf   Min Max
```

> Any other name applied to arguments — e.g. `y(x)` — is treated as an *unknown
> function*. That is exactly what differential equations need.

### Defining your own — use `:=`

`:=` (read "is defined as") makes a reusable function. It is deliberately
**different from `=`** so a definition is never mistaken for an assignment or an
equation:

```
f(x) := x^2 + 1        # a one-argument function
g(x, y) := x^2 + y^2   # several arguments
```

Once defined, call it like any other function, including inside commands:

```
f(3)             # 10
diff(f(x), x)    # 2*x          — the body is substituted, then differentiated
solve(f(x) - 5, x)            # -2, 2
```

Rules: the left of `:=` must be a signature `name(p1, p2, …)` whose parameters
are plain names. Compare:

| Written | Meaning |
|---------|---------|
| `a = x + 1`   | **assignment** — bind the value `x + 1` to `a` |
| `f(x) := x^2` | **definition** — define a function `f` |
| `x^2 = 1`     | **equation** — a relation (solve it with `solve(x^2 - 1, x)`) |

## 4. Matrices

Write a matrix with `,` between columns and `;` between rows:

```
[1, 2; 3, 4]     # a 2×2 matrix
[1; 2; 3]        # a 3×1 column vector
[1, 2, 3]        # NO semicolon -> an ordinary list, not a matrix
```

Rows must all have the same length. Matrices support ordinary arithmetic and a
few commands:

```
A = [1, 2; 3, 4]
det(A)             # -2
inv(A)             # the inverse
transpose(A)       # the transpose
eigenvals(A)       # list of eigenvalues
A * A              # matrix product
A + A              # element-wise sum
eye(3)             # 3×3 identity      (also zeros(2,3), ones(2))
```

---

## 5. Commands (the verbs)

### Numbers
```
N(pi, 20)              # numeric value, 20 digits
evalf(sqrt(2))         # same thing
```

### Algebra
```
expand((x + 1)^3)      # x^3 + 3x^2 + 3x + 1
factor(x^3 - x)        # x(x - 1)(x + 1)
simplify(...)   together(...)   apart(...)   cancel(...)   trigsimp(...)
subs(x^2 + 1, x, 3)    # substitute x = 3  ->  10
```

### Calculus
```
diff(sin(x^2), x)          # derivative
diff(x^4, x, 2)            # 2nd derivative
integrate(1/(1+x^2), x)    # indefinite integral
integrate(exp(-x^2), (x, -oo, oo))   # definite: (var, from, to)
limit((1 + 1/x)^x, x, oo)  # limit as x -> oo
series(cos(x), x, 0, 8)    # Taylor series at 0, up to order 8
```

### Solving equations
Pass the expression that equals **zero** (solve `x^2 = 1` as `x^2 - 1`):

```
solve(x^2 - 1, x)          # [-1, 1]   (symbolic)
solve(a, x)                # uses 'a' bound earlier
solve(cos(x) - x, x)       # no closed form -> automatic numeric fallback
nsolve(x^3 - 2x - 5, x, 2) # always numeric, from an initial guess (= 2)
```

### Differential equations
```
dsolve(diff(y(x), x, 2) + y(x))           # ODE: y'' + y = 0
pdsolve(x*diff(f(x,y), x) - y*diff(f(x,y), y))   # PDE
```

### Plotting

A `(variable, from, to)` tuple sets the range; every other argument is a curve:

```
plot(sin(x), (x, -pi, pi))
plot(sin(x), cos(x), (x, -pi, pi))   # several curves in one call
plot(x^2 - 2)                        # default range [-10, 10] if none given
```

**Plots accumulate.** Each `plot` (and `scatter`, `parametric`) *adds* to the
running figure instead of replacing it, so you can build a picture up across
cells. Write **`separate`** on its own line to start a fresh figure:

```
plot(sin(x), (x, -2pi, 2pi))   # figure: sin
plot(cos(x), (x, -2pi, 2pi))   # SAME figure: sin + cos
plot(sin(x)*cos(x), (x, -2pi, 2pi))   # SAME figure: + their product
separate                       # close it; the next plot starts a new one
plot(x^2, (x, -3, 3))          # a brand-new figure with just x²
```

![Three curves overlaid on one figure](images/overlay.png)

The range is only needed once — later `plot` cells may omit it (they default to
`[-10, 10]`, or you can repeat the same range to keep the view tidy).

**Points on a curve — `scatter([x…], [y…])`.** Two equal-length lists of
numbers, drawn as markers on the shared figure (so they land on top of any
curve you already plotted):

```
plot(x^2, (x, -3, 3))
scatter([-3, -2, -1, 0, 1, 2, 3], [9, 4, 1, 0, 1, 4, 9])
```

![A parabola with sample points scattered on it](images/scatter.png)

**Parametric curves — `parametric(fx, fy, (t, a, b))`.** Draws the path
`(fx(t), fy(t))` as `t` runs over `[a, b]`:

```
parametric(sin(3t), sin(2t), (t, 0, 2pi))   # a Lissajous figure
```

![A Lissajous parametric curve](images/parametric.png)

**Contour maps — `contour(f, (x, a, b), (y, c, d))`.** A filled contour plot of a
two-variable expression (its own figure, with a colour bar):

```
contour(sin(x)*cos(y), (x, -3, 3), (y, -3, 3))
```

![Filled contour map of sin(x)·cos(y)](images/contour.png)

**3-D surfaces — `plot3d(f, (x, a, b), (y, c, d))`.** The surface `z = f(x, y)`:

```
plot3d(sin(sqrt(x^2 + y^2)), (x, -6, 6), (y, -6, 6))
```

![3-D surface plot of a radial ripple](images/plot3d.png)

> `contour` and `plot3d` are whole-canvas plots: each call makes its own figure
> and does not accumulate. The gallery above is regenerated from these exact
> commands by `python docs/make_images.py`.

---

## 6. Cheat sheet

```
2x^2 + 1                 implicit multiply, exact
a = expand((x+1)^4)      bind a result for reuse
f(x) := x^2 + 1          define a function (':=', not '=')
diff(f(x), x)            differentiate its body
solve(x^2 - x - 1, x)    golden ratio, exactly
integrate(1/x, (x, 1, e))   ->  1
N(integrate(sin(x), (x, 0, 1)), 10)   numeric definite integral
det([1, 2; 3, 4])        matrix determinant  ->  -2
plot(exp(-x^2), (x, -3, 3))     a curve (adds to the running figure)
separate                        start a fresh figure
scatter([0, 1, 2], [0, 1, 4])   explicit points on it
parametric(cos(t), sin(t), (t, 0, 2pi))   a parametric curve
contour(sin(x)*cos(y), (x, -3, 3), (y, -3, 3))   a contour map
plot3d(x^2 + y^2, (x, -3, 3), (y, -3, 3))        a 3-D surface
```

## 7. Errors

Mistakes are reported with a caret pointing at the exact spot:

```
x +
ParseError: unexpected end of input; expected an expression
  at line 1, column 4
1 | x +
  |    ^
```

That's the whole language. The rule of thumb: **write the maths, name what you
want to keep, and reach for a command (`solve`, `diff`, `plot`, …) when you want
the kernel to *do* something with it.**
