# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/Robora-Lab/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
# B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
# arXiv:2608.03051, 2026.

"""Plain Python functions in place of C++ code: the dynamics of a ModelSpec, a nonlinear constraint or a nonlinear cost.

The function is called once, when the solver is compiled, with symbols in place of numbers. That records its arithmetic,
which is written out as C++ together with its exact derivatives. The GPU runs that C++; no Python runs in a solve.
"""

import functools
import inspect
import itertools
import re
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

_table: Dict[tuple, "Expr"] = {}  # every expression of the function being read, once (equal ones are the same object)
_count = itertools.count()


class Expr:
    """A number the GPU will compute: op applied to args. Nodes are made by _node only, in order of i."""
    __slots__ = ("op", "args", "value", "i")

    def __add__(self, o): return _binary(_add, self, o)
    def __radd__(self, o): return _binary(_add, o, self)
    def __sub__(self, o): return _binary(_sub, self, o)
    def __rsub__(self, o): return _binary(_sub, o, self)
    def __mul__(self, o): return _binary(_mul, self, o)
    def __rmul__(self, o): return _binary(_mul, o, self)
    def __truediv__(self, o): return _binary(_div, self, o)
    def __rtruediv__(self, o): return _binary(_div, o, self)
    def __pow__(self, o): return _binary(_pow, self, o)
    def __rpow__(self, o): return _binary(_pow, o, self)
    def __neg__(self): return _neg(self)
    def __pos__(self): return self
    def __abs__(self): return _call("fabsf", self)
    def conjugate(self): return self

    def __lt__(self, o): return _binary(_compare("<"), self, o)
    def __le__(self, o): return _binary(_compare("<="), self, o)
    def __gt__(self, o): return _binary(_compare(">"), self, o)
    def __ge__(self, o): return _binary(_compare(">="), self, o)
    def __eq__(self, o): return _binary(_compare("=="), self, o)
    def __ne__(self, o): return _binary(_compare("!="), self, o)
    def __and__(self, o): return _binary(_compare("&&"), self, o)
    def __rand__(self, o): return _binary(_compare("&&"), o, self)
    def __or__(self, o): return _binary(_compare("||"), self, o)
    def __ror__(self, o): return _binary(_compare("||"), o, self)
    def __invert__(self): return _node("!", self)
    def __hash__(self): return id(self)

    def __bool__(self):
        raise TypeError("this value is only known on the GPU, so Python cannot decide on it (if, and, or, min, max): use "
                        "np.where(condition, a, b), np.minimum or np.maximum. Make the arrays you give them with "
                        "np.stack([...]), not np.array([...])")

    def __float__(self):
        raise TypeError("this value is only known on the GPU and is not a Python number: use np.sin instead of math.sin, and "
                        "np.array([...]) or np.zeros(n, dtype=object) for an array that holds such values")

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        return _ufunc(ufunc, method, inputs, kwargs)

    def __array_function__(self, func, types, args, kwargs):
        return _unwrap(func(*_wrap(args), **_wrap(kwargs)))

    def __repr__(self):
        return _write(self, {}) if self.op in ("const", "leaf") else f"<value computed on the GPU with {self.op}>"


class Array(np.ndarray):
    """A NumPy array of Expr for which np.where, np.maximum, comparisons, ... work too."""

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        return _ufunc(ufunc, method, inputs, kwargs)

    def __array_function__(self, func, types, args, kwargs):
        if func is np.where:
            if len(args) != 3:
                raise TypeError("np.where needs three arguments here: np.where(condition, a, b)")
            return _array(np.frompyfunc(_select, 3, 1)(*map(_objects, args)))
        return _array(super().__array_function__(func, types, args, kwargs))


def _array(a):
    return _unwrap(a.view(Array) if isinstance(a, np.ndarray) and a.dtype == object else a)


def _unwrap(a):
    return a[()] if isinstance(a, np.ndarray) and a.ndim == 0 else a


def _objects(a) -> np.ndarray:
    """a as a plain array of Expr and Python numbers"""
    a = np.asarray(a)
    return a.view(np.ndarray) if a.dtype == object else a.astype(float).astype(object)


def _wrap(a):
    """Every Expr in the arguments of a NumPy function as an Array without dimensions"""
    if isinstance(a, Expr):
        return np.array(a, dtype=object).view(Array)
    if isinstance(a, dict):
        return {k: _wrap(v) for k, v in a.items()}
    return type(a)(map(_wrap, a)) if type(a) in (list, tuple) else a


def _ufunc(ufunc, method, inputs, kwargs):
    if ufunc.__name__ in _NUMPY:
        kwargs.pop("dtype", None)
        ufunc = np.frompyfunc(_NUMPY[ufunc.__name__], ufunc.nin, 1)
    elif ufunc not in (np.add, np.subtract, np.multiply, np.true_divide, np.negative, np.positive, np.power, np.float_power,
                       np.matmul, np.conjugate):
        raise TypeError(f"np.{ufunc.__name__} is not available in functions for the GPU, only arithmetic, @ and {', '.join(sorted(_NUMPY))}")
    elif ufunc is np.float_power:
        ufunc = np.power
    plain = [_objects(a) for a in inputs] if method == "__call__" else [_objects(inputs[0]), *inputs[1:]]
    if "out" in kwargs:
        kwargs["out"] = tuple(o.view(np.ndarray) if isinstance(o, Array) else o for o in kwargs["out"])
    return _array(getattr(ufunc, method)(*plain, **kwargs))


# ---- Making expressions, simplified where that is free ----

def _node(op: str, *args, value=None) -> Expr:
    key = (op, value, *(a.i for a in args))
    e = _table.get(key)
    if e is None:
        e = Expr()
        e.op, e.args, e.value, e.i = op, args, value, next(_count)
        _table[key] = e
    return e


def _const(v) -> Expr:
    v = float(v)
    if not abs(v) < 3.4e38:
        raise ValueError(f"the constant {v} does not fit in a float")
    return _node("const", value=v)


def _binary(f, a, b):
    """f(a, b) of two scalars; NumPy handles arrays"""
    for o in (a, b):
        if not isinstance(o, (Expr, int, float, np.number, np.bool_)):
            return NotImplemented
    return f(a if isinstance(a, Expr) else _const(a), b if isinstance(b, Expr) else _const(b))


def _is(e: Expr, v: float) -> bool:
    return e.op == "const" and e.value == v


def _add(a, b):
    if a.op == b.op == "const":
        return _const(a.value + b.value)
    if _is(a, 0) or _is(b, 0):
        return b if _is(a, 0) else a
    if b.op == "neg":
        return _sub(a, b.args[0])
    if a.op == "neg":
        return _sub(b, a.args[0])
    return _node("+", *sorted((a, b), key=lambda e: e.i))


def _sub(a, b):
    if a.op == b.op == "const":
        return _const(a.value - b.value)
    if a is b:
        return _const(0)
    if _is(b, 0):
        return a
    if _is(a, 0):
        return _neg(b)
    return _add(a, b.args[0]) if b.op == "neg" else _node("-", a, b)


def _neg(a):
    if a.op == "const":
        return _const(-a.value)
    return a.args[0] if a.op == "neg" else _node("-", a.args[1], a.args[0]) if a.op == "-" else _node("neg", a)


def _mul(a, b):
    if b.op == "const":
        a, b = b, a
    if a.op == "const":
        if b.op == "const" or a.value == 0:
            return _const(a.value * b.value if b.op == "const" else 0)
        if abs(a.value) == 1:
            return b if a.value == 1 else _neg(b)
        if b.op == "*" and b.args[0].op == "const":
            return _mul(_const(a.value * b.args[0].value), b.args[1])
        return _node("*", a, b)
    if a.op == "neg" or b.op == "neg":
        p = _mul(a.args[0] if a.op == "neg" else a, b.args[0] if b.op == "neg" else b)
        return p if a.op == b.op else _neg(p)
    return _node("*", *sorted((a, b), key=lambda e: e.i))


def _div(a, b):
    if _is(b, 0):
        raise ZeroDivisionError("division by the constant 0")
    if a.op == b.op == "const":
        return _const(a.value / b.value)
    if _is(a, 0) or _is(b, 1):
        return a
    return _node("/", a, b)


def _pow(a, b):
    if a.op == b.op == "const":
        return _const(a.value ** b.value)
    if b.op == "const" and abs(b.value) <= 8 and float(b.value).is_integer():
        n, result = int(abs(b.value)), _const(1)
        for bit in bin(n)[2:]:
            result = _mul(result, result)
            if bit == "1":
                result = _mul(result, a)
        return result if b.value >= 0 else _div(_const(1), result)
    return _call("sqrtf", a) if _is(b, 0.5) else _call("powf", a, b)


def _select(c, a, b):
    if not isinstance(c, Expr):
        return a if c else b
    a, b = (v if isinstance(v, Expr) else _const(v) for v in (a, b))
    return a if a is b else _node("?", c, a, b)


def _compare(op):
    return lambda a, b: _node(op, a, b)


def _call(name: str, *args):
    args = [a if isinstance(a, Expr) else _const(a) for a in args]
    if all(a.op == "const" for a in args):
        return _const(_FUNCTIONS[name][0](*(a.value for a in args)))
    return _node(name, *args)


# C++ function: (the same with numbers, its derivative by each argument, given the arguments and the result y)
_FUNCTIONS = {
    "sinf": (np.sin, lambda y, a: [_call("cosf", a)]),
    "cosf": (np.cos, lambda y, a: [-_call("sinf", a)]),
    "tanf": (np.tan, lambda y, a: [1 + y * y]),
    "asinf": (np.arcsin, lambda y, a: [1 / _call("sqrtf", 1 - a * a)]),
    "acosf": (np.arccos, lambda y, a: [-1 / _call("sqrtf", 1 - a * a)]),
    "atanf": (np.arctan, lambda y, a: [1 / (1 + a * a)]),
    "atan2f": (np.arctan2, lambda y, a, b: [b / (a * a + b * b), -a / (a * a + b * b)]),
    "sinhf": (np.sinh, lambda y, a: [_call("coshf", a)]),
    "coshf": (np.cosh, lambda y, a: [_call("sinhf", a)]),
    "tanhf": (np.tanh, lambda y, a: [1 - y * y]),
    "expf": (np.exp, lambda y, a: [y]),
    "logf": (np.log, lambda y, a: [1 / a]),
    "sqrtf": (np.sqrt, lambda y, a: [0.5 / y]),
    "fabsf": (abs, lambda y, a: [_select(a >= 0, 1, -1)]),
    "powf": (pow, lambda y, a, b: [b * _call("powf", a, b - 1), _const(0) if b.op == "const" else y * _call("logf", a)]),
    "fmaxf": (max, lambda y, a, b: [_select(a >= b, 1, 0), _select(a >= b, 0, 1)]),
    "fminf": (min, lambda y, a, b: [_select(a <= b, 1, 0), _select(a <= b, 0, 1)]),
}

# The derivatives of the other operations, each times g, the derivative by the result
_ARITHMETIC = {
    "+": lambda g, y, a, b: [g, g],
    "-": lambda g, y, a, b: [g, -g],
    "neg": lambda g, y, a: [-g],
    "*": lambda g, y, a, b: [2 * g * a, None] if a is b else [g * b, g * a],
    "/": lambda g, y, a, b: [g / b, -(g * y) / b],
    "?": lambda g, y, c, a, b: [None, _select(c, g, 0), _select(c, 0, g)],
}

# NumPy function: the same for one Expr (or number) per argument
_NUMPY = {np_name: functools.partial(_call, c_name) for np_name, c_name in dict(
    sin="sinf", cos="cosf", tan="tanf", arcsin="asinf", arccos="acosf", arctan="atanf", arctan2="atan2f", sinh="sinhf",
    cosh="coshf", tanh="tanhf", exp="expf", log="logf", sqrt="sqrtf", absolute="fabsf", fabs="fabsf", maximum="fmaxf",
    minimum="fminf").items()}
_NUMPY.update(
    square=lambda a: a * a,
    hypot=lambda a, b: _call("sqrtf", a * a + b * b),
    sign=lambda a: _select(a > 0, 1, _select(a < 0, -1, 0)),
    clip=lambda a, lo, hi: _call("fminf", _call("fmaxf", a, lo), hi),
    less=lambda a, b: a < b, less_equal=lambda a, b: a <= b, greater=lambda a, b: a > b, greater_equal=lambda a, b: a >= b,
    equal=lambda a, b: a == b, not_equal=lambda a, b: a != b,
    logical_and=lambda a, b: a & b, logical_or=lambda a, b: a | b, logical_not=lambda a: ~a,
    bitwise_and=lambda a, b: a & b, bitwise_or=lambda a, b: a | b, invert=lambda a: ~a,
)
for _name in ("sin", "cos", "tan", "arcsin", "arccos", "arctan", "arctan2", "sinh", "cosh", "tanh", "exp", "log", "sqrt", "fabs", "hypot"):
    setattr(Expr, _name, lambda self, *args, _f=_NUMPY[_name]: _f(self, *args))  # np.sin(np.array([...])) calls these


# ---- Derivatives and C++ code ----

def _reachable(nodes: Sequence[Expr]) -> List[Expr]:
    """The nodes and everything they are computed from, arguments first."""
    found, todo = {}, list(nodes)
    while todo:
        e = todo.pop()
        if e.i not in found:
            found[e.i] = e
            todo.extend(e.args)
    return [found[i] for i in sorted(found)]


def _gradient(y: Expr) -> Dict[int, Expr]:
    """The derivative of y by everything it is computed from (reverse mode), by the i of the node."""
    grad = {y.i: _const(1)}
    for e in reversed(_reachable([y])):
        g = grad.get(e.i)
        if g is None or not e.args:
            continue
        parts = _ARITHMETIC[e.op](g, e, *e.args) if e.op in _ARITHMETIC else [g * d for d in _FUNCTIONS[e.op][1](e, *e.args)]
        for a, d in zip(e.args, parts):
            if d is not None and not _is(d, 0):
                grad[a.i] = grad[a.i] + d if a.i in grad else d
    return grad


def _write(e: Expr, names: Dict[int, str]) -> str:
    a = [names[x.i] for x in e.args]
    if e.op == "leaf":
        return e.value
    if e.op == "const":
        s = f"{e.value:.9g}"
        s += "f" if "." in s or "e" in s else ".0f"
        return f"({s})" if e.value < 0 else s
    if e.op in ("neg", "!"):
        return f"({'-' if e.op == 'neg' else '!'}{a[0]})"
    if e.op == "?":
        return f"({a[0]} ? {a[1]} : {a[2]})"
    return f"{e.op}({', '.join(a)})" if e.op in _FUNCTIONS else f"({a[0]} {e.op} {a[1]})"


_CONDITIONS = ("<", "<=", ">", ">=", "==", "!=", "&&", "||", "!")


def _code(outputs: Sequence[Tuple[str, Expr]]) -> str:
    """C++ statements that set each name to its expression. What is used more than once is computed once."""
    nodes = _reachable([e for _, e in outputs])
    uses, names, depth, lines = {}, {}, {}, []
    for e in nodes:
        for a in e.args:
            uses[a.i] = uses.get(a.i, 0) + 1
    for _, e in outputs:
        uses[e.i] = uses.get(e.i, 0) + 1
    for e in nodes:
        names[e.i] = _write(e, names)
        depth[e.i] = 1 + max((depth[a.i] for a in e.args), default=-1)
        if e.args and (uses[e.i] > 1 or depth[e.i] > 12):
            lines.append(f"const {'bool' if e.op in _CONDITIONS else 'float'} v{len(lines)} = {names[e.i]};")
            names[e.i], depth[e.i] = f"v{len(lines) - 1}", 0
    return "\n".join("        " + line for line in lines + [f"{name} = {names[e.i]};" for name, e in outputs])


# ---- Reading a function ----

def _symbols(name: str, n: int) -> List[Expr]:
    return [_node("leaf", value=f"{name}[{i}]") for i in range(n)]


def _vector(values) -> Array:
    return np.array(values, dtype=object).view(Array)


class _ModelParams:
    """p in the dynamics: p.g is the member g of ModelSpec.params_struct."""

    def __init__(self, params_struct: str, names: Sequence[str]):
        code = re.sub(r"//[^\n]*|/\*.*?\*/", " ", params_struct, flags=re.S)
        cast = "(float)" if re.search(r"\b(double|int|unsigned|bool)\b", code) else ""
        for name in names:
            array = re.search(rf"\b{name}\s*((?:\[[^\]]*\]\s*)+)", code)
            if array is None:
                setattr(self, name, _node("leaf", value=f"{cast}p.{name}"))
                continue
            sizes = re.findall(r"\[\s*(\w*)\s*\]", array[1])
            if all(s.isdigit() for s in sizes):  # other sizes: no attribute, as for an unknown name
                shape = tuple(map(int, sizes))
                setattr(self, name, _vector([_node("leaf", value=f"{cast}p.{name}" + "".join(f"[{i}]" for i in index))
                                             for index in np.ndindex(*shape)]).reshape(shape))

    def __getattr__(self, name):
        raise AttributeError(f"the model has no parameter {name!r}: params_struct gives {list(vars(self))}")


def _outputs(function: Callable, available: dict, n: int, what: str) -> List[Expr]:
    """Call function with the symbols its arguments are named after, and check that it returns n values."""
    where = f"{what} (Python function {getattr(function, '__name__', function)!r})"
    args = {}
    for name, par in inspect.signature(function).parameters.items():
        if name in available:
            args[name] = available[name]
        elif par.default is par.empty:
            raise ValueError(f"{where}: unknown argument {name!r}, the arguments can be {', '.join(available)}")
    if any(inspect.signature(function).parameters[a].kind is inspect.Parameter.POSITIONAL_ONLY for a in args):
        result = function(*args.values())
    else:
        result = function(**args)
    try:
        values = [v if isinstance(v, Expr) else _const(v) for v in np.array(result, dtype=object).reshape(-1)]
    except (TypeError, ValueError) as e:
        raise ValueError(f"{where} must return a flat list of {n} value{'s' if n > 1 else ''}, got {result!r}") from e
    if len(values) != n:
        raise ValueError(f"{where} must return {n} value{'s' if n > 1 else ''}, got {len(values)}")
    return values


def _reads(f):
    """Run f with an empty table, and remember its last results: the same function is read once."""
    @functools.lru_cache(maxsize=256)
    def run(*args):
        _table.clear()
        try:
            return f(*args)
        finally:
            _table.clear()
    return run


@_reads
def dynamics_code(function: Callable, nx: int, nu: int, n_global: int, params_struct: str, param_names: tuple) -> Tuple[str, str]:
    """C++ for dx = function(x, u, glob, p) and for its derivatives Jx and Ju"""
    x, u, glob = _symbols("x", nx), _symbols("u", nu), _symbols("glob", n_global)
    dx = _outputs(function, dict(x=_vector(x), u=_vector(u), glob=_vector(glob), p=_ModelParams(params_struct, param_names)),
                  nx, "dynamics_body")
    jac = []
    for r, y in enumerate(dx):
        grad = _gradient(y)
        jac += [(f"{J}[{r} * {width} + {c}]", grad[v.i]) for J, width, by in (("Jx", "NX", x), ("Ju", "NU_JAC", u + glob))
                for c, v in enumerate(by) if v.i in grad]
    return _code([(f"dx[{r}]", y) for r, y in enumerate(dx)]), _code(jac)


@_reads
def stage_code(function: Callable, what: str, sizes: tuple, n_params: int, rows: int, out: str, jac: str) -> Tuple[str, str]:
    """C++ for the rows of function(x, u, glob, aux, w, p) and for their derivatives by the stage vector w. out and jac
    name the results, e.g. "g[{r}]" and "J[{r} * NX_BAR + {c}]"."""
    nx, nu, n_global, n_aux, nx_bar = sizes
    w = _symbols("x", nx) + _symbols("u", nu) + _symbols("glob", n_global) + _symbols("aux", n_aux)
    w += _symbols("w", nx_bar)[len(w):]  # manual passive inputs
    parts = np.split(_vector(w), np.cumsum([nx, nu, n_global, n_aux]))
    ys = _outputs(function, dict(zip(("x", "u", "glob", "aux"), parts), w=_vector(w), p=_vector(_symbols("p", n_params))), rows, what)
    grads = [_gradient(y) for y in ys]
    return (_code([(out.format(r=r), y) for r, y in enumerate(ys)]),
            _code([(jac.format(r=r, c=c), g[v.i]) for r, g in enumerate(grads) for c, v in enumerate(w) if v.i in g]))


class StageFunction:
    """A nonlinear constraint or cost whose code may be a Python function. _CODE names the two arguments with the code and its
    derivatives, and the results they set."""
    _CODE: Tuple[str, str, str, str]

    def read_function(self, model):
        """Write the function as C++ for this model (nothing to do if the code is given as C++)."""
        body, _, out, jac = self._CODE
        f = getattr(self, body)
        if callable(f):
            sizes = (model.nx, model.eff_nu_ctrl, model.n_global, model.n_aux, model.nx_bar)
            self._from_function = stage_code(f, f"{type(self).__name__}: {body}", sizes, self.n_params, getattr(self, "rows", 1), out, jac)

    @property
    def code(self) -> Tuple[str, Optional[str]]:
        """The C++ code and, unless it is left to finite differences, that of its derivatives"""
        body, derivative = (getattr(self, name) for name in self._CODE[:2])
        if not callable(body):
            return body, derivative
        return self._from_function[0], self._from_function[1] if derivative is None else derivative
