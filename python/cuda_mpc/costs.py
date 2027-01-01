# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/Robora-Lab/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
# B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
# arXiv:2608.03051, 2026.

"""Nonlinear costs for cuda_mpc.compile_solver(..., costs=[...]). They are added to the quadratic cost of set_cost and
approximated by a quadratic one once per SQP iteration; the ADMM iterations stay the same (docs/cost.md).
"""

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Union
import hashlib
import numpy as np

from .functions import StageFunction


class CostSpec:
    """Base class for compile-time + runtime nonlinear cost specifications."""

    def cpp_type(self, model_name: str, nx_bar: int) -> str:
        raise NotImplementedError

    def cpp_preamble(self, model_name: str, nx_bar: int) -> str:
        return ""

    def pack_params(self, nx_bar: int) -> np.ndarray:
        return np.zeros(0, dtype=np.float32)

    def cpp_unpack_params(self, var_expr: str, ptr_expr: str, offset: int, nx_bar: int) -> tuple:
        return [], offset

    def at_nodes(self, nodes: Optional[Sequence[int]]):
        """Apply this cost only at the given horizon nodes (1..N; node 0 is the fixed initial state);
        it is off at every other node. None (the default) means every node 1..N. Returns self."""
        self._nodes = None if nodes is None else sorted({int(k) for k in nodes})
        return self

    @property
    def nodes(self) -> Optional[List[int]]:
        """Horizon nodes this cost is restricted to (None: every node 1..N)."""
        return getattr(self, "_nodes", None)


@dataclass
class NonlinearCost(StageFunction, CostSpec):
    """A sum of squares, for what should become zero (a position error, the distance to a path):
        L = 0.5 * sum_i weights[i] * r_i(x, u)^2

    Weights and params can change between solves without recompiling: set_cost_params, or per node with
    set_stage_cost_params.

    Args:
        rows: number of residual entries M (>= 1).
        r_body: C++/CUDA statements that set r[0..M-1]. Available names: w (physical stage vector
            (x_k, u_{k-1}), NX_BAR entries), x = w (state), u = w + NX (inputs), p (params array),
            glob and aux (the extra optimization variables, if the model has them), the constants NX, NU, NX_BAR,
            GLOBAL_OFFSET, AUX_OFFSET (where glob and aux start in w), and helper sq(v) = v * v.
            Or a Python function of any of (x, u, glob, aux, w, p) that returns the M values.
        weights: M nonnegative weights (default: all 1.0).
        params: runtime parameters p[0..], changeable without recompiling.
        jacobian_body: optional C++ statements setting J[r * NX_BAR + c] = dr_r / dw_c (J is
            pre-zeroed; same names as r_body). Without it, central finite differences are used, or the exact
            derivatives if r_body is a Python function.
        n_params: size of the params array (default len(params)).
    """
    rows: int
    r_body: Union[str, Callable]
    weights: Optional[Sequence[float]] = None
    params: Sequence[float] = ()
    jacobian_body: Optional[str] = None
    n_params: Optional[int] = None

    def __post_init__(self):
        self.rows = int(self.rows)
        if self.rows < 1:
            raise ValueError("NonlinearCost: rows must be >= 1")
        if self.weights is None:
            self.weights = [1.0] * self.rows
        else:
            w = [float(v) for v in self.weights]
            if len(w) != self.rows:
                raise ValueError(f"NonlinearCost: weights has {len(w)} values, expected rows = {self.rows}")
            if any(v < 0.0 for v in w):
                raise ValueError("NonlinearCost: weights must be >= 0")
            self.weights = w
        self.params = [float(v) for v in self.params]
        npar = len(self.params) if self.n_params is None else int(self.n_params)
        if npar < len(self.params):
            raise ValueError(f"NonlinearCost: n_params = {npar} < len(params) = {len(self.params)}")
        self.n_params = npar

    _CODE = ("r_body", "jacobian_body", "r[{r}]", "J[{r} * NX_BAR + {c}]")

    def _struct_name(self, model_name: str) -> str:
        r_body, jacobian_body = self.code
        key = f"{model_name}|{self.rows}|{self.n_params}|{r_body}|{jacobian_body}"
        return "NLCost_" + hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]

    def cpp_preamble(self, model_name: str, nx_bar: int) -> str:
        r_body, jacobian_body = self.code
        np_arr = max(1, self.n_params)
        names = f"""        using _Tr = cuda_mpc::ModelTraits<{model_name}>;
        constexpr int NX = _Tr::NX, NU = _Tr::NU, NX_BAR = _Tr::NX_BAR;
        constexpr int NU_CTRL = _Tr::NU_CTRL, N_GLOBAL = _Tr::N_GLOBAL, N_AUX = _Tr::N_AUX;
        constexpr int GLOBAL_OFFSET = _Tr::GLOBAL_OFFSET, AUX_OFFSET = _Tr::AUX_OFFSET;
        (void)NX; (void)NU; (void)NX_BAR; (void)NU_CTRL; (void)N_GLOBAL; (void)N_AUX; (void)GLOBAL_OFFSET; (void)AUX_OFFSET;
        const float* x = w; const float* u = w + NX; const float* glob = w + GLOBAL_OFFSET; const float* aux = w + AUX_OFFSET; const float* p = P.p;
        (void)x; (void)u; (void)glob; (void)aux; (void)p;
        auto sq = [](float v) {{ return v * v; }}; (void)sq;"""
        jac = ""
        if jacobian_body is not None:
            jac = f"""
    __host__ __device__ static void jacobian(const float* w, const Params& P, float* J) {{
{names}
{jacobian_body}
    }}"""
        return f"""
struct {self._struct_name(model_name)} {{
    static constexpr int ROWS = {self.rows};
    struct Params {{
        float w[{self.rows}] = {{}};
        float p[{np_arr}] = {{}};
    }};
    __host__ __device__ static float weight(int row, const Params& P) {{ return P.w[row]; }}
    __host__ __device__ static void residual(const float* w, const Params& P, float* r) {{
{names}
{r_body}
    }}{jac}
}};
"""

    def cpp_type(self, model_name: str, nx_bar: int) -> str:
        return f"cuda_mpc::NonlinearLeastSquaresCost<{model_name}, {self._struct_name(model_name)}>"

    def pack_params(self, nx_bar: int) -> np.ndarray:
        w = np.asarray(self.weights, dtype=np.float32).reshape(self.rows)
        p = np.zeros(max(1, self.n_params), dtype=np.float32)
        p[:len(self.params)] = self.params
        return np.concatenate((w, p))

    def cpp_unpack_params(self, var_expr: str, ptr_expr: str, offset: int, nx_bar: int) -> tuple:
        np_arr = max(1, self.n_params)
        lines = [
            f"for (int _k = 0; _k < {self.rows}; ++_k) {var_expr}.w[_k] = {ptr_expr}[{offset} + _k];",
            f"for (int _k = 0; _k < {np_arr}; ++_k) {var_expr}.p[_k] = {ptr_expr}[{offset + self.rows} + _k];",
        ]
        return lines, offset + self.rows + np_arr


@dataclass
class ScalarNonlinearCost(StageFunction, CostSpec):
    """Any smooth function L(x, u) as a cost, e.g. a reward (negative cost), a barrier or a learned value function.
    Where a sum of squares fits, NonlinearCost converges more reliably.

    Args:
        eval_body: C++/CUDA statements that assign the scalar ``cost`` (float, initialized to 0.0f).
            Available names: w, x = w, u = w + NX, p = P.p, NX, NU, NX_BAR, sq(v), and the extra
            variables glob and aux, which start at w[GLOBAL_OFFSET] and w[AUX_OFFSET].
            Or a Python function of any of (x, u, glob, aux, w, p) that returns the cost.
        grad_body: optional C++ statements setting g[0..NX_BAR-1] (pre-zeroed); else central FD, or the
            exact slope if eval_body is a Python function.
        hessian_body: optional C++ statements setting symmetric PSD H[r * NX_BAR + c] (pre-zeroed);
            without it only the slope is used, and reg.
        reg: holds each SQP iteration near the previous plan (default 0.0). Raise it when the plan jumps back and
            forth; it does not change the solution. Can change without recompiling.
        params: runtime parameters p[0..], changeable via set_cost_params / set_stage_cost_params.
        n_params: size of the params array (default len(params)).
    """
    eval_body: Union[str, Callable]
    grad_body: Optional[str] = None
    hessian_body: Optional[str] = None
    reg: float = 0.0
    params: Sequence[float] = ()
    n_params: Optional[int] = None

    def __post_init__(self):
        self.reg = float(self.reg)
        if self.reg < 0.0:
            raise ValueError("ScalarNonlinearCost: reg must be >= 0")
        self.params = [float(v) for v in self.params]
        npar = len(self.params) if self.n_params is None else int(self.n_params)
        if npar < len(self.params):
            raise ValueError(f"ScalarNonlinearCost: n_params = {npar} < len(params) = {len(self.params)}")
        self.n_params = npar

    _CODE = ("eval_body", "grad_body", "cost", "g[{c}]")

    def _struct_name(self, model_name: str) -> str:
        eval_body, grad_body = self.code
        key = f"{model_name}|{self.n_params}|{eval_body}|{grad_body}|{self.hessian_body}"
        return "NLScalarCost_" + hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]

    def cpp_preamble(self, model_name: str, nx_bar: int) -> str:
        eval_body, grad_body = self.code
        np_arr = max(1, self.n_params)
        names = f"""        using _Tr = cuda_mpc::ModelTraits<{model_name}>;
        constexpr int NX = _Tr::NX, NU = _Tr::NU, NX_BAR = _Tr::NX_BAR;
        constexpr int NU_CTRL = _Tr::NU_CTRL, N_GLOBAL = _Tr::N_GLOBAL, N_AUX = _Tr::N_AUX;
        constexpr int GLOBAL_OFFSET = _Tr::GLOBAL_OFFSET, AUX_OFFSET = _Tr::AUX_OFFSET;
        (void)NX; (void)NU; (void)NX_BAR; (void)NU_CTRL; (void)N_GLOBAL; (void)N_AUX; (void)GLOBAL_OFFSET; (void)AUX_OFFSET;
        const float* x = w; const float* u = w + NX; const float* glob = w + GLOBAL_OFFSET; const float* aux = w + AUX_OFFSET; const float* p = P.p;
        (void)x; (void)u; (void)glob; (void)aux; (void)p;
        auto sq = [](float v) {{ return v * v; }}; (void)sq;"""
        grad = ""
        if grad_body is not None:
            grad = f"""
    __host__ __device__ static void gradient(const float* w, const Params& P, float* g) {{
{names}
{grad_body}
    }}"""
        hess = ""
        if self.hessian_body is not None:
            hess = f"""
    __host__ __device__ static void hessian(const float* w, const Params& P, float* H) {{
{names}
{self.hessian_body}
    }}"""
        return f"""
struct {self._struct_name(model_name)} {{
    struct Params {{
        float reg = 0.0f;
        float p[{np_arr}] = {{}};
    }};
    __host__ __device__ static float reg(const Params& P) {{ return P.reg; }}
    __host__ __device__ static float eval(const float* w, const Params& P) {{
{names}
        float cost = 0.0f;
{eval_body}
        return cost;
    }}{grad}{hess}
}};
"""

    def cpp_type(self, model_name: str, nx_bar: int) -> str:
        return f"cuda_mpc::ScalarNonlinearCost<{model_name}, {self._struct_name(model_name)}>"

    def pack_params(self, nx_bar: int) -> np.ndarray:
        p = np.zeros(max(1, self.n_params), dtype=np.float32)
        p[:len(self.params)] = self.params
        return np.concatenate((np.array([self.reg], dtype=np.float32), p))

    def cpp_unpack_params(self, var_expr: str, ptr_expr: str, offset: int, nx_bar: int) -> tuple:
        np_arr = max(1, self.n_params)
        lines = [
            f"{var_expr}.reg = {ptr_expr}[{offset}];",
            f"for (int _k = 0; _k < {np_arr}; ++_k) {var_expr}.p[_k] = {ptr_expr}[{offset + 1} + _k];",
        ]
        return lines, offset + 1 + np_arr

