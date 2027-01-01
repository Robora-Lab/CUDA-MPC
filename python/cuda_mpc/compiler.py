# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/Robora-Lab/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
# B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
# arXiv:2608.03051, 2026.

"""JIT compiler and ctypes Python wrapper for cuda_mpc::MPCSolver.

Compiles any (ModelSpec, Constraints) pair once via nvcc into a content-hashed
shared library (.so) and exposes a fast, zero-dependency NumPy interface.
"""

import ctypes
import glob
import hashlib
import importlib.util
import os
import re
import shutil
import subprocess
import time
import warnings
from dataclasses import dataclass, fields, replace
from typing import Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple, Union
import numpy as np

from .constraints import Box, ConstraintSpec
from .costs import CostSpec
from .functions import StageFunction
from .models import ModelSpec
from .neural import TinyMLP, networks

_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
# The headers installed with the package, or include/ of the repository when run from a checkout
_DEFAULT_INCLUDE_DIR = os.path.join(_PACKAGE_DIR, "include")
if not os.path.isdir(_DEFAULT_INCLUDE_DIR):
    _DEFAULT_INCLUDE_DIR = os.path.abspath(os.path.join(_PACKAGE_DIR, "..", "..", "include"))


@dataclass
class SolverOptions:
    """Options of MPCSolver.set_options, which also takes them as keywords.

    If a problem converges poorly, tune rho first: try values 10 times larger and smaller, then
    rho_x / rho_u for single entries. A larger rho pulls the plan onto the constraints faster.

    Args:
        sqp_iterations: linearizations of the dynamics and constraints per solve.
        admm_iterations: most ADMM iterations per SQP iteration.
        dt: time step of the horizon in seconds.
        exit_tol, rel_tol: ADMM stops once its residual is below exit_tol + rel_tol * its first value.
            0 for both runs all admm_iterations.
        sqp_tol: SQP stops once ADMM has converged and the plan's largest relative change is at most this
            (0: always run sqp_iterations).
        warm_start: what each solve takes over from the previous one: "full" (the plan and the ADMM
            state, shifted one step), "plan" (the shifted plan; ADMM state from zero) or "off" (every
            solve starts cold).
        initial_guess: the plan a cold start begins from: "zero" (x and u_prev at node 0, zeros
            elsewhere) or "hold_state" (x and u_prev at every node). set_initial_trajectory gives one
            explicitly.
        carry_passive_inputs: linear time-invariant models: keep node 0's passive inputs from the
            previous plan instead of fixing them to u_prev (always on for the inputs the solver adds).
        rho: ADMM penalty of every entry of (x, u), used by set_cost and the Box bounds.
        rho_x, rho_u: the penalty per entry (NX and NU values), instead of rho.
        rho_global, rho_aux: the same for the extra optimization variables (N_GLOBAL and N_AUX values).
        preconditioning: scaling of (x, u) that ADMM works in: "dynamics" (from the discretized
            dynamics at precond_x, precond_u), "off", or "auto" ("dynamics" if the model sets
            use_preconditioning, otherwise "off"). Results are always unscaled.
        precond_x, precond_u: the point "dynamics" is computed at (NX and NU values, default 0).
        scaling: an explicit scaling (NX + NU values), instead of preconditioning.
    """
    sqp_iterations: int = 2
    admm_iterations: int = 200
    dt: float = 0.05
    exit_tol: float = 1e-3
    rel_tol: float = 1e-3
    sqp_tol: float = 0.0
    warm_start: str = "full"
    initial_guess: str = "zero"
    carry_passive_inputs: bool = False
    rho: float = 100.0
    rho_x: Optional[Sequence[float]] = None
    rho_u: Optional[Sequence[float]] = None
    rho_global: Optional[Sequence[float]] = None
    rho_aux: Optional[Sequence[float]] = None
    preconditioning: str = "auto"
    precond_x: Optional[Sequence[float]] = None
    precond_u: Optional[Sequence[float]] = None
    scaling: Optional[Sequence[float]] = None


_WARM_START = {"full": 0, "plan": 1, "off": 2}
_INITIAL_GUESS = {"zero": 0, "hold_state": 1}
_PRECONDITIONING = {"auto": 0, "dynamics": 1, "off": 2}
_BRANCH_SEED = {
    "shift_best": 0,
    "shift_own": 1,
    "hold_state": 2,
    "zero": 3,
    "seed_trajectory": 4,
}


@dataclass
class BranchConfig:
    """One branch of a multi-branch solver (num_branches > 1).

    Args:
        seed: where the branch starts each solve from:
            "shift_best": the previous winner's plan, shifted by one step;
            "shift_own": its own previous plan, shifted by one step;
            "seed_trajectory": the trajectory given by set_branch_seed_trajectory;
            "hold_state": the current state and input, held over the horizon;
            "zero": zeros.
        rho_scale: multiplies the ADMM penalty (SolverOptions.rho) of this branch.
    """
    seed: str = "shift_own"
    rho_scale: float = 1.0


@dataclass
class BranchSelectorOptions:
    """How the winning branch is picked (num_branches > 1): the lowest cost among the feasible branches.
    A branch is feasible if its plan keeps the four max_... bounds, in physical units.

    Args:
        switch_margin: a feasible previous winner is replaced only by a cost lower by this fraction.
        max_prim_rms: RMS ADMM primal residual.
        max_dyn_defect: error of the dynamics over one step.
        max_box_viol: violation of the box bounds.
        max_cons_viol: violation of the nonlinear constraints (obstacles, NonlinearInequality, ...).
        infeasibility_weight: with no feasible branch, the lowest cost + this weight * (sum of the four) wins.
        sqp_grace: stop all branches this many SQP iterations after the previous winner's branch has
            converged (needs sqp_tol > 0), so that a solve takes about as long as with one branch. The others
            go on from there in the next solve. -1: wait for every branch.
    """
    switch_margin: float = 0.02
    max_prim_rms: float = 5e-2
    max_dyn_defect: float = 1e-1
    max_box_viol: float = 1e-2
    max_cons_viol: float = 5e-2
    infeasibility_weight: float = 1e5
    sqp_grace: int = 0


def _stats_dict(st: "_CSolveStats", cpu_ms: float) -> Dict[str, float]:
    return {
        "solve_ms": cpu_ms,
        "solver_ms": float(st.solve_ms),
        "freq_hz": 1000.0 / max(cpu_ms, 1e-6),
        "iters_total": int(st.iters_total),
        "residual": float(st.residual),
        "admm_blocks": int(st.admm_blocks),
        "stages_per_block": int(st.stages_per_block),
        "used_smem_cache": bool(st.used_smem_cache),
        "status": _STATUS[st.status],
        "primal_residual": float(st.primal_residual),
        "dual_residual": float(st.dual_residual),
        "sqp_iters_used": int(st.sqp_iters_used),
        "sqp_step": float(st.sqp_step),
        "best_branch": int(st.best_branch),
    }


def _gpu_array(a, shape: tuple, name: str, written: bool = False) -> Tuple[int, int]:
    """(address, stream) of a dense float32 GPU array of this shape, or with as many values if the shape has one entry."""
    if hasattr(a, "block_until_ready"):  # JAX computes later and does not say in which stream
        a.block_until_ready()
    info = getattr(a, "__cuda_array_interface__", None)
    if info is None:
        raise TypeError(f"{name} must be a GPU array (with __cuda_array_interface__, e.g. a PyTorch tensor on a CUDA "
                        f"device), got {type(a).__name__}; solve and solve_batch take arrays in CPU memory")
    got, strides = tuple(info["shape"]), info.get("strides")
    if info["typestr"] != "<f4":
        raise TypeError(f"{name} must be float32, got type {info['typestr']}")
    if got != shape and not (len(shape) == 1 and int(np.prod(got)) == shape[0]):
        raise ValueError(f"{name}: expected shape {shape}, got {got}")
    dense = tuple(4 * int(np.prod(got[i + 1:])) for i in range(len(got)))
    if strides is not None and any(n > 1 and s != d for n, s, d in zip(got, strides, dense)):
        raise ValueError(f"{name} must be contiguous (rows one after the other), got strides {tuple(strides)}")
    ptr, read_only = info["data"]
    if written and read_only:
        raise ValueError(f"{name} is read-only")
    return ptr, max(info.get("stream") or 0, 0)  # -1: there is no work to wait for


def _choice(table, v, what):
    if v not in table:
        raise ValueError(f"SolverOptions.{what}: expected one of {', '.join(map(repr, table))}, got {v!r}")
    return table[v]


def _tup(v):
    return None if v is None else tuple(float(a) for a in np.asarray(v, dtype=np.float32).reshape(-1))


def _vec(v, n: int, what: str, dim: str, fill: Optional[float] = None) -> Optional[np.ndarray]:
    """v as n float32 values (a scalar is repeated); None gives fill (or None without a fill)."""
    if v is None:
        return None if fill is None else np.full(n, fill, dtype=np.float32)
    a = np.asarray(v, dtype=np.float32).reshape(-1)
    if a.size == 1 and n != 1 and np.isscalar(v):
        a = np.full(n, float(a[0]), dtype=np.float32)
    if a.size != n:
        raise ValueError(f"{what}: expected {dim} = {n} values, got {a.size}")
    return a


class _CSolveStats(ctypes.Structure):
    _fields_ = [
        ("solve_ms", ctypes.c_double),
        ("iters_total", ctypes.c_int),
        ("residual", ctypes.c_float),
        ("admm_blocks", ctypes.c_int),
        ("stages_per_block", ctypes.c_int),
        ("used_smem_cache", ctypes.c_int),
        ("status", ctypes.c_int),
        ("primal_residual", ctypes.c_float),
        ("dual_residual", ctypes.c_float),
        ("sqp_iters_used", ctypes.c_int),
        ("sqp_step", ctypes.c_float),
        ("best_branch", ctypes.c_int),
    ]


class _CBranchMetrics(ctypes.Structure):
    _fields_ = [
        ("cost", ctypes.c_float),
        ("primal_residual", ctypes.c_float),
        ("prim_rms", ctypes.c_float),
        ("dyn_defect", ctypes.c_float),
        ("box_viol", ctypes.c_float),
        ("cons_viol", ctypes.c_float),
        ("feasible", ctypes.c_int),
        ("iters", ctypes.c_int),
    ]


class Plan(NamedTuple):
    """The plan of the last solve, as MPCSolver.plan returns it.

    x: the states at nodes 0..N, shape (N + 1, NX); x[0] is the current state.
    u: the planned inputs, shape (N, NU_CTRL); u[k] leads from x[k] to x[k + 1].
    glob: the variables with one value for the whole horizon, shape (N_GLOBAL,).
    aux: the variables with one value per step, shape (N, N_AUX); aux[k] belongs to x[k + 1].
    """
    x: np.ndarray
    u: np.ndarray
    glob: np.ndarray
    aux: np.ndarray


def _read_functions(specs: list, model: ModelSpec) -> list:
    """specs, after the Python functions in them have been written as C++"""
    for s in specs:
        if isinstance(s, StageFunction):
            s.read_function(model)
    return specs


class _Terms:
    """The constraints or nonlinear costs of a solver, by position or name, as they were last set."""

    def __init__(self, what: str, specs, names: Optional[Sequence[str]], model: ModelSpec):
        self.model = model
        self.what, self.specs, self.names = what, list(specs), list(names) if names else None
        self.chunks: List[np.ndarray] = []  # the packed parameters of each

    def in_order(self, specs, where: str) -> list:
        """A dict of specs as the list in compiled order; a list stays as it is."""
        if isinstance(specs, (list, tuple)) or not isinstance(specs, Mapping):
            return _read_functions(list(specs), self.model)
        if self.names is None or set(specs) != set(self.names):
            raise ValueError(f"{where}: expected the {self.what}s "
                             f"{self.names if self.names else 'as a list, as given to compile_solver'}, got {list(specs)}")
        return _read_functions([specs[n] for n in self.names], self.model)

    def changed(self, name: Union[str, int], values: dict) -> tuple:
        """(position, the spec there with some of its arguments changed)"""
        keys = self.names if isinstance(name, str) else range(len(self.specs))
        if not keys or name not in keys:
            known = f"the names are {self.names}" if self.names else f"it has {len(self.specs)}, without names: give a position"
            raise ValueError(f"update_{self.what}: no {self.what} {name!r} in this solver ({known})")
        i = keys.index(name)
        spec = self.specs[i]
        known = [f.name for f in fields(spec)]
        for arg in values:
            if arg not in known:
                raise ValueError(f"update_{self.what}: {type(spec).__name__} has no argument {arg!r}, only {known}")
        return i, _read_functions([replace(spec, **values).at_nodes(spec.nodes)], self.model)[0]


_STATUS = ("converged", "iteration_limit", "non_finite")  # cuda_mpc::SolveStatus order


class MPCSolver:
    """A compiled solver, returned by compile_solver. NX and NU are the model's numbers of states and inputs.

    Set up:            set_options, set_cost, set_reference
    In the loop:       solve, then plan for the planned states and inputs
    On the GPU:        solve_device, solve_batch_device (PyTorch, JAX, CuPy, Warp, ... arrays), wait,
                       set_reference_device, set_branch_references_device, set_branch_seeds_device, plan_device
    Start over:        reset, set_initial_trajectory
    Change at runtime: update_constraint (moving obstacles, new limits), update_cost, set_model_params (a new mass),
                       update_weights (neural networks), without recompiling
    Per time step:     set_reference_trajectory, set_stage_cost, set_stage_constraint_params,
                       set_stage_constraint_mask
    """

    def __init__(
        self,
        lib: ctypes.CDLL,
        N: int,
        model: ModelSpec,
        constraints: List[ConstraintSpec],
        num_branches: int = 1,
        costs: Optional[List[CostSpec]] = None,
        constraint_names: Optional[Sequence[str]] = None,
        cost_names: Optional[Sequence[str]] = None,
    ):
        self._lib = lib
        self.N = int(N)
        self.num_branches = int(num_branches)
        self.model = model
        self.nx = model.nx
        self.nu = model.eff_nu
        self.nu_ctrl = model.eff_nu_ctrl
        self.n_global = model.n_global
        self.n_aux = model.n_aux
        self.nu_dyn = model.nu_dyn
        self.global_offset = model.global_offset
        self.aux_offset = model.aux_offset
        self.nx_bar = model.nx_bar
        self._constraints = [c.compiled_form() for c in constraints]
        self._costs = list(costs) if costs else []
        self._cons_terms = _Terms("constraint", constraints, constraint_names, model)
        self._cost_terms = _Terms("cost", self._costs, cost_names, model)

        f32p = ctypes.POINTER(ctypes.c_float)
        vp = ctypes.c_void_p

        self._lib.cmpc_last_error.argtypes = []
        self._lib.cmpc_last_error.restype = ctypes.c_char_p
        self._lib.cmpc_num_params.argtypes = []
        self._lib.cmpc_num_params.restype = ctypes.c_int
        self._lib.cmpc_create.argtypes = [ctypes.c_int, ctypes.c_int]
        self._lib.cmpc_create.restype = vp
        self._lib.cmpc_destroy.argtypes = [vp]
        self._lib.cmpc_destroy.restype = None
        self._lib.cmpc_reset.argtypes = [vp]
        self._lib.cmpc_reset.restype = ctypes.c_int

        self._lib.cmpc_set_options.argtypes = [
            vp, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int,
            f32p, ctypes.c_int, f32p, ctypes.c_int, f32p, ctypes.c_int, f32p, ctypes.c_int,
            f32p, ctypes.c_int, f32p, ctypes.c_int, f32p, ctypes.c_int,
        ]
        self._lib.cmpc_set_options.restype = ctypes.c_int
        self._lib.cmpc_num_hidden.argtypes = []
        self._lib.cmpc_num_hidden.restype = ctypes.c_int
        self._lib.cmpc_set_slack_rho.argtypes = [vp, ctypes.c_float]
        self._lib.cmpc_set_slack_rho.restype = ctypes.c_int
        self._lib.cmpc_predicted_traj_full.argtypes = [vp, f32p]
        self._lib.cmpc_predicted_traj_full.restype = ctypes.c_int
        self._lib.cmpc_predicted_global.argtypes = [vp, f32p]
        self._lib.cmpc_predicted_global.restype = ctypes.c_int
        self._lib.cmpc_branch_global.argtypes = [vp, ctypes.c_int, f32p]
        self._lib.cmpc_branch_global.restype = ctypes.c_int
        # Slack/dual inputs the solver appended for constraints that need them (hidden from every array)
        self.n_slack = int(self._lib.cmpc_num_hidden())

        self._lib.cmpc_set_cost_and_bounds.argtypes = [
            vp, f32p, f32p, f32p, f32p, f32p, f32p, f32p, ctypes.c_float, f32p, ctypes.c_int,
        ]
        self._lib.cmpc_set_cost_and_bounds.restype = ctypes.c_int
        self._lib.cmpc_set_cost.argtypes = [
            vp, f32p, f32p, ctypes.c_int, f32p, f32p, ctypes.c_int, f32p, f32p,
        ]
        self._lib.cmpc_set_cost.restype = ctypes.c_int

        self._lib.cmpc_set_constraint_params.argtypes = [vp, f32p, ctypes.c_int]
        self._lib.cmpc_set_constraint_params.restype = ctypes.c_int

        f64p = ctypes.POINTER(ctypes.c_double)
        self._lib.cmpc_num_model_params.argtypes = []
        self._lib.cmpc_num_model_params.restype = ctypes.c_int
        self._lib.cmpc_default_model_params.argtypes = [f64p, ctypes.POINTER(ctypes.c_int)]
        self._lib.cmpc_default_model_params.restype = None
        self._lib.cmpc_set_model_params.argtypes = [vp, f64p]
        self._lib.cmpc_set_model_params.restype = ctypes.c_int

        self._lib.cmpc_set_constant_ref.argtypes = [vp, f32p, ctypes.c_int]
        self._lib.cmpc_set_constant_ref.restype = ctypes.c_int

        self._lib.cmpc_set_traj_ref.argtypes = [vp, f32p]
        self._lib.cmpc_set_traj_ref.restype = ctypes.c_int

        self._lib.cmpc_set_init_traj.argtypes = [vp, f32p]
        self._lib.cmpc_set_init_traj.restype = ctypes.c_int



        self._lib.cmpc_set_stage_constraint_params.argtypes = [vp, f32p, ctypes.c_int]
        self._lib.cmpc_set_stage_constraint_params.restype = ctypes.c_int

        self._lib.cmpc_clear_stage_constraint_params.argtypes = [vp]
        self._lib.cmpc_clear_stage_constraint_params.restype = ctypes.c_int

        self._lib.cmpc_set_stage_constraint_mask.argtypes = [vp, ctypes.POINTER(ctypes.c_uint32)]
        self._lib.cmpc_set_stage_constraint_mask.restype = ctypes.c_int

        self._lib.cmpc_clear_stage_constraint_mask.argtypes = [vp]
        self._lib.cmpc_clear_stage_constraint_mask.restype = ctypes.c_int

        self._lib.cmpc_set_stage_cost.argtypes = [vp, f32p]
        self._lib.cmpc_set_stage_cost.restype = ctypes.c_int

        self._lib.cmpc_clear_stage_cost.argtypes = [vp]
        self._lib.cmpc_clear_stage_cost.restype = ctypes.c_int

        self._lib.cmpc_num_cost_params.argtypes = []
        self._lib.cmpc_num_cost_params.restype = ctypes.c_int

        self._lib.cmpc_set_cost_params.argtypes = [vp, f32p, ctypes.c_int]
        self._lib.cmpc_set_cost_params.restype = ctypes.c_int

        self._lib.cmpc_set_stage_cost_params.argtypes = [vp, f32p, ctypes.c_int]
        self._lib.cmpc_set_stage_cost_params.restype = ctypes.c_int

        self._lib.cmpc_clear_stage_cost_params.argtypes = [vp]
        self._lib.cmpc_clear_stage_cost_params.restype = ctypes.c_int

        self._lib.cmpc_set_stage_cost_mask.argtypes = [vp, ctypes.POINTER(ctypes.c_uint32)]
        self._lib.cmpc_set_stage_cost_mask.restype = ctypes.c_int

        self._lib.cmpc_clear_stage_cost_mask.argtypes = [vp]
        self._lib.cmpc_clear_stage_cost_mask.restype = ctypes.c_int

        self._lib.cmpc_solve.argtypes = [vp, f32p, f32p, ctypes.c_int, f32p, ctypes.POINTER(_CSolveStats)]
        self._lib.cmpc_solve.restype = ctypes.c_int

        self._lib.cmpc_predicted_traj.argtypes = [vp, f32p]
        self._lib.cmpc_predicted_traj.restype = ctypes.c_int

        self._lib.cmpc_set_branch_config.argtypes = [vp, ctypes.c_int, ctypes.c_int, ctypes.c_float]
        self._lib.cmpc_set_branch_config.restype = ctypes.c_int

        self._lib.cmpc_set_branch_selector.argtypes = [
            vp, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int,
        ]
        self._lib.cmpc_set_branch_selector.restype = ctypes.c_int

        self._lib.cmpc_set_branch_seed_traj.argtypes = [vp, ctypes.c_int, f32p]
        self._lib.cmpc_set_branch_seed_traj.restype = ctypes.c_int

        self._lib.cmpc_set_branch_ref_traj.argtypes = [vp, ctypes.c_int, f32p]
        self._lib.cmpc_set_branch_ref_traj.restype = ctypes.c_int

        self._lib.cmpc_clear_branch_refs.argtypes = [vp]
        self._lib.cmpc_clear_branch_refs.restype = ctypes.c_int

        self._lib.cmpc_branch_traj.argtypes = [vp, ctypes.c_int, f32p]
        self._lib.cmpc_branch_traj.restype = ctypes.c_int

        self._lib.cmpc_all_branch_trajs.argtypes = [vp, f32p]
        self._lib.cmpc_all_branch_trajs.restype = ctypes.c_int

        self._lib.cmpc_branch_metrics.argtypes = [vp, ctypes.POINTER(_CBranchMetrics), ctypes.c_int]
        self._lib.cmpc_branch_metrics.restype = ctypes.c_int

        self._lib.cmpc_solve_batch.argtypes = [
            vp, f32p, f32p, ctypes.c_int, f32p, ctypes.POINTER(_CSolveStats),
        ]
        self._lib.cmpc_solve_batch.restype = ctypes.c_int
        self._lib.cmpc_solve_device.argtypes = [vp, vp, vp, vp, vp, ctypes.c_int]
        self._lib.cmpc_solve_device.restype = ctypes.c_int
        self._lib.cmpc_wait.argtypes = [vp, ctypes.POINTER(_CSolveStats)]
        self._lib.cmpc_wait.restype = ctypes.c_int
        self._lib.cmpc_rows_device.argtypes = [vp, ctypes.c_int, vp, vp]
        self._lib.cmpc_rows_device.restype = ctypes.c_int
        self._lib.cmpc_update_weights.argtypes = [vp, ctypes.c_int, vp, ctypes.c_int, vp]
        self._lib.cmpc_update_weights.restype = ctypes.c_int
        self._device_batch = False  # the last solve in GPU memory was a batch

        self._opts = SolverOptions()
        self._branch_sel = BranchSelectorOptions()
        self._branch_cfgs = [BranchConfig("shift_best" if b == 0 else "shift_own") for b in range(self.num_branches)]
        self._front_R = None  # set_cost's R, tiled by set_stage_cost(Q) without R
        self._slack_rho = None
        self._last_stats: Dict[str, float] = {}

        names = model.param_names()
        sizes = (ctypes.c_int * max(1, len(names)))()
        self._model_values = np.empty(int(self._lib.cmpc_num_model_params()), dtype=np.float64)
        self._lib.cmpc_default_model_params(self._model_values.ctypes.data_as(f64p), sizes)
        ends = np.cumsum(sizes[:len(names)], dtype=int)
        self._model_slices = {n: slice(int(e) - size, int(e)) for n, e, size in zip(names, ends, sizes)}

        self._n_params = int(self._lib.cmpc_num_params())
        self._compiled_types = [c.cpp_type(self.model.name, self.nx_bar) for c in self._constraints]
        self._masked = False  # a per-node on/off mask is in effect
        self._n_cost_params = int(self._lib.cmpc_num_cost_params())
        self._compiled_cost_types = [c.cpp_type(self.model.name, self.nx_bar) for c in self._costs]
        self._cost_masked = False
        self._handle = self._lib.cmpc_create(self.N, self.num_branches)
        if not self._handle:
            raise RuntimeError(f"Failed to create CUDA MPCSolver instance: {self._last_error()}")

        self._networks = networks(model, *constraints, *self._costs)
        for net in self._networks:
            if net.weights is not None:
                self.update_weights(net.weights, net)

        if self._constraints:
            self.set_constraint_params(constraints)
            if any(c.nodes is not None for c in self._constraints):
                self.set_stage_constraint_mask(self._initial_mask())

        if self._costs:
            self.set_cost_params(self._costs)
            if any(c.nodes is not None for c in self._costs):
                self.set_stage_cost_mask(self._initial_cost_mask())

    def _last_error(self) -> str:
        msg = self._lib.cmpc_last_error()
        return msg.decode("utf-8", "replace") if msg else "unknown error"

    def _check(self, status: int):
        """Raise the C++ exception message of a failed binding call as a Python RuntimeError."""
        if status != 0:
            raise RuntimeError(self._last_error())

    def __del__(self):
        if getattr(self, "_handle", None):
            self._lib.cmpc_destroy(self._handle)
            self._handle = None

    def reset(self):
        """Forget the previous plan, input and ADMM state: the next solve starts cold, e.g. for a new start state.
        Options, cost, reference and all parameters are kept."""
        self._check(self._lib.cmpc_reset(self._handle))

    def set_options(self, opts: Optional[SolverOptions] = None, **kwargs):
        """Solver options as keywords, e.g. set_options(dt=0.05, rho=10.0). See help(cuda_mpc.SolverOptions)
        for all of them. Options not given stay as they are; set_options(SolverOptions(...)) sets every
        option. A cost from set_cost (with the Box bounds) follows changes of dt, rho and scaling."""
        opts = replace(self._opts if opts is None else opts, **kwargs)
        nx, nu, nc, ng, na = self.nx, self.nu, self.nu_ctrl, self.n_global, self.n_aux

        def arr(v, n, what, dim):
            a = _vec(v, n, f"SolverOptions.{what}", dim)
            return (None, 0) if a is None else (np.ascontiguousarray(a), n)

        def arr_u(v, what, allowed):
            if v is None:
                return (None, 0)
            a = np.asarray(v, dtype=np.float32).reshape(-1)
            if a.size == 1 and np.isscalar(v):
                a = np.full(allowed[0], float(a[0]), dtype=np.float32)
            if a.size not in allowed:
                exp = " or ".join(str(k) for k in dict.fromkeys(allowed))
                raise ValueError(f"SolverOptions.{what}: expected {exp} values, got {a.size}")
            return (np.ascontiguousarray(a), int(a.size))

        vecs = [
            arr(opts.rho_x, nx, "rho_x", "NX"),
            arr_u(opts.rho_u, "rho_u", (nc, nu)),
            arr(opts.rho_global, ng, "rho_global", "N_GLOBAL"),
            arr(opts.rho_aux, na, "rho_aux", "N_AUX"),
            arr(opts.precond_x, nx, "precond_x", "NX"),
            arr_u(opts.precond_u, "precond_u", (nc, self.nu_dyn, nu)),
            arr(opts.scaling, self.nx_bar, "scaling", "NX + NU"),
        ]
        flat = []
        for a, n in vecs:
            flat += [ctypes.POINTER(ctypes.c_float)() if a is None else a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), n]
        self._check(self._lib.cmpc_set_options(
            self._handle, int(opts.sqp_iterations), int(opts.admm_iterations), float(opts.dt),
            float(opts.exit_tol), float(opts.rel_tol), float(opts.sqp_tol),
            _choice(_WARM_START, opts.warm_start, "warm_start"),
            _choice(_INITIAL_GUESS, opts.initial_guess, "initial_guess"),
            int(bool(opts.carry_passive_inputs)), float(opts.rho),
            _choice(_PRECONDITIONING, opts.preconditioning, "preconditioning"), *flat))
        self._opts = opts

    @staticmethod
    def _ptr(a):
        return ctypes.POINTER(ctypes.c_float)() if a is None else np.ascontiguousarray(a).ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    def _u_vec(self, v, what: str, fill: Optional[float] = None) -> Optional[np.ndarray]:
        if v is None:
            return None if fill is None else np.full(self.nu_ctrl, fill, dtype=np.float32)
        a = np.asarray(v, dtype=np.float32).reshape(-1)
        if a.size == 1 and np.isscalar(v):
            a = np.full(self.nu_ctrl, float(a[0]), dtype=np.float32)
        if a.size not in (self.nu_ctrl, self.nu):
            exp = f"NU = {self.nu}" if self.nu_ctrl == self.nu else f"NU_CTRL = {self.nu_ctrl} or NU = {self.nu}"
            raise ValueError(f"{what}: expected {exp} values, got {a.size}")
        return np.ascontiguousarray(a)

    def set_cost(
        self,
        Q: Sequence[float],
        R: Optional[Sequence[float]] = None,
        Q_terminal: Optional[Sequence[float]] = None,
        Wdu: Optional[Sequence[float]] = None,
        Q_global: Optional[Sequence[float]] = None,
        Q_aux: Optional[Sequence[float]] = None,
    ):
        """Diagonal cost weights: Q (NX values) on the state, R (NU_CTRL or NU values, default 0) on the
        inputs, Q_terminal (NX values, default Q) on the last state, Wdu (NU_CTRL or NU values, default 0)
        on the input rate u_k - u_{k-1}, Q_global on the global variables (N_GLOBAL values,
        for the whole horizon) and Q_aux on the auxiliary variables (N_AUX values, for every step).
        Uses SolverOptions.dt, rho and scaling."""
        q = _vec(Q, self.nx, "set_cost: Q", "NX")
        r = self._u_vec(R, "set_cost: R")
        qt = _vec(Q_terminal, self.nx, "set_cost: Q_terminal", "NX")
        w = self._u_vec(Wdu, "set_cost: Wdu")
        qg = _vec(Q_global, self.n_global, "set_cost: Q_global", "N_GLOBAL")
        qa = _vec(Q_aux, self.n_aux, "set_cost: Q_aux", "N_AUX")
        self._check(self._lib.cmpc_set_cost(
            self._handle,
            self._ptr(q),
            self._ptr(r), 0 if r is None else int(r.size),
            self._ptr(qt),
            self._ptr(w), 0 if w is None else int(w.size),
            self._ptr(qg),
            self._ptr(qa),
        ))
        front_r = np.zeros(self.nu, np.float32)
        if r is not None:
            front_r[:r.size] = r
        if qg is not None and self.n_global > 0:
            front_r[self.nu_ctrl:self.nu_ctrl + self.n_global] = qg / float(self.N)
        if qa is not None and self.n_aux > 0:
            front_r[self.nu_dyn:self.nu_dyn + self.n_aux] = qa
        self._front_R = front_r

    def set_slack_rho(self, rho: Optional[float]):
        """rho of the slack/dual inputs the solver added (None: the first input's rho, the default)."""
        self._slack_rho = rho
        if self.n_slack > 0:
            self._check(self._lib.cmpc_set_slack_rho(self._handle, float(rho) if rho is not None else 0.0))

    def last_stats(self) -> Dict[str, float]:
        """Statistics of the last solve (the dict solve returns)."""
        return dict(self._last_stats)

    def set_cost_and_bounds(
        self,
        Q: Sequence[float],
        Q_terminal: Sequence[float],
        x_min: Sequence[float],
        x_max: Sequence[float],
        rho_x: Union[None, float, Sequence[float]] = None,
        rho_u: Union[None, float, Sequence[float]] = None,
        Wdu: Optional[Sequence[float]] = None,
        nominal_dt: float = 0.05,
        custom_E: Optional[Sequence[float]] = None,
        slack_rho: Optional[float] = None,
    ):
        """Low-level stage-vector cost and bounds: Q, Q_terminal, x_min, x_max have NX + NU entries
        (state, then inputs), rho_u / Wdu NU. rho_x / rho_u default to SolverOptions.rho. Slack/dual
        inputs the solver added (n_slack of them) get zero cost, Wdu 0, the bounds their constraint
        needs and rho = slack_rho (default rho_u[0])."""
        self._front_R = None
        if slack_rho is not None:
            self._slack_rho = slack_rho
        self._set_cost_and_bounds_impl(Q, Q_terminal, x_min, x_max,
                                       self._opts.rho if rho_x is None else rho_x,
                                       self._opts.rho if rho_u is None else rho_u,
                                       Wdu, nominal_dt, custom_E, self._slack_rho)

    def _set_cost_and_bounds_impl(self, Q, Q_terminal, x_min, x_max, rho_x, rho_u, Wdu, nominal_dt, custom_E, slack_rho):
        def _pad(arr, n, fill=0.0):
            a = np.asarray(arr, dtype=np.float32).reshape(-1)
            out = np.full(n, fill, dtype=np.float32)
            out[: min(n, len(a))] = a[: min(n, len(a))]
            return np.ascontiguousarray(out)

        nxb, nu = self.nx_bar, self.nu
        q_arr = _pad(Q, nxb, 0.0)
        qt_arr = _pad(Q_terminal, nxb, 0.0)
        xmin_arr = _pad(x_min, nxb, -1e7)
        xmax_arr = _pad(x_max, nxb, 1e7)

        rx = np.full(self.nx, rho_x, dtype=np.float32) if np.isscalar(rho_x) else _pad(rho_x, self.nx, 100.0)
        ru = np.full(nu, rho_u, dtype=np.float32) if np.isscalar(rho_u) else _pad(rho_u, nu, float(np.asarray(rho_u).reshape(-1)[0]))
        if self.n_slack > 0:
            self._check(self._lib.cmpc_set_slack_rho(self._handle, float(slack_rho) if slack_rho is not None else 0.0))
        wdu_arr = np.zeros(nu, dtype=np.float32) if Wdu is None else _pad(Wdu, nu, 0.0)

        if custom_E is not None:
            e_arr = _pad(custom_E, nxb, 1.0)
            e_ptr = e_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            e_len = nxb
        else:
            e_ptr = ctypes.POINTER(ctypes.c_float)()
            e_len = 0

        self._check(self._lib.cmpc_set_cost_and_bounds(
            self._handle,
            q_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            qt_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            xmin_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            xmax_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            rx.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ru.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            wdu_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            float(nominal_dt),
            e_ptr,
            e_len,
        ))

    @property
    def model_params(self) -> Dict[str, Union[float, np.ndarray]]:
        """The current values of the model's parameters (ModelSpec.params_struct) by name."""
        return {n: float(self._model_values[s.start]) if s.stop - s.start == 1 else self._model_values[s].copy()
                for n, s in self._model_slices.items()}

    def set_model_params(self, **values: Union[float, Sequence[float]]):
        """Change parameters of the model, the members of ModelSpec.params_struct, by name and without recompiling:
        set_model_params(m=1.4, cd=0.01). The others stay as they are. An array takes all its values. The next solve
        uses them; a scaling from the dynamics (SolverOptions.preconditioning) follows with the next set_cost."""
        new = self._model_values.copy()
        for name, v in values.items():
            if name not in self._model_slices:
                raise ValueError(f"set_model_params: the model has no parameter {name!r}, only {list(self._model_slices)}")
            s = self._model_slices[name]
            a = np.asarray(v, dtype=np.float64).reshape(-1)
            if a.size != s.stop - s.start:
                raise ValueError(f"set_model_params: {name} has {s.stop - s.start} values, got {a.size}")
            new[s] = a
        self._check(self._lib.cmpc_set_model_params(self._handle, new.ctypes.data_as(ctypes.POINTER(ctypes.c_double))))
        self._model_values = new

    def set_constraint_params(self, constraints: Union[Sequence[ConstraintSpec], Mapping[str, ConstraintSpec]]):
        """New parameters for all constraints (moving obstacles, cone slopes, radii, ...) without recompiling: the same
        constraints as given to compile_solver, with other values. update_constraint changes a single one."""
        # (slack indices are compile-time only, so specs with automatic slacks pack as they are)
        specs = self._cons_terms.in_order(constraints, "set_constraint_params")
        self._upload_constraint_params(self._checked_layout(specs, "set_constraint_params"))
        self._cons_terms.specs = specs

    def update_constraint(self, name: Union[str, int], /, **values):
        """Change some arguments of one constraint without recompiling, by its name in the dict given to compile_solver:
        update_constraint("obstacle", obs_min=..., obs_max=...), or by its position in the list. Its other arguments
        stay as they were last set. Like set_constraint_params, it does not reach per-node parameters
        (set_stage_constraint_params) while those are in effect."""
        i, spec = self._cons_terms.changed(name, values)
        chunks = list(self._cons_terms.chunks)
        chunks[i] = self._checked_constraint(i, spec.as_compiled(self._constraints[i]), "update_constraint", len(chunks[i]))
        self._upload_constraint_params(chunks)
        self._cons_terms.specs[i] = spec

    def _upload_constraint_params(self, chunks: List[np.ndarray]):
        packed = np.ascontiguousarray(np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32), dtype=np.float32)
        ptr = packed.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if len(packed) > 0 else ctypes.POINTER(ctypes.c_float)()
        self._check(self._lib.cmpc_set_constraint_params(self._handle, ptr, len(packed)))
        self._cons_terms.chunks = chunks

    def set_stage_constraint_params(self, per_node):
        """Per-node constraint parameters: N+1 constraint lists, entry k for horizon node k (entry 0, the
        fixed initial node, is unused). Each list has the same constraint types, in the same order, as
        the list the solver was compiled with; only their parameters (obstacles, centers, radii, slopes,
        A/b, C/d, ...) may differ per node. Replaces set_constraint_params' values until
        clear_stage_constraint_params().

        An entry may be None: that constraint is off at that node. The lists also set the per-node on/off
        mask (see set_stage_constraint_mask): constraint c is on at node k unless entry k gives None for
        it or its at_nodes() leaves node k out.

        per_node may also be an (N+1, num_params) array of rows from pack_constraint_params, the fast path
        for updates at every solve. Rows carry parameter values only: the mask stays as it is."""
        if isinstance(per_node, np.ndarray):
            if per_node.shape != (self.N + 1, self._n_params):
                raise ValueError(f"set_stage_constraint_params: packed rows must have shape (N+1, num_params) = "
                                 f"({self.N + 1}, {self._n_params}), got {per_node.shape}")
            self._upload_stage_params(per_node)
            return
        if len(per_node) != self.N + 1:
            raise ValueError(f"set_stage_constraint_params: expected N+1 = {self.N + 1} constraint lists, got {len(per_node)}")
        rows = np.empty((self.N + 1, self._n_params), dtype=np.float32)
        on = self._initial_mask()
        done, packed = {}, {}  # per call: node lists and specs repeated across nodes are checked and packed once
        for k, node in enumerate(per_node):
            if id(node) not in done:
                specs = self._cons_terms.in_order(node, f"set_stage_constraint_params: node {k}")
                off = [c for c, spec in enumerate(specs) if spec is None] if len(specs) == len(self._constraints) else []
                done[id(node)] = (self._checked_row(specs, f"set_stage_constraint_params: node {k}", packed), off)
            rows[k], off = done[id(node)]
            if off:
                on[k, off] = False
        self._upload_stage_params(rows)
        if self._masked or not on.all():
            self.set_stage_constraint_mask(on)

    def pack_constraint_params(self, constraints: Sequence[ConstraintSpec]) -> np.ndarray:
        """One node's constraint parameters as a row for set_stage_constraint_params' fast path: the list
        is checked against the compiled one as there (a None entry packs the compiled values). Pack each
        distinct node once and stack the rows per solve."""
        return self._checked_row(self._cons_terms.in_order(constraints, "pack_constraint_params"), "pack_constraint_params", {})

    def _checked_row(self, specs, where: str, packed: dict) -> np.ndarray:
        """The checked, packed parameters of one node's specs (None entries: the compiled specs').
        packed caches the chunk of each spec object already checked at its position."""
        if len(specs) == len(self._constraints):
            specs = [self._constraints[c] if s is None else s for c, s in enumerate(specs)]
        keys = [(id(s), c) for c, s in enumerate(specs)]
        if all(key in packed for key in keys):
            chunks = [packed[key] for key in keys]
        else:
            chunks = self._checked_layout(specs, where)
            packed.update(zip(keys, chunks))
        return np.concatenate(chunks).astype(np.float32, copy=False) if chunks else np.zeros(0, dtype=np.float32)

    def _upload_stage_params(self, rows):
        packed = np.ascontiguousarray(rows, dtype=np.float32)
        if self._n_params == 0:
            packed = np.zeros(1, dtype=np.float32)
        self._check(self._lib.cmpc_set_stage_constraint_params(
            self._handle, packed.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), self._n_params
        ))

    def _pack(self, c: ConstraintSpec) -> np.ndarray:
        if isinstance(c, Box):
            return c.pack_params(self.nx_bar, self.nx, self.nu_ctrl, self.n_global, self.n_aux)
        return c.pack_params(self.nx_bar)

    def _checked_layout(self, specs, where: str) -> List[np.ndarray]:
        """The packed parameters of specs (one array per constraint, in compiled form), after checking that they are the compiled list's constraints: the
        same number, kinds and order, the same compile-time arguments (indices, rows, obstacles, ...)
        and the same number of parameter values. Only parameter values can change after compiling."""
        specs = self._as_compiled(specs)
        names = lambda cs: [type(c).__name__ for c in cs]
        if len(specs) != len(self._constraints) or any(type(a) is not type(b) for a, b in zip(specs, self._constraints)):
            raise ValueError(f"{where}: constraints {names(specs)} differ from the compiled list {names(self._constraints)}; "
                             "the list's layout is fixed when compiling, only parameter values can change")
        chunks = [self._checked_constraint(i, c, where) for i, c in enumerate(specs)]
        n = sum(len(c) for c in chunks)
        if n != self._n_params:
            raise ValueError(f"{where}: {n} parameter values, the compiled constraint list has {self._n_params} "
                             "(e.g. a matrix or center of another size)")
        return chunks

    def _checked_constraint(self, i: int, c: ConstraintSpec, where: str, size: Optional[int] = None) -> np.ndarray:
        """The packed parameters of c, after checking that it has the type (and number of values) compiled at position i."""
        self._known_network(c, where)
        if c is not self._constraints[i]:
            ta, tb = c.cpp_type(self.model.name, self.nx_bar), self._compiled_types[i]
            if ta != tb:
                raise ValueError(f"{where}: constraint {i} ({type(c).__name__}) has compile-time arguments (indices, rows, "
                                 f"obstacles, ...) other than the compiled one: {ta} vs {tb}")
        chunk = self._pack(c)
        if size is not None and len(chunk) != size:
            raise ValueError(f"{where}: constraint {i} ({type(c).__name__}) has {len(chunk)} parameter values, the compiled "
                             f"one {size} (e.g. a matrix or center of another size)")
        return chunk

    def _as_compiled(self, specs):
        """Specs in the form compile_solver built them (e.g. an AffineSecondOrderCone compiled as a
        SecondOrderCone); None entries are kept."""
        specs = list(specs)
        if len(specs) != len(self._constraints):
            return specs
        return [s if s is None else s.as_compiled(c) for s, c in zip(specs, self._constraints)]

    def _stage_rows(self, x, u, fill: float, name: str, other_u=None) -> np.ndarray:
        """(N+1, NX) state rows with (N+1, NU) input rows (or fill), or (N+1, NX + NU) stage rows."""
        n = self.N + 1
        xa = np.asarray(x, dtype=np.float32)
        if u is None and other_u is None and xa.size != n * self.nx:
            return self._rows(xa, name)
        if xa.size != n * self.nx:
            raise ValueError(f"{name}: expected state rows of shape (N+1, NX) = ({n}, {self.nx}), got shape {xa.shape}")
        if u is None:
            ua = np.full((n, self.nu), fill, dtype=np.float32)
        else:
            ua_raw = np.asarray(u, dtype=np.float32)
            if ua_raw.size == n * self.nu:
                ua = ua_raw.reshape(n, self.nu)
            elif ua_raw.size == n * self.nu_ctrl:
                ua = np.full((n, self.nu), fill, dtype=np.float32)
                ua[:, :self.nu_ctrl] = ua_raw.reshape(n, self.nu_ctrl)
            else:
                raise ValueError(f"{name}: expected input rows of shape (N+1, NU) = ({n}, {self.nu}), got shape {ua_raw.shape}")
        return np.ascontiguousarray(np.hstack([xa.reshape(n, self.nx), ua]))

    def _rows(self, arr, name: str) -> np.ndarray:
        a = np.asarray(arr, dtype=np.float32)
        if a.size != (self.N + 1) * self.nx_bar:
            raise ValueError(f"{name}: expected (N+1, {self.nx_bar}) values (rows of NX + NU), got shape {a.shape}")
        return np.ascontiguousarray(a.reshape(self.N + 1, self.nx_bar))

    def clear_stage_constraint_params(self):
        """Return to set_constraint_params' values at every node."""
        self._check(self._lib.cmpc_clear_stage_constraint_params(self._handle))

    @property
    def num_constraints(self) -> int:
        """Number of constraints a per-node on/off mask switches (the compiled list's length)."""
        return len(self._constraints)

    def _initial_mask(self) -> np.ndarray:
        """(N+1, num_constraints) on/off table from the specs' at_nodes() restrictions."""
        on = np.ones((self.N + 1, len(self._constraints)), dtype=bool)
        for c, spec in enumerate(self._constraints):
            if spec.nodes is not None:
                bad = [k for k in spec.nodes if not 0 <= k <= self.N]
                if bad:
                    raise ValueError(f"{type(spec).__name__}.at_nodes: nodes {bad} outside 0..N = 0..{self.N}")
                on[:, c] = False
                on[spec.nodes, c] = True
        return on

    def set_stage_constraint_mask(self, mask):
        """Per-node constraint on/off switch. mask is either a bool array of shape (N+1, num_constraints),
        mask[k, c] = constraint c (the c-th entry of the compiled list) on at node k, or an integer array
        of N+1 bitmasks (bit c = constraint c). Row 0, the fixed initial node, is unused.

        A constraint that is off at a node costs nothing there: it is neither linearized nor projected,
        and its consensus copies and pairs drop out of that node's update. The first call re-captures the
        solver graph with the masked kernel; later calls only upload the mask, so it can change between
        solves at no re-capture cost. Without a mask the solver runs its default (unmasked) kernel."""
        m = np.asarray(mask)
        nc = len(self._constraints)
        if m.dtype == bool:
            if m.shape != (self.N + 1, nc):
                raise ValueError(f"set_stage_constraint_mask: bool mask must have shape (N+1, num_constraints) = "
                                 f"({self.N + 1}, {nc}), got {m.shape}")
            bits = (m.astype(np.uint64) << np.arange(nc, dtype=np.uint64)).sum(axis=1)
        else:
            if m.shape != (self.N + 1,):
                raise ValueError(f"set_stage_constraint_mask: integer mask must have N+1 = {self.N + 1} entries, got shape {m.shape}")
            if not np.issubdtype(m.dtype, np.integer):
                raise ValueError("set_stage_constraint_mask: mask must be a bool table or integer bitmasks")
            bits = m.astype(np.int64)
            if (bits < 0).any() and not (bits == -1).all():
                raise ValueError("set_stage_constraint_mask: negative bitmask entries")
        packed = np.ascontiguousarray(np.asarray(bits).astype(np.uint64) & np.uint64(0xFFFFFFFF), dtype=np.uint32)
        self._check(self._lib.cmpc_set_stage_constraint_mask(
            self._handle, packed.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
        ))
        self._masked = True

    def clear_stage_constraint_mask(self):
        """Every constraint on at every node again (back to the default, unmasked kernel)."""
        self._check(self._lib.cmpc_clear_stage_constraint_mask(self._handle))
        self._masked = False

    def set_reference(
        self,
        x_ref: Sequence[float],
        u_ref: Optional[Sequence[float]] = None,
        global_ref: Optional[Sequence[float]] = None,
        aux_ref: Optional[Sequence[float]] = None,
    ):
        """Constant reference: x_ref (NX values), u_ref (NU_CTRL or NU values, default 0), plus optional
        global_ref (N_GLOBAL) and aux_ref (N_AUX). An x_ref of NX + NU values (with no other args) is a
        whole stage vector."""
        x = np.asarray(x_ref, dtype=np.float32).reshape(-1)
        if u_ref is None and global_ref is None and aux_ref is None and x.size > self.nx:
            arr = x
        else:
            arr = np.zeros(self.nx_bar, dtype=np.float32)
            arr[:self.nx] = _vec(x, self.nx, "set_reference: x_ref", "NX")
            if u_ref is not None:
                u = self._u_vec(u_ref, "set_reference: u_ref")
                arr[self.nx:self.nx + u.size] = u
            if global_ref is not None:
                arr[self.global_offset:self.global_offset + self.n_global] = _vec(
                    global_ref, self.n_global, "set_reference: global_ref", "N_GLOBAL"
                )
            if aux_ref is not None:
                arr[self.aux_offset:self.aux_offset + self.n_aux] = _vec(
                    aux_ref, self.n_aux, "set_reference: aux_ref", "N_AUX"
                )
        arr = np.ascontiguousarray(arr)
        self._check(self._lib.cmpc_set_constant_ref(
            self._handle, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), len(arr)
        ))

    def set_reference_trajectory(self, x_ref: np.ndarray, u_ref: Optional[np.ndarray] = None):
        """Per-node reference: x_ref of shape (N+1, NX) and u_ref of shape (N+1, NU) (default 0), row k
        = horizon node k (whose input is u_{k-1}); or stage-vector rows (N+1, NX + NU) with no u_ref."""
        arr = self._stage_rows(x_ref, u_ref, 0.0, "set_reference_trajectory")
        self._check(self._lib.cmpc_set_traj_ref(self._handle, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))))

    def set_trajectory_reference(self, ref_traj: np.ndarray):
        """Deprecated: the older name of set_reference_trajectory."""
        warnings.warn("set_trajectory_reference is deprecated, use set_reference_trajectory", DeprecationWarning, stacklevel=2)
        self.set_reference_trajectory(ref_traj)

    def set_stage_cost(self, Q: np.ndarray, R: Optional[np.ndarray] = None):
        """Per-node weights: Q of shape (N+1, NX) and R of shape (N+1, NU) (default: set_cost's R at
        every node), row k = horizon node k (row 0 is the fixed initial node and is ignored, row N is
        the terminal weight); or stage-vector rows (N+1, NX + NU) with no R. They replace set_cost's
        weights until clear_stage_cost()."""
        if R is None and np.asarray(Q).size == (self.N + 1) * self.nx and self._front_R is not None:
            R = np.tile(self._front_R, (self.N + 1, 1))
        q = self._stage_rows(Q, R, 0.0, "set_stage_cost")
        self._check(self._lib.cmpc_set_stage_cost(self._handle, q.ctypes.data_as(ctypes.POINTER(ctypes.c_float))))

    def clear_stage_cost(self):
        """Return to the weights of set_cost at every node."""
        self._check(self._lib.cmpc_clear_stage_cost(self._handle))

    @property
    def num_nonlinear_costs(self) -> int:
        """Number of compiled nonlinear cost terms (switched by set_stage_cost_mask)."""
        return len(self._costs)

    def _checked_cost_layout(self, specs, where: str) -> List[np.ndarray]:
        specs = [specs] if isinstance(specs, CostSpec) else list(specs)
        names = lambda cs: [type(c).__name__ for c in cs]
        if len(specs) != len(self._costs) or any(type(a) is not type(b) for a, b in zip(specs, self._costs)):
            raise ValueError(f"{where}: costs {names(specs)} differ from the compiled list {names(self._costs)}; "
                             "the list's layout is fixed when compiling, only parameter/weight values can change")
        chunks = [self._checked_cost(i, c, where) for i, c in enumerate(specs)]
        n = sum(len(c) for c in chunks)
        if n != self._n_cost_params:
            raise ValueError(f"{where}: {n} parameter values, the compiled cost list has {self._n_cost_params}")
        return chunks

    def _checked_cost(self, i: int, c: CostSpec, where: str) -> np.ndarray:
        """The packed parameters of c, after checking that it has the type compiled at position i."""
        self._known_network(c, where)
        ta, tb = None if c is self._costs[i] else c.cpp_type(self.model.name, self.nx_bar), self._compiled_cost_types[i]
        if ta not in (None, tb):
            raise ValueError(f"{where}: cost {i} ({type(c).__name__}) has compile-time arguments "
                             f"other than the compiled one: {ta} vs {tb}")
        return c.pack_params(self.nx_bar)

    def _checked_cost_row(self, specs, where: str, packed: dict) -> np.ndarray:
        if len(specs) == len(self._costs):
            specs = [self._costs[c] if s is None else s for c, s in enumerate(specs)]
        keys = [(id(s), c) for c, s in enumerate(specs)]
        if all(key in packed for key in keys):
            chunks = [packed[key] for key in keys]
        else:
            chunks = self._checked_cost_layout(specs, where)
            packed.update(zip(keys, chunks))
        return np.concatenate(chunks).astype(np.float32, copy=False) if chunks else np.zeros(0, dtype=np.float32)

    def _upload_stage_cost_params(self, rows):
        packed = np.ascontiguousarray(rows, dtype=np.float32)
        if self._n_cost_params == 0:
            packed = np.zeros(1, dtype=np.float32)
        self._check(self._lib.cmpc_set_stage_cost_params(
            self._handle, packed.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), self._n_cost_params
        ))

    def _initial_cost_mask(self) -> np.ndarray:
        on = np.ones((self.N + 1, len(self._costs)), dtype=bool)
        for c, spec in enumerate(self._costs):
            if spec.nodes is not None:
                bad = [k for k in spec.nodes if not 0 <= k <= self.N]
                if bad:
                    raise ValueError(f"{type(spec).__name__}.at_nodes: nodes {bad} outside 0..N = 0..{self.N}")
                on[:, c] = False
                on[spec.nodes, c] = True
        return on

    def set_cost_params(self, costs: Union[CostSpec, Sequence[CostSpec], Mapping[str, CostSpec]]):
        """New parameters and weights for all nonlinear costs, without recompiling: the same costs as given to
        compile_solver, with other values. update_cost changes a single one."""
        specs = self._cost_terms.in_order([costs] if isinstance(costs, CostSpec) else costs, "set_cost_params")
        self._upload_cost_params(self._checked_cost_layout(specs, "set_cost_params"))
        self._cost_terms.specs = specs

    def update_cost(self, name: Union[str, int], /, **values):
        """Change some arguments of one nonlinear cost without recompiling, by its name in the dict given to
        compile_solver: update_cost("goal", params=[x, y]), or by its position in the list. Its other arguments stay as
        they were last set. Like set_cost_params, it does not reach per-node parameters (set_stage_cost_params) while
        those are in effect. The weights of the quadratic cost are changed with set_cost."""
        i, spec = self._cost_terms.changed(name, values)
        chunks = list(self._cost_terms.chunks)
        chunks[i] = self._checked_cost(i, spec, "update_cost")
        self._upload_cost_params(chunks)
        self._cost_terms.specs[i] = spec

    def _upload_cost_params(self, chunks: List[np.ndarray]):
        packed = np.ascontiguousarray(np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32), dtype=np.float32)
        ptr = packed.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if len(packed) > 0 else ctypes.POINTER(ctypes.c_float)()
        self._check(self._lib.cmpc_set_cost_params(self._handle, ptr, len(packed)))
        self._cost_terms.chunks = chunks

    def pack_cost_params(self, costs: Union[CostSpec, Sequence[CostSpec]]) -> np.ndarray:
        """Pack one node's nonlinear cost parameters into a row for set_stage_cost_params' fast path."""
        specs = self._cost_terms.in_order([costs] if isinstance(costs, CostSpec) else costs, "pack_cost_params")
        return self._checked_cost_row(specs, "pack_cost_params", {})

    def set_stage_cost_params(self, per_node):
        """Per-node nonlinear cost parameters: N+1 cost lists (entry k for horizon node k; entry 0 is
        unused), or an (N+1, n_cost_params) array of rows from pack_cost_params. A None entry in a node's
        list disables that nonlinear cost at that node."""
        if isinstance(per_node, np.ndarray):
            if per_node.shape != (self.N + 1, self._n_cost_params):
                raise ValueError(f"set_stage_cost_params: packed rows must have shape (N+1, n_cost_params) = "
                                 f"({self.N + 1}, {self._n_cost_params}), got {per_node.shape}")
            self._upload_stage_cost_params(per_node)
            return
        if len(per_node) != self.N + 1:
            raise ValueError(f"set_stage_cost_params: expected N+1 = {self.N + 1} cost lists, got {len(per_node)}")
        rows = np.empty((self.N + 1, self._n_cost_params), dtype=np.float32)
        on = self._initial_cost_mask()
        done, packed = {}, {}
        for k, node in enumerate(per_node):
            key = id(node)
            if key not in done:
                specs = ([node] if node is None or isinstance(node, CostSpec)
                         else self._cost_terms.in_order(node, f"set_stage_cost_params: node {k}"))
                off = [c for c, spec in enumerate(specs) if spec is None] if len(specs) == len(self._costs) else []
                done[key] = (self._checked_cost_row(specs, f"set_stage_cost_params: node {k}", packed), off)
            rows[k], off = done[key]
            if off:
                on[k, off] = False
        self._upload_stage_cost_params(rows)
        if self._cost_masked or not on.all():
            self.set_stage_cost_mask(on)

    def clear_stage_cost_params(self):
        """Return to set_cost_params' shared values at every node."""
        self._check(self._lib.cmpc_clear_stage_cost_params(self._handle))

    def set_stage_cost_mask(self, mask):
        """Per-node nonlinear cost on/off switch. mask is either a bool array of shape
        (N+1, num_nonlinear_costs) or an integer array of N+1 bitmasks (bit c = cost c)."""
        m = np.asarray(mask)
        nc = len(self._costs)
        if m.dtype == bool:
            if m.shape != (self.N + 1, nc):
                raise ValueError(f"set_stage_cost_mask: bool mask must have shape (N+1, num_nonlinear_costs) = "
                                 f"({self.N + 1}, {nc}), got {m.shape}")
            bits = (m.astype(np.uint64) << np.arange(nc, dtype=np.uint64)).sum(axis=1)
        else:
            if m.shape != (self.N + 1,):
                raise ValueError(f"set_stage_cost_mask: integer mask must have N+1 = {self.N + 1} entries, got shape {m.shape}")
            if not np.issubdtype(m.dtype, np.integer):
                raise ValueError("set_stage_cost_mask: mask must be a bool table or integer bitmasks")
            bits = m.astype(np.int64)
            if (bits < 0).any() and not (bits == -1).all():
                raise ValueError("set_stage_cost_mask: negative bitmask entries")
        packed = np.ascontiguousarray(np.asarray(bits).astype(np.uint64) & np.uint64(0xFFFFFFFF), dtype=np.uint32)
        self._check(self._lib.cmpc_set_stage_cost_mask(
            self._handle, packed.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
        ))
        self._cost_masked = True

    def clear_stage_cost_mask(self):
        """Enable every nonlinear cost at every node 1..N again."""
        self._check(self._lib.cmpc_clear_stage_cost_mask(self._handle))
        self._cost_masked = False

    def set_initial_trajectory(self, init_traj: np.ndarray):
        """The plan the next solve starts from: (N+1, NX + NU) stage rows, used as given (row k at node
        k, no shift). Node 0 gets x_curr and u_prev of that solve."""
        arr = self._rows(init_traj, "set_initial_trajectory")
        self._check(self._lib.cmpc_set_init_traj(self._handle, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))))

    def solve(self, x_curr: Sequence[float], u_prev: Optional[Sequence[float]] = None) -> Tuple[np.ndarray, Dict[str, float]]:
        """Solve for the current state. Call it once per control step: each solve starts from the
        previous plan, shifted by one step (see SolverOptions.warm_start).

        Args:
            x_curr: the current (measured) state, NX values.
            u_prev: the input applied before this step, NU values. Leave it out if that was the input the last solve
                returned (zeros at the first solve and after reset). If you changed that input, e.g. clipped it, give it.

        Returns:
            (u, stats): the input to apply now, and a dict with
            status: "converged", "iteration_limit" (ADMM used all its iterations; the input is often still
                good) or "non_finite" (NaN or Inf: u is u_prev and the solver was reset).
            solve_ms, freq_hz: wall-clock time of this call and the rate it allows.
            iters_total, sqp_iters_used: ADMM iterations in total, and SQP iterations.
            primal_residual, dual_residual: ADMM residuals at the end; residual is what the tolerances
                are compared with.
            sqp_step: last change of the plan (only with sqp_tol > 0).
            solver_ms, admm_blocks, stages_per_block, used_smem_cache: details of the GPU run.
        """
        x_arr = np.ascontiguousarray(np.asarray(x_curr, dtype=np.float32).reshape(self.nx))
        u_arr = None if u_prev is None else np.ascontiguousarray(np.asarray(u_prev, dtype=np.float32).reshape(-1))
        u_out = np.empty(self.nu_ctrl, dtype=np.float32)
        st = _CSolveStats()

        t0 = time.perf_counter()
        self._check(self._lib.cmpc_solve(
            self._handle,
            x_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            None if u_arr is None else u_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            0 if u_arr is None else len(u_arr),
            u_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(st),
        ))
        cpu_ms = (time.perf_counter() - t0) * 1000.0
        self._last_stats = stats = _stats_dict(st, cpu_ms)
        return u_out, stats

    def set_branch_config(
        self,
        branch: int,
        config: Optional[BranchConfig] = None,
        *,
        seed: Optional[str] = None,
        rho_scale: Optional[float] = None,
    ):
        """Set where a branch starts from and its penalty: a BranchConfig, or its fields as keywords (a field not
        given stays as it is)."""
        cfg = config if config is not None else self._branch_cfgs[branch] if 0 <= branch < self.num_branches else BranchConfig()
        if seed is not None:
            cfg = replace(cfg, seed=seed)
        if rho_scale is not None:
            cfg = replace(cfg, rho_scale=float(rho_scale))
        if cfg.seed not in _BRANCH_SEED:
            raise ValueError(f"BranchConfig.seed: expected one of {', '.join(map(repr, _BRANCH_SEED))}, got {cfg.seed!r}")
        self._check(self._lib.cmpc_set_branch_config(
            self._handle, int(branch), _BRANCH_SEED[cfg.seed], ctypes.c_float(float(cfg.rho_scale))
        ))
        self._branch_cfgs[branch] = cfg

    def set_branch_configs(self, configs: Sequence[BranchConfig]):
        """Set the BranchConfig of every branch. Default: "shift_best" for branch 0, "shift_own" for the others."""
        if len(configs) != self.num_branches:
            raise ValueError(f"set_branch_configs: expected {self.num_branches} configs, got {len(configs)}")
        for b, cfg in enumerate(configs):
            self.set_branch_config(b, cfg)

    def set_branch_selector(self, opts: Optional[BranchSelectorOptions] = None, **kwargs):
        """Set how the winner is picked: BranchSelectorOptions, or its fields as keywords."""
        cur = opts if opts is not None else self._branch_sel
        if kwargs:
            cur = replace(cur, **kwargs)
        self._branch_sel = cur
        self._check(self._lib.cmpc_set_branch_selector(
            self._handle,
            ctypes.c_float(cur.switch_margin),
            ctypes.c_float(cur.max_prim_rms),
            ctypes.c_float(cur.max_dyn_defect),
            ctypes.c_float(cur.max_box_viol),
            ctypes.c_float(cur.max_cons_viol),
            ctypes.c_float(cur.infeasibility_weight),
            ctypes.c_int(int(cur.sqp_grace)),
        ))

    def set_branch_seed_trajectory(self, branch: int, x_traj: np.ndarray, u_traj: Optional[np.ndarray] = None):
        """Give a branch a plan to start from: states (N+1, NX) and inputs (N+1, NU, default 0), or rows of
        NX + NU. A "seed_trajectory" branch starts every solve from it (call this again to change it); any
        other branch starts only the next solve from it. It is a guess, not a reference: it adds no cost."""
        arr = self._stage_rows(x_traj, u_traj, 0.0, "set_branch_seed_trajectory")
        self._check(self._lib.cmpc_set_branch_seed_traj(
            self._handle, int(branch), arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        ))

    def set_branch_reference(
        self,
        branch: int,
        x_ref: np.ndarray,
        u_ref: Optional[np.ndarray] = None,
        global_ref: Optional[Sequence[float]] = None,
        aux_ref: Optional[Sequence[float]] = None,
    ):
        """Give a branch a reference of its own (constant or a trajectory) to lead it another way. The
        winner is still picked by the cost against the shared reference."""
        arr_in = np.asarray(x_ref, dtype=np.float32)
        if arr_in.ndim == 1 and arr_in.size in (self.nx, self.nx_bar):
            if u_ref is None and global_ref is None and aux_ref is None and arr_in.size == self.nx_bar:
                row = arr_in
            else:
                row = np.zeros(self.nx_bar, dtype=np.float32)
                row[:self.nx] = _vec(arr_in, self.nx, "set_branch_reference: x_ref", "NX")
                if u_ref is not None:
                    u = self._u_vec(u_ref, "set_branch_reference: u_ref")
                    row[self.nx:self.nx + u.size] = u
                if global_ref is not None:
                    row[self.global_offset:self.global_offset + self.n_global] = _vec(
                        global_ref, self.n_global, "set_branch_reference: global_ref", "N_GLOBAL"
                    )
                if aux_ref is not None:
                    row[self.aux_offset:self.aux_offset + self.n_aux] = _vec(
                        aux_ref, self.n_aux, "set_branch_reference: aux_ref", "N_AUX"
                    )
            arr = np.ascontiguousarray(np.tile(row, (self.N + 1, 1)), dtype=np.float32)
        else:
            arr = self._stage_rows(x_ref, u_ref, 0.0, "set_branch_reference")
            if global_ref is not None:
                arr[:, self.global_offset:self.global_offset + self.n_global] = _vec(
                    global_ref, self.n_global, "set_branch_reference: global_ref", "N_GLOBAL"
                )
            if aux_ref is not None:
                arr[:, self.aux_offset:self.aux_offset + self.n_aux] = _vec(
                    aux_ref, self.n_aux, "set_branch_reference: aux_ref", "N_AUX"
                )
        self._check(self._lib.cmpc_set_branch_ref_traj(
            self._handle, int(branch), arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        ))

    def clear_branch_references(self):
        """Put all branches back on the shared reference."""
        self._check(self._lib.cmpc_clear_branch_refs(self._handle))

    def branch_trajectory(self, branch: int) -> np.ndarray:
        """Plan of one branch, shape (N + 1, NX + NU)."""
        out = np.empty((self.N + 1, self.nx_bar), dtype=np.float32)
        self._check(self._lib.cmpc_branch_traj(
            self._handle, int(branch), out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        ))
        return out

    def all_branch_trajectories(self) -> np.ndarray:
        """Plans of all K branches, shape (K, N + 1, NX + NU)."""
        out = np.empty((self.num_branches, self.N + 1, self.nx_bar), dtype=np.float32)
        self._check(self._lib.cmpc_all_branch_trajs(
            self._handle, out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        ))
        return out

    def branch_metrics(self) -> List[Dict[str, float]]:
        """Score of every branch in the last solve(): cost, feasible, the measures BranchSelectorOptions
        bounds, and ADMM iterations (iters). Empty with num_branches = 1."""
        if self.num_branches <= 1:
            return []
        buf = (_CBranchMetrics * self.num_branches)()
        self._check(self._lib.cmpc_branch_metrics(self._handle, buf, self.num_branches))
        return [
            {
                "cost": float(buf[b].cost),
                "primal_residual": float(buf[b].primal_residual),
                "prim_rms": float(buf[b].prim_rms),
                "dyn_defect": float(buf[b].dyn_defect),
                "box_viol": float(buf[b].box_viol),
                "cons_viol": float(buf[b].cons_viol),
                "feasible": bool(buf[b].feasible),
                "iters": int(buf[b].iters),
            }
            for b in range(self.num_branches)
        ]

    def solve_batch(
        self,
        x_batch: np.ndarray,
        u_prev_batch: np.ndarray,
    ) -> Tuple[np.ndarray, List[Dict[str, float]]]:
        """Solve K = num_branches independent problems at once: the same model, cost and constraints from K
        states. No winner is picked, and each branch warm-starts from its own last plan.

        Args:
            x_batch: current states, shape (K, NX).
            u_prev_batch: inputs applied last, shape (K, NU) or (K, NU_CTRL).

        Returns:
            (u_batch, stats): inputs to apply, shape (K, NU_CTRL), and a list of K stats dicts as from solve().
        """
        xb = np.ascontiguousarray(np.asarray(x_batch, dtype=np.float32).reshape(self.num_branches, self.nx))
        ub = np.ascontiguousarray(np.asarray(u_prev_batch, dtype=np.float32))
        if ub.ndim != 2 or ub.shape[0] != self.num_branches or ub.shape[1] not in (self.nu, self.nu_ctrl):
            raise ValueError(
                f"solve_batch: u_prev_batch must have shape ({self.num_branches}, {self.nu}) or "
                f"({self.num_branches}, {self.nu_ctrl}), got {ub.shape}"
            )
        u_out = np.empty((self.num_branches, self.nu_ctrl), dtype=np.float32)
        st_arr = (_CSolveStats * self.num_branches)()
        t0 = time.perf_counter()
        self._check(self._lib.cmpc_solve_batch(
            self._handle,
            xb.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ub.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(ub.size),
            u_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            st_arr,
        ))
        cpu_ms = (time.perf_counter() - t0) * 1000.0
        stats_list = [_stats_dict(st, cpu_ms) for st in st_arr]
        self._last_stats = stats_list[0]
        return u_out, stats_list

    def solve_device(self, x_curr, u_prev=None, *, out, stream: Optional[int] = None):
        """solve with GPU arrays, for a simulation or a policy on the same GPU: nothing is copied to the CPU and the
        call does not wait for the result.

            u = torch.zeros(nu, device="cuda")                     # or a CuPy, Warp, ... array
            solver.solve_device(x, out=u)                          # u: the input to apply now
            x = simulate(x, u)                                     # may follow at once: the GPU keeps the order

        Args:
            x_curr: the current state, NX values. Any float32 GPU array with __cuda_array_interface__ will do
                (PyTorch, CuPy, JAX, Warp, Numba).
            u_prev: the input applied before this step, NU_CTRL values. Default: what the last solve returned.
            out: the array that the input to apply is written to, NU_CTRL values; may be u_prev.
            stream: the CUDA stream (a number) your arrays are used in, if it is not the default one, e.g.
                torch.cuda.current_stream().cuda_stream. The solve runs after the work already in it, and work that
                is added later runs after the solve.

        Returns out. wait() gives the statistics. If a result is not finite, out is u_prev and the next solve starts
        cold, as with solve."""
        self._solve_device("solve_device", x_curr, u_prev, out, stream, ())
        return out

    def solve_batch_device(self, x_batch, u_prev_batch, *, out, stream: Optional[int] = None):
        """solve_batch with GPU arrays: K = num_branches states of shape (K, NX), the last inputs and out of shape
        (K, NU_CTRL). See solve_device."""
        if u_prev_batch is None:
            raise ValueError("solve_batch_device: u_prev_batch is needed")
        self._solve_device("solve_batch_device", x_batch, u_prev_batch, out, stream, (self.num_branches,))
        return out

    def _solve_device(self, name, x, u_prev, out, stream, batch: tuple):
        x_ptr, x_stream = _gpu_array(x, batch + (self.nx,), f"{name}: x")
        u_ptr, _ = (None, None) if u_prev is None else _gpu_array(u_prev, batch + (self.nu_ctrl,), f"{name}: u_prev")
        out_ptr, _ = _gpu_array(out, batch + (self.nu_ctrl,), f"{name}: out", written=True)
        self._check(self._lib.cmpc_solve_device(self._handle, x_ptr, u_ptr, out_ptr,
                                                x_stream if stream is None else int(stream), len(batch)))
        self._device_batch = len(batch) > 0

    def set_reference_device(self, ref, *, stream: Optional[int] = None):
        """set_reference_trajectory with a GPU array: N + 1 rows of NX + NU values. Row k is the target of the state at time
        step k and of the input that led to it, as in the plan. See solve_device for arrays and streams.

            solver.set_reference_device(goal.expand(solver.N + 1, -1).contiguous())      # one goal for all steps
        """
        self._rows_device(0, ref, (self.N + 1, self.nx_bar), "set_reference_device: ref", stream)

    def set_branch_references_device(self, refs, *, stream: Optional[int] = None):
        """A reference for every branch from a GPU array of shape (K, N + 1, NX + NU), e.g. the goals of K problems of
        solve_batch_device."""
        self._rows_device(1, refs, (self.num_branches, self.N + 1, self.nx_bar), "set_branch_references_device: refs", stream)

    def set_branch_seeds_device(self, plans, *, stream: Optional[int] = None):
        """A plan to start from for every branch from a GPU array of shape (K, N + 1, NX + NU), e.g. K proposals of a
        diffusion policy: states and inputs, see set_branch_seed_trajectory."""
        self._rows_device(2, plans, (self.num_branches, self.N + 1, self.nx_bar), "set_branch_seeds_device: plans", stream)

    def plan_device(self, out, *, stream: Optional[int] = None):
        """Write the plan of the last solve to a GPU array of shape (N + 1, NX + NU), like predicted_trajectory, or the plans of
        all branches to one of shape (K, N + 1, NX + NU), like all_branch_trajectories. Returns out."""
        every = len((getattr(out, "__cuda_array_interface__", None) or {"shape": ()})["shape"]) == 3
        self._rows_device(4 if every else 3, out, (self.num_branches,) * every + (self.N + 1, self.nx_bar), "plan_device: out", stream)
        return out

    def _rows_device(self, what: int, a, shape: tuple, name: str, stream: Optional[int]):
        ptr, own_stream = _gpu_array(a, shape, name, written=what >= 3)
        self._check(self._lib.cmpc_rows_device(self._handle, what, ptr, own_stream if stream is None else int(stream)))

    def update_weights(self, weights, net: Optional[TinyMLP] = None, *, stream: Optional[int] = None):
        """New weights for a neural network in this solver (NeuralCost, NeuralInequality, NeuralDynamics), for the solves that
        follow. Nothing is compiled again.

        Args:
            weights: net.num_weights values in the order described in help(cuda_mpc.TinyMLP): a GPU array, which is not copied
                to the CPU, or an array in CPU memory. Or a PyTorch module of the same layout.
            net: the TinyMLP, needed if the solver has several.
            stream: as in solve_device, for a GPU array.
        """
        if net is None and len(self._networks) != 1:
            raise ValueError(f"update_weights: the solver has {len(self._networks)} networks, say which one (net=...)")
        i = 0 if net is None else next((i for i, n in enumerate(self._networks) if n is net), None)
        if i is None:
            raise ValueError("update_weights: net is not one of the networks this solver was compiled with")
        net = self._networks[i]
        if hasattr(weights, "parameters"):
            import torch
            weights = torch.cat([p.detach().reshape(-1) for p in weights.parameters()])
        on_gpu = not isinstance(weights, np.ndarray) and hasattr(weights, "__cuda_array_interface__") \
            and getattr(getattr(weights, "device", None), "type", "cuda") == "cuda"
        if on_gpu:
            ptr, own_stream = _gpu_array(weights, (net.num_weights,), "update_weights: weights")
        else:
            values = net._flat(weights)
            ptr, own_stream = values.ctypes.data, 0
        self._check(self._lib.cmpc_update_weights(self._handle, i, ptr, on_gpu, own_stream if stream is None else int(stream)))

    def _known_network(self, spec, where: str):
        """The network of a spec is part of the solver: other weights go through update_weights"""
        net = getattr(spec, "net", None)
        if net is not None and not any(net is n for n in self._networks):
            raise ValueError(f"{where}: a network cannot be exchanged, give its weights to update_weights")

    def wait(self) -> Union[Dict[str, float], List[Dict[str, float]]]:
        """Wait until the last solve_device or solve_batch_device is done. Returns its statistics, as solve (a dict) or
        solve_batch (a list of K dicts), but without solve_ms and freq_hz: the solve is not timed."""
        st = (_CSolveStats * self.num_branches)()
        self._check(self._lib.cmpc_wait(self._handle, st))
        stats = [_stats_dict(s, 0.0) for s in (st if self._device_batch else st[:1])]
        for s in stats:
            del s["solve_ms"], s["solver_ms"], s["freq_hz"]
        self._last_stats = stats[0]
        return stats if self._device_batch else stats[0]

    def predicted_global(self) -> np.ndarray:
        """The global variables of the last solution, shape (N_GLOBAL,). With branches: of the winner."""
        out = np.empty(self.n_global, dtype=np.float32)
        if self.n_global > 0:
            self._check(self._lib.cmpc_predicted_global(
                self._handle, out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            ))
        return out

    def branch_global(self, branch: int) -> np.ndarray:
        """The global variables of one branch, shape (N_GLOBAL,)."""
        out = np.empty(self.n_global, dtype=np.float32)
        if self.n_global > 0:
            self._check(self._lib.cmpc_branch_global(
                self._handle, int(branch), out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            ))
        return out

    def predicted_aux(self) -> np.ndarray:
        """The auxiliary variables of the last solution, shape (N, N_AUX): row k belongs to node k + 1."""
        if self.n_aux == 0:
            return np.empty((self.N, 0), dtype=np.float32)
        plan = self.predicted_trajectory()
        return np.ascontiguousarray(plan[1:, self.aux_offset:self.aux_offset + self.n_aux])

    def plan(self) -> Plan:
        """The plan of the last solve by parts: plan.x (states), plan.u (inputs), plan.glob and plan.aux, see
        help(cuda_mpc.Plan). They are views of one copy of the plan, which later solves do not change.
        predicted_trajectory returns the same numbers as one array."""
        w, nx, g, a = self.predicted_trajectory(), self.nx, self.global_offset, self.aux_offset
        return Plan(x=w[:, :nx], u=w[1:, nx:nx + self.nu_ctrl], glob=w[1, g:g + self.n_global], aux=w[1:, a:a + self.n_aux])

    def predicted_trajectory(self, include_slacks: bool = False) -> np.ndarray:
        """The plan of the last solve, shape (N + 1, NX + NU). Row k is the state at time step k followed
        by the input that led to it: states are plan[:, :NX], and the planned inputs u_0 ... u_{N-1} are
        plan[1:, NX:]. With include_slacks, also the columns of the slack inputs the solver added (if any)."""
        if include_slacks and self.n_slack > 0:
            out = np.empty((self.N + 1, self.nx_bar + self.n_slack), dtype=np.float32)
            self._check(self._lib.cmpc_predicted_traj_full(self._handle, out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))))
            return out
        out = np.empty((self.N + 1, self.nx_bar), dtype=np.float32)
        self._check(self._lib.cmpc_predicted_traj(self._handle, out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))))
        return out


def _generate_wrapper_cu(
    model: ModelSpec,
    constraints: List[ConstraintSpec],
    multi_branch: bool = False,
    costs: Optional[List[CostSpec]] = None,
) -> str:
    costs = list(costs) if costs else []
    nx_bar = model.nx_bar
    n_params = 0  # floats of the packed parameters (MPCSolver.set_constraint_params), checked on every call
    if len(constraints) == 0 or (len(constraints) == 1 and isinstance(constraints[0], Box)):
        cons_alias = f"cuda_mpc::BoxConstraint<{model.name}>"
        unpack_lines, n_params = constraints[0].cpp_unpack_params("cp", "p", 0, nx_bar) if constraints else (["(void)p; (void)n;"], 0)
    elif len(constraints) == 1:
        cons_alias = constraints[0].cpp_type(model.name, nx_bar)
        unpack_lines, n_params = constraints[0].cpp_unpack_params("cp", "p", 0, nx_bar)
    else:
        inner = ",\n    ".join(c.cpp_type(model.name, nx_bar) for c in constraints)
        cons_alias = f"cuda_mpc::CompositeConstraint<\n    {model.name},\n    {inner}\n>"
        unpack_lines = []
        off = 0
        for idx, c in enumerate(constraints):
            lines, off = c.cpp_unpack_params(f"cp.template get<{idx}>()", "p", off, nx_bar)
            unpack_lines.extend(lines)
        n_params = off

    unpack_body = "\n    ".join(unpack_lines) if unpack_lines else "(void)p; (void)n;"

    # Nonlinear cost policy (NoNonlinearCost when costs is empty)
    n_cost_params = 0
    if len(costs) == 0:
        cost_alias = "cuda_mpc::NoNonlinearCost"
        cost_unpack_lines = ["(void)p; (void)n;"]
    elif len(costs) == 1:
        cost_alias = costs[0].cpp_type(model.name, nx_bar)
        cost_unpack_lines, n_cost_params = costs[0].cpp_unpack_params("cp", "p", 0, nx_bar)
    else:
        c_inner = ",\n    ".join(c.cpp_type(model.name, nx_bar) for c in costs)
        cost_alias = f"cuda_mpc::CompositeCost<\n    {model.name},\n    {c_inner}\n>"
        cost_unpack_lines = []
        coff = 0
        for idx, c in enumerate(costs):
            lines, coff = c.cpp_unpack_params(f"cp.template get<{idx}>()", "p", coff, nx_bar)
            cost_unpack_lines.extend(lines)
        n_cost_params = coff

    model_visits = " ".join(f"f(p.{n});" for n in model.param_names())

    cost_unpack_body = "\n    ".join(cost_unpack_lines) if cost_unpack_lines else "(void)p; (void)n;"

    # File-scope code constraints/costs need (e.g. NonlinearInequality / NonlinearCost structs), each emitted once
    preambles = []
    for c in list(constraints) + list(costs):
        code = c.cpp_preamble(model.name, nx_bar)
        if code and code not in preambles:
            preambles.append(code)
    preamble = "\n".join(preambles)

    multi_flag = "true" if multi_branch else "false"
    nets = networks(model, *constraints, *costs)
    solver_type = f"cuda_mpc::MPCSolver<{model.name}, PyConstraint, {multi_flag}, PyCost>"
    solver_def = f"using PySolver     = {solver_type};"
    weight_cases = ""
    if nets:  # the solver with the weights of its networks
        members = "\n".join(f"    cuda_mpc::NetworkWeights<{n.cpp_type()}> net{i};" for i, n in enumerate(nets))
        set_model = ""
        if isinstance(getattr(model, "net", None), TinyMLP):
            set_model = f" {model.name}::Params p{{}}; p.weights = {model.net.cpp_weights}; this->set_model_params(p); "
        solver_def = f"""struct PySolver : {solver_type} {{
{members}
    PySolver(int N, int K) : {solver_type}(N, K) {{ void* h = this; (void)h;{set_model}}}
}};"""
        weight_cases = "\n".join(f"        case {i}: cmpc_update(s, s->net{i}, w, on_gpu, stream); break;" for i in range(len(nets)))
    model_weights = f"\n    p.weights = {model.net.cpp_weights};" if isinstance(getattr(model, "net", None), TinyMLP) else ""
    src = f"""
#include <cuda_mpc/cuda_mpc.cuh>
#include <cstring>
#include <exception>
#include <string>
#include <type_traits>
#include <vector>

{model.emit_cpp_struct()}
{preamble}

using PyConstraint = {cons_alias};
using PyCost       = {cost_alias};
constexpr int CMPC_N_PARAMS      = {n_params}; // floats of the packed constraint parameters
constexpr int CMPC_N_COST_PARAMS = {n_cost_params}; // floats of the packed nonlinear cost parameters
{solver_def}

struct CSolveStats {{
    double solve_ms;
    int    iters_total;
    float  residual;
    int    admm_blocks;
    int    stages_per_block;
    int    used_smem_cache;
    int    status;
    float  primal_residual;
    float  dual_residual;
    int    sqp_iters_used;
    float  sqp_step;
    int    best_branch;
}};

struct CBranchMetrics {{
    float cost;
    float primal_residual;
    float prim_rms;
    float dyn_defect;
    float box_viol;
    float cons_viol;
    int   feasible;
    int   iters;
}};

static void cmpc_fill_stats(const cuda_mpc::SolveStats& st, CSolveStats* out) {{
    out->solve_ms         = st.solve_ms;
    out->iters_total      = st.iters_total;
    out->residual         = st.residual;
    out->admm_blocks      = st.admm_blocks;
    out->stages_per_block = st.stages_per_block;
    out->used_smem_cache  = st.used_smem_cache ? 1 : 0;
    out->status           = (int)st.status;
    out->primal_residual  = st.primal_residual;
    out->dual_residual    = st.dual_residual;
    out->sqp_iters_used   = st.sqp_iters_used;
    out->sqp_step         = st.sqp_step;
    out->best_branch      = st.best_branch;
}}

// C++ exceptions must not cross the C ABI: every entry point catches them, stores the message
// for cmpc_last_error() and returns a nonzero status (nullptr from cmpc_create)
static thread_local std::string g_cmpc_last_error;

template <typename F>
static int cmpc_guard(F&& f) {{
    try {{
        f();
        return 0;
    }} catch (const std::exception& e) {{
        g_cmpc_last_error = e.what();
    }} catch (...) {{
        g_cmpc_last_error = "[cuda_mpc] unknown C++ exception";
    }}
    return 1;
}}

// Hidden slack/dual inputs only exist when the solver placed some (PySolver::NUM_HIDDEN > 0)
template <typename S> static void cmpc_slack_rho_impl(S* s, float rho) {{
    if constexpr (S::NUM_HIDDEN > 0) s->set_slack_rho(rho); else {{ (void)s; (void)rho; }}
}}
template <typename S> static void cmpc_traj_full_impl(S* s, float* out) {{
    if constexpr (S::NUM_HIDDEN > 0) {{
        std::memcpy(out, s->predicted_trajectory_full(), (size_t)(s->horizon() + 1) * S::FULL_NX_BAR * sizeof(float));
    }} else {{ (void)s; (void)out; }}
}}

// The model parameters Python can set by name, one after the other (an array: all its values)
template <typename F> static void cmpc_visit_model_params({model.name}::Params& p, F&& f) {{
    (void)p; (void)f;
    {model_visits}
}}
template <typename T> using cmpc_element = typename std::remove_all_extents<T>::type;
template <typename T, typename F> static void cmpc_each_value(T& member, F&& f) {{
    auto* v = reinterpret_cast<cmpc_element<T>*>(&member);
    for (size_t k = 0; k < sizeof(T) / sizeof(cmpc_element<T>); ++k) f(v[k]);
}}

template <typename S, typename Net>
static void cmpc_update(S* s, cuda_mpc::NetworkWeights<Net>& net, const float* w, int on_gpu, void* stream) {{
    if (on_gpu) s->update_weights(net, w, static_cast<cudaStream_t>(stream));
    else        s->update_weights(net, std::vector<float>(w, w + Net::NUM_WEIGHTS));
}}

extern "C" {{

int cmpc_num_model_params() {{
    int n = 0;
    {model.name}::Params p{{}};
    cmpc_visit_model_params(p, [&](auto& m) {{ cmpc_each_value(m, [&](auto&) {{ ++n; }}); }});
    return n;
}}

void cmpc_default_model_params(double* values, int* sizes) {{
    {model.name}::Params p{{}};
    cmpc_visit_model_params(p, [&](auto& m) {{
        *sizes = 0;
        cmpc_each_value(m, [&](auto& v) {{ *values++ = (double)v; ++*sizes; }});
        ++sizes;
    }});
}}

int cmpc_set_model_params(void* h, const double* values) {{ return cmpc_guard([&] {{
    {model.name}::Params p{{}};
    cmpc_visit_model_params(p, [&](auto& m) {{
        cmpc_each_value(m, [&](auto& v) {{ v = static_cast<typename std::decay<decltype(v)>::type>(*values++); }});
    }});{model_weights}
    static_cast<PySolver*>(h)->set_model_params(p);
}}); }}

const char* cmpc_last_error() {{
    return g_cmpc_last_error.c_str();
}}

void* cmpc_create(int N, int num_branches) {{
    PySolver* s = nullptr;
    cmpc_guard([&] {{ s = new PySolver(N, num_branches); }});
    return s;
}}

void cmpc_destroy(void* h) {{
    delete static_cast<PySolver*>(h);
}}

int cmpc_reset(void* h) {{
    return cmpc_guard([&] {{ static_cast<PySolver*>(h)->reset(); }});
}}

static std::vector<float> cmpc_vec(const float* p, int n) {{
    return p ? std::vector<float>(p, p + n) : std::vector<float>{{}};
}}

int cmpc_set_options(
    void* h, int sqp_iters, int admm_iters, float dt, float exit_tol, float rel_tol, float sqp_tol,
    int warm_start, int initial_guess, int carry_passive, float rho, int preconditioning,
    const float* rho_x, int n_rho_x, const float* rho_u, int n_rho_u,
    const float* rho_global, int n_rho_global, const float* rho_aux, int n_rho_aux,
    const float* precond_x, int n_precond_x, const float* precond_u, int n_precond_u,
    const float* scaling, int n_scaling
) {{ return cmpc_guard([&] {{
    cuda_mpc::SolverOptions opts;
    opts.sqp_iterations  = sqp_iters;
    opts.admm_iterations = admm_iters;
    opts.dt              = dt;
    opts.exit_tol        = exit_tol;
    opts.rel_tol         = rel_tol;
    opts.sqp_tol         = sqp_tol;
    opts.warm_start      = static_cast<cuda_mpc::WarmStart>(warm_start);
    opts.initial_guess   = static_cast<cuda_mpc::InitialGuess>(initial_guess);
    opts.carry_passive_inputs = (carry_passive != 0);
    opts.rho             = rho;
    opts.preconditioning = static_cast<cuda_mpc::Preconditioning>(preconditioning);
    opts.rho_x      = cmpc_vec(rho_x, n_rho_x);
    opts.rho_u      = cmpc_vec(rho_u, n_rho_u);
    opts.rho_global = cmpc_vec(rho_global, n_rho_global);
    opts.rho_aux    = cmpc_vec(rho_aux, n_rho_aux);
    opts.precond_x  = cmpc_vec(precond_x, n_precond_x);
    opts.precond_u  = cmpc_vec(precond_u, n_precond_u);
    opts.scaling    = cmpc_vec(scaling, n_scaling);
    static_cast<PySolver*>(h)->set_options(opts);
}}); }}

int cmpc_set_cost(
    void* h, const float* Q, const float* R, int n_R, const float* QT,
    const float* Wdu, int n_Wdu, const float* Q_global, const float* Q_aux
) {{ return cmpc_guard([&] {{
    using _Tr = cuda_mpc::ModelTraits<{model.name}>;
    cuda_mpc::Cost c;
    c.Q          = cmpc_vec(Q, _Tr::NX);
    c.R          = cmpc_vec(R, n_R);
    c.Q_terminal = cmpc_vec(QT, _Tr::NX);
    c.Wdu        = cmpc_vec(Wdu, n_Wdu);
    c.Q_global   = cmpc_vec(Q_global, _Tr::N_GLOBAL);
    c.Q_aux      = cmpc_vec(Q_aux, _Tr::N_AUX);
    static_cast<PySolver*>(h)->set_cost(c);
}}); }}

int cmpc_set_cost_and_bounds(
    void* h, const float* Q, const float* QT, const float* xmin, const float* xmax,
    const float* rho_x, const float* rho_u, const float* Wdu, float nominal_dt,
    const float* custom_E, int custom_E_len
) {{ return cmpc_guard([&] {{
    auto* s = static_cast<PySolver*>(h);
    constexpr int NX = {model.name}::NX;
    constexpr int NU = {model.name}::NU;
    constexpr int NX_BAR = NX + NU;
    std::vector<float> vQ(Q, Q + NX_BAR), vQT(QT, QT + NX_BAR);
    std::vector<float> vMin(xmin, xmin + NX_BAR), vMax(xmax, xmax + NX_BAR);
    std::vector<float> vRx(rho_x, rho_x + NX), vRu(rho_u, rho_u + NU), vWdu(Wdu, Wdu + NU);
    std::vector<float> vE;
    if (custom_E && custom_E_len > 0) vE.assign(custom_E, custom_E + custom_E_len);
    s->set_cost_and_bounds(vQ, vQT, vMin, vMax, vRx, vRu, vWdu, nominal_dt, {{}}, {{}}, vE);
}}); }}

int cmpc_num_params() {{ return CMPC_N_PARAMS; }}

int cmpc_set_constraint_params(void* h, const float* p, int n) {{ return cmpc_guard([&] {{
    if (n != CMPC_N_PARAMS)
        throw std::invalid_argument("[cuda_mpc] set_constraint_params: " + std::to_string(n) + " parameter values, the compiled "
                                    "constraint list has " + std::to_string(CMPC_N_PARAMS));
    typename PyConstraint::Params cp{{}};
    {unpack_body}
    static_cast<PySolver*>(h)->set_constraint_params(cp);
}}); }}

int cmpc_set_constant_ref(void* h, const float* ref, int len) {{ return cmpc_guard([&] {{
    std::vector<float> v(ref, ref + len);
    static_cast<PySolver*>(h)->set_constant_reference(v);
}}); }}

int cmpc_set_traj_ref(void* h, const float* ref_traj) {{ return cmpc_guard([&] {{
    auto* s = static_cast<PySolver*>(h);
    const size_t sz = (size_t)(s->horizon() + 1) * ({model.name}::NX + {model.name}::NU);
    std::vector<float> v(ref_traj, ref_traj + sz);
    s->set_reference_trajectory(v);
}}); }}

int cmpc_set_stage_constraint_params(void* h, const float* p_all, int stride) {{ return cmpc_guard([&] {{
    auto* s = static_cast<PySolver*>(h);
    if (stride != CMPC_N_PARAMS)
        throw std::invalid_argument("[cuda_mpc] set_stage_constraint_params: " + std::to_string(stride) + " parameter values per node, "
                                    "the compiled constraint list has " + std::to_string(CMPC_N_PARAMS));
    const int nodes = s->horizon() + 1;
    std::vector<typename PyConstraint::Params> per_node((size_t)nodes);
    for (int node = 0; node < nodes; ++node) {{
        const float* p = p_all + (size_t)node * stride;
        const int n = stride;
        auto& cp = per_node[(size_t)node];
        (void)p; (void)n; (void)cp;
        {unpack_body}
    }}
    s->set_stage_constraint_params(per_node);
}}); }}

int cmpc_clear_stage_constraint_params(void* h) {{ return cmpc_guard([&] {{
    static_cast<PySolver*>(h)->clear_stage_constraint_params();
}}); }}

int cmpc_set_stage_constraint_mask(void* h, const unsigned* mask) {{ return cmpc_guard([&] {{
    auto* s = static_cast<PySolver*>(h);
    s->set_stage_constraint_mask(std::vector<unsigned>(mask, mask + (s->horizon() + 1)));
}}); }}

int cmpc_clear_stage_constraint_mask(void* h) {{ return cmpc_guard([&] {{
    static_cast<PySolver*>(h)->clear_stage_constraint_mask();
}}); }}

int cmpc_set_stage_cost(void* h, const float* q) {{ return cmpc_guard([&] {{
    auto* s = static_cast<PySolver*>(h);
    const size_t sz = (size_t)(s->horizon() + 1) * ({model.name}::NX + {model.name}::NU);
    s->set_stage_cost(std::vector<float>(q, q + sz));
}}); }}

int cmpc_clear_stage_cost(void* h) {{ return cmpc_guard([&] {{
    static_cast<PySolver*>(h)->clear_stage_cost();
}}); }}

int cmpc_num_cost_params() {{ return CMPC_N_COST_PARAMS; }}

int cmpc_set_cost_params(void* h, const float* p, int n) {{ return cmpc_guard([&] {{
    if (n != CMPC_N_COST_PARAMS)
        throw std::invalid_argument("[cuda_mpc] set_cost_params: " + std::to_string(n) + " parameter values, the compiled "
                                    "cost list has " + std::to_string(CMPC_N_COST_PARAMS));
    typename PyCost::Params cp{{}};
    {cost_unpack_body}
    static_cast<PySolver*>(h)->set_cost_params(cp);
}}); }}

int cmpc_set_stage_cost_params(void* h, const float* p_all, int stride) {{ return cmpc_guard([&] {{
    auto* s = static_cast<PySolver*>(h);
    if (stride != CMPC_N_COST_PARAMS)
        throw std::invalid_argument("[cuda_mpc] set_stage_cost_params: " + std::to_string(stride) + " parameter values per node, "
                                    "the compiled cost list has " + std::to_string(CMPC_N_COST_PARAMS));
    const int nodes = s->horizon() + 1;
    std::vector<typename PyCost::Params> per_node((size_t)nodes);
    for (int node = 0; node < nodes; ++node) {{
        const float* p = p_all + (size_t)node * stride;
        const int n = stride;
        auto& cp = per_node[(size_t)node];
        (void)p; (void)n; (void)cp;
        {cost_unpack_body}
    }}
    s->set_stage_cost_params(per_node);
}}); }}

int cmpc_clear_stage_cost_params(void* h) {{ return cmpc_guard([&] {{
    static_cast<PySolver*>(h)->clear_stage_cost_params();
}}); }}

int cmpc_set_stage_cost_mask(void* h, const unsigned* mask) {{ return cmpc_guard([&] {{
    auto* s = static_cast<PySolver*>(h);
    s->set_stage_cost_mask(std::vector<unsigned>(mask, mask + (s->horizon() + 1)));
}}); }}

int cmpc_clear_stage_cost_mask(void* h) {{ return cmpc_guard([&] {{
    static_cast<PySolver*>(h)->clear_stage_cost_mask();
}}); }}

int cmpc_set_init_traj(void* h, const float* init_traj) {{ return cmpc_guard([&] {{
    auto* s = static_cast<PySolver*>(h);
    const size_t sz = (size_t)(s->horizon() + 1) * ({model.name}::NX + {model.name}::NU);
    std::vector<float> v(init_traj, init_traj + sz);
    s->set_initial_trajectory(v);
}}); }}

int cmpc_solve(void* h, const float* x_curr, const float* u_prev, int u_len, float* u_out, CSolveStats* st_out) {{ return cmpc_guard([&] {{
    auto* s = static_cast<PySolver*>(h);
    std::vector<float> vx(x_curr, x_curr + {model.name}::NX);
    auto u_opt = u_prev ? s->solve(vx, std::vector<float>(u_prev, u_prev + u_len)) : s->solve(vx); // none: the last one
    std::memcpy(u_out, u_opt.data(), u_opt.size() * sizeof(float));
    cmpc_fill_stats(s->last_stats(), st_out);
}}); }}

int cmpc_set_branch_config(void* h, int branch, int seed, float rho_scale) {{ return cmpc_guard([&] {{
    cuda_mpc::BranchConfig cfg;
    cfg.seed      = static_cast<cuda_mpc::BranchSeed>(seed);
    cfg.rho_scale = rho_scale;
    static_cast<PySolver*>(h)->set_branch_config(branch, cfg);
}}); }}

int cmpc_set_branch_selector(void* h, float switch_margin, float max_prim_rms,
                             float max_dyn_defect, float max_box_viol, float max_cons_viol, float infeas_w, int sqp_grace) {{ return cmpc_guard([&] {{
    cuda_mpc::BranchSelectorOptions sel;
    sel.switch_margin        = switch_margin;
    sel.max_prim_rms         = max_prim_rms;
    sel.max_dyn_defect       = max_dyn_defect;
    sel.max_box_viol         = max_box_viol;
    sel.max_cons_viol        = max_cons_viol;
    sel.infeasibility_weight = infeas_w;
    sel.sqp_grace            = sqp_grace;
    static_cast<PySolver*>(h)->set_branch_selector(sel);
}}); }}

int cmpc_set_branch_seed_traj(void* h, int branch, const float* traj) {{ return cmpc_guard([&] {{
    auto* s = static_cast<PySolver*>(h);
    const size_t sz = (size_t)(s->horizon() + 1) * ({model.name}::NX + {model.name}::NU);
    s->set_branch_seed_trajectory(branch, std::vector<float>(traj, traj + sz));
}}); }}

int cmpc_set_branch_ref_traj(void* h, int branch, const float* ref_traj) {{ return cmpc_guard([&] {{
    auto* s = static_cast<PySolver*>(h);
    const size_t sz = (size_t)(s->horizon() + 1) * ({model.name}::NX + {model.name}::NU);
    s->set_branch_reference_trajectory(branch, std::vector<float>(ref_traj, ref_traj + sz));
}}); }}

int cmpc_clear_branch_refs(void* h) {{ return cmpc_guard([&] {{
    static_cast<PySolver*>(h)->clear_branch_references();
}}); }}

int cmpc_branch_traj(void* h, int branch, float* out) {{ return cmpc_guard([&] {{
    auto* s = static_cast<PySolver*>(h);
    const float* p = s->branch_trajectory(branch);
    const size_t sz = (size_t)(s->horizon() + 1) * ({model.name}::NX + {model.name}::NU);
    std::memcpy(out, p, sz * sizeof(float));
}}); }}

int cmpc_all_branch_trajs(void* h, float* out) {{ return cmpc_guard([&] {{
    auto* s = static_cast<PySolver*>(h);
    const float* p = s->all_branch_trajectories();
    const size_t sz = (size_t)s->num_branches() * (s->horizon() + 1) * ({model.name}::NX + {model.name}::NU);
    std::memcpy(out, p, sz * sizeof(float));
}}); }}

int cmpc_branch_metrics(void* h, CBranchMetrics* out, int k) {{ return cmpc_guard([&] {{
    static_cast<PySolver*>(h)->wait();
    const auto& ms = static_cast<PySolver*>(h)->branch_metrics();
    const int n = std::min(k, (int)ms.size());
    for (int b = 0; b < n; ++b) {{
        out[b].cost            = ms[b].cost;
        out[b].primal_residual = ms[b].primal_residual;
        out[b].prim_rms        = ms[b].prim_rms;
        out[b].dyn_defect      = ms[b].dyn_defect;
        out[b].box_viol        = ms[b].box_viol;
        out[b].cons_viol       = ms[b].cons_viol;
        out[b].feasible        = ms[b].feasible;
        out[b].iters           = ms[b].iters;
    }}
}}); }}

int cmpc_solve_batch(void* h, const float* x_batch, const float* u_prev_batch, int u_len,
                     float* u_out, CSolveStats* st_out) {{ return cmpc_guard([&] {{
    auto* s = static_cast<PySolver*>(h);
    const int K = s->num_branches();
    std::vector<float> vx(x_batch, x_batch + (size_t)K * {model.name}::NX);
    std::vector<float> vu(u_prev_batch, u_prev_batch + u_len);
    std::vector<cuda_mpc::SolveStats> sts;
    auto u_all = s->solve_batch(vx, vu, &sts);
    std::memcpy(u_out, u_all.data(), u_all.size() * sizeof(float));
    for (int b = 0; b < K; ++b) cmpc_fill_stats(sts[b], st_out + b);
}}); }}

int cmpc_solve_device(void* h, const float* x, const float* u_prev, float* u_out, void* stream, int batch) {{ return cmpc_guard([&] {{
    auto* s = static_cast<PySolver*>(h);
    if (batch) s->solve_batch_device(x, u_prev, u_out, static_cast<cudaStream_t>(stream));
    else       s->solve_device(x, u_prev, u_out, static_cast<cudaStream_t>(stream));
}}); }}

int cmpc_wait(void* h, CSolveStats* st_out) {{ return cmpc_guard([&] {{
    for (const auto& st : static_cast<PySolver*>(h)->wait()) cmpc_fill_stats(st, st_out++);
}}); }}

int cmpc_rows_device(void* h, int what, float* rows, void* stream) {{ return cmpc_guard([&] {{
    auto* s = static_cast<PySolver*>(h);
    auto  q = static_cast<cudaStream_t>(stream);
    switch (what) {{
        case 0: s->set_reference_device(rows, q); break;
        case 1: s->set_branch_references_device(rows, q); break;
        case 2: s->set_branch_seeds_device(rows, q); break;
        case 3: s->plan_device(rows, q); break;
        case 4: s->branch_plans_device(rows, q); break;
    }}
}}); }}

int cmpc_update_weights(void* h, int net, const float* w, int on_gpu, void* stream) {{ return cmpc_guard([&] {{
    auto* s = static_cast<PySolver*>(h);
    (void)s; (void)w; (void)on_gpu; (void)stream;
    switch (net) {{
{weight_cases}
    }}
}}); }}

int cmpc_num_hidden() {{ return PySolver::NUM_HIDDEN; }}

int cmpc_set_slack_rho(void* h, float rho) {{ return cmpc_guard([&] {{
    cmpc_slack_rho_impl(static_cast<PySolver*>(h), rho);
}}); }}

int cmpc_predicted_traj_full(void* h, float* out) {{ return cmpc_guard([&] {{
    cmpc_traj_full_impl(static_cast<PySolver*>(h), out);
}}); }}

int cmpc_predicted_global(void* h, float* out) {{ return cmpc_guard([&] {{
    static_cast<PySolver*>(h)->wait();
    auto g = static_cast<PySolver*>(h)->predicted_global();
    if (!g.empty()) std::memcpy(out, g.data(), g.size() * sizeof(float));
}}); }}

int cmpc_branch_global(void* h, int branch, float* out) {{ return cmpc_guard([&] {{
    static_cast<PySolver*>(h)->wait();
    auto g = static_cast<PySolver*>(h)->branch_global(branch);
    if (!g.empty()) std::memcpy(out, g.data(), g.size() * sizeof(float));
}}); }}

int cmpc_predicted_traj(void* h, float* out) {{ return cmpc_guard([&] {{
    auto* s = static_cast<PySolver*>(h);
    const float* p = s->predicted_trajectory();
    const size_t sz = (size_t)(s->horizon() + 1) * ({model.name}::NX + {model.name}::NU);
    std::memcpy(out, p, sz * sizeof(float));
}}); }}

}} // extern "C"
"""
    for i, n in enumerate(nets):
        src = src.replace(n.cpp_weights, f"static_cast<PySolver*>(h)->net{i}.data()")
    return src


def _headers_digest(include_dir: str) -> str:
    """Content hash of every cuda_mpc header so cached solvers rebuild when the library changes."""
    h = hashlib.sha256()
    root = os.path.join(include_dir, "cuda_mpc")
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for fn in sorted(filenames):
            if fn.endswith((".cuh", ".hpp", ".h")):
                fp = os.path.join(dirpath, fn)
                h.update(os.path.relpath(fp, root).encode("utf-8"))
                with open(fp, "rb") as f:
                    h.update(f.read())
    return h.hexdigest()


def _visible_gpu_archs() -> str:
    """Architectures of the visible GPUs (e.g. "sm_86"), which nvcc -arch=native compiles for."""
    try:
        cuda = ctypes.CDLL("libcuda.so.1")
    except OSError:
        raise RuntimeError("NVIDIA driver not found (libcuda.so.1). cuda_mpc needs an NVIDIA GPU.") from None
    count, major, minor = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    if cuda.cuInit(0) != 0 or cuda.cuDeviceGetCount(ctypes.byref(count)) != 0 or count.value == 0:
        raise RuntimeError("No usable NVIDIA GPU found. Check nvidia-smi and CUDA_VISIBLE_DEVICES.")
    archs = set()
    for i in range(count.value):
        dev = ctypes.c_int()
        cuda.cuDeviceGet(ctypes.byref(dev), i)
        cuda.cuDeviceGetAttribute(ctypes.byref(major), 75, dev)  # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR
        cuda.cuDeviceGetAttribute(ctypes.byref(minor), 76, dev)  # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR
        archs.add(f"sm_{major.value}{minor.value}")
    return ",".join(sorted(archs))


def _driver_cuda_version() -> Tuple[int, int]:
    """Newest CUDA version the installed NVIDIA driver supports, e.g. (12, 2)."""
    version = ctypes.c_int()
    ctypes.CDLL("libcuda.so.1").cuDriverGetVersion(ctypes.byref(version))
    return version.value // 1000, version.value % 1000 // 10


def _find_nvcc() -> str:
    """nvcc on PATH, or else the one installed by pip install "cuda-mpc[cuda13]", if the driver can run what it compiles."""
    nvcc = shutil.which("nvcc")
    if not nvcc:
        spec = importlib.util.find_spec("nvidia")  # NVIDIA's pip packages install into nvidia/cu<major>/
        roots = list(spec.submodule_search_locations or []) if spec else []
        found = sorted(f for r in roots for f in glob.glob(os.path.join(r, "cu*", "bin", "nvcc")))
        nvcc = found[-1] if found else None
    driver = _driver_cuda_version()
    if not nvcc:
        pip_hint = ' or run: pip install "cuda-mpc[cuda13]"' if driver[0] >= 13 else ""
        raise RuntimeError(f"nvcc not found. Install the CUDA Toolkit ({driver[0]}.x for your NVIDIA driver) and put nvcc on PATH{pip_hint}.")
    out = subprocess.run([nvcc, "--version"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout
    release = re.search(r"release (\d+)\.(\d+)", out)
    if release and (int(release.group(1)), int(release.group(2))) < (11, 8):
        raise RuntimeError(f"cuda_mpc needs CUDA Toolkit 11.8 or newer, but {nvcc} is {release.group(0)}.")
    if release and int(release.group(1)) > driver[0]:
        raise RuntimeError(f"{nvcc} is CUDA {release.group(1)}.{release.group(2)}, but your NVIDIA driver only supports CUDA "
                           f"{driver[0]}.x. Update the driver, or install CUDA Toolkit {driver[0]}.x and put its nvcc on PATH.")
    return nvcc


def _listed(specs, kind: type) -> tuple:
    """(list of specs, their names) of one spec, a list or a dict of specs (names: None without a dict)"""
    if specs is None:
        return [], None
    if isinstance(specs, kind):
        return [specs], None
    if isinstance(specs, Mapping):
        if not all(isinstance(n, str) for n in specs):
            raise ValueError(f"compile_solver: names must be strings, got {list(specs)}")
        return list(specs.values()), list(specs)
    return list(specs), None


def _compiled(src: str, name: str, arch: str, include_dir: Optional[str], cache_dir: Optional[str], verbose: bool) -> ctypes.CDLL:
    """The library compiled from src with nvcc, or from the cache if it was compiled before"""
    inc = include_dir or _DEFAULT_INCLUDE_DIR
    cdir = cache_dir or os.path.join(os.path.expanduser("~"), ".cache", "cuda_mpc_py")
    os.makedirs(cdir, exist_ok=True)

    # Cached libraries are kept apart by the GPU they were compiled for
    target = _visible_gpu_archs() if arch == "native" else arch
    key = hashlib.sha256((src + f"|{target}|{inc}|{_headers_digest(inc)}").encode("utf-8")).hexdigest()[:16]
    cu_path = os.path.join(cdir, f"{name}_{key}.cu")
    so_path = os.path.join(cdir, f"{name}_{key}.so")

    if not os.path.exists(so_path):
        nvcc = _find_nvcc()
        with open(cu_path, "w") as f:
            f.write(src)
        # Compile to a process-unique temporary file and atomically publish it, so concurrent
        # or interrupted builds never leave a truncated .so at the cached path
        tmp_so = f"{so_path}.{os.getpid()}.tmp"
        cmd = [
            nvcc, "-O3", "-std=c++17", "--expt-relaxed-constexpr",
            "--use_fast_math", "--ftz=true",
            f"-arch={arch}", "-shared", "-Xcompiler", "-fPIC",
            f"-I{inc}", cu_path, "-o", tmp_so,
        ]
        if verbose:
            print("[cuda_mpc] compiling:", " ".join(cmd))
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if res.returncode != 0:
            if os.path.exists(tmp_so):
                os.remove(tmp_so)
            raise RuntimeError(f"nvcc compilation failed:\n{res.stdout}")
        os.replace(tmp_so, so_path)
    return ctypes.CDLL(so_path)


def compile_solver(
    model: ModelSpec,
    N: int,
    constraints: Optional[Union[ConstraintSpec, Sequence[ConstraintSpec], Mapping[str, ConstraintSpec]]] = None,
    arch: str = "native",
    include_dir: Optional[str] = None,
    cache_dir: Optional[str] = None,
    verbose: bool = False,
    num_branches: int = 1,
    costs: Optional[Union[CostSpec, Sequence[CostSpec], Mapping[str, CostSpec]]] = None,
) -> MPCSolver:
    """Build a solver for a model, its constraints, and optional nonlinear cost terms.

    The first call compiles it for your GPU with nvcc, which can take from seconds to minutes. Later calls
    with the same model, constraint/cost types and GPU load it from the cache; N, constraint parameters
    (limits, obstacles, ...) and nonlinear cost parameters/weights can change without recompiling.

    Args:
        model: the system, a ModelSpec.
        N: horizon length, the number of time steps (their length is SolverOptions.dt).
        constraints: a constraint, a list of them, e.g. [Box(...), OBCA3D(...)], or a dict that names them, e.g.
            {"limits": Box(...), "obstacle": OBCA3D(...)}, for MPCSolver.update_constraint. None: no limits.
        arch: GPU architecture to compile for, e.g. "sm_86". Default: this machine's GPU.
        include_dir: folder of the cuda_mpc C++ headers. Default: the ones of this package.
        cache_dir: folder for compiled solvers. Default: ~/.cache/cuda_mpc_py
        verbose: print the nvcc command when compiling.
        num_branches: K > 1 solves the problem from K starting plans at once and returns the best result, see
            help(cuda_mpc.BranchConfig).
        costs: an optional nonlinear cost (NonlinearCost or ScalarNonlinearCost), a list of them or a dict that
            names them, for MPCSolver.update_cost. They are added to the quadratic cost of set_cost().
            Default: None (zero overhead).

    Returns:
        MPCSolver. Next: set_options, set_cost, set_reference, then solve. See help(cuda_mpc) for a
        complete example.
    """
    if num_branches < 1:
        raise ValueError(f"num_branches must be >= 1, got {num_branches}")
    cons_given, cons_names = _listed(constraints, ConstraintSpec)
    cost_list, cost_names = _listed(costs, CostSpec)
    if not cons_given:
        cons_given = [Box()]  # the default constraint: an open box, whose bounds can be set like any parameters

    # Constraints with a cheaper equal form (e.g. a selection-type AffineSecondOrderCone, which is a
    # SecondOrderCone needing no slacks) are compiled in that form; slacks/duals that remaining
    # constraints need are placed (hidden) by the C++ MPCSolver
    cons_list = [c.compiled_form() for c in _read_functions(cons_given, model)]
    _read_functions(cost_list, model)

    src = _generate_wrapper_cu(model, cons_list, num_branches > 1, cost_list)
    lib = _compiled(src, f"solver_{model.name}", arch, include_dir, cache_dir, verbose)
    return MPCSolver(lib, N, model, cons_given, num_branches=num_branches, costs=cost_list,
                     constraint_names=cons_names, cost_names=cost_names)
