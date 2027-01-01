# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/Robora-Lab/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
# B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
# arXiv:2608.03051, 2026.

"""Composable constraint specifications for cuda_mpc Python bindings.

Pass a single constraint or any list of constraints to ``cuda_mpc.compile_solver(...)``:
    constraints = [
        Box(),
        SecondOrderCone(iz=2, ix=[0, 1], slope=np.tan(np.radians(55))),
        SecondOrderCone(iz=8, ix=[6, 7], slope=np.tan(np.radians(25))),
        AffineSecondOrderCone(it=9, iu=[10, 11], A=A, b=b, c=c, d=d),  # ||A w + b|| <= c^T w + d
        NonlinearInequality(rows=1, g_body="g[0] = p[2]*p[2] - sq(x[0]-p[0]) - sq(x[1]-p[1]);",
                            params=[cx, cy, r]),                        # any g(w) <= 0, linearized per SQP
        L2Ball(indices=[6, 7, 8], radius=16.0),
        L2Ball(indices=[3, 4, 5], radius=18.0),
    ]

A constraint can be restricted to some horizon nodes with ``.at_nodes(...)``; it is off elsewhere
(see MPCSolver.set_stage_constraint_mask):
        AffineEquality(C=C, d=d).at_nodes([N]),                   # terminal only
        LinearInequality(A=A, b=b).at_nodes(range(40, N + 1)),
"""

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Union
import hashlib
import numpy as np

from .functions import StageFunction


class ConstraintSpec:
    """Base class for compile-time + runtime constraint specifications."""

    def cpp_type(self, model_name: str, nx_bar: int) -> str:
        raise NotImplementedError

    def pack_params(self, nx_bar: int) -> np.ndarray:
        return np.zeros(0, dtype=np.float32)

    def cpp_unpack_params(self, var_expr: str, ptr_expr: str, offset: int, nx_bar: int) -> tuple:
        """Returns (cpp_code_lines, next_float_offset)."""
        return [], offset

    def cpp_preamble(self, model_name: str, nx_bar: int) -> str:
        """C++ code emitted once at file scope before the constraint type is used (e.g. a user struct)."""
        return ""

    def compiled_form(self) -> "ConstraintSpec":
        """The equivalent, cheaper constraint compile_solver builds in place of this one (default: itself)."""
        return self

    def as_compiled(self, compiled: "ConstraintSpec") -> "ConstraintSpec":
        """This spec's parameters in the form of `compiled` (the constraint built from it at compile time),
        for runtime parameter updates."""
        return self

    def at_nodes(self, nodes: Optional[Sequence[int]]):
        """Enforce this constraint only at the given horizon nodes (1..N; node 0 is the fixed initial
        state); it is off at every other node. None (the default) means every node. Returns self, so it
        can be chained in the constraint list. Applied as the solver's initial per-node on/off mask."""
        self._nodes = None if nodes is None else sorted({int(k) for k in nodes})
        return self

    @property
    def nodes(self) -> Optional[List[int]]:
        """Horizon nodes this constraint is restricted to (None: every node)."""
        return getattr(self, "_nodes", None)


@dataclass
class Box(ConstraintSpec):
    """Box bounds x_min <= x <= x_max on the state (NX values), u_min <= u <= u_max on the inputs
    (NU_CTRL or NU values), and the same for the extra optimization variables: global_min, global_max (N_GLOBAL values)
    and aux_min, aux_max (N_AUX values).
    A bound left out is open, and |value| >= 1e4 means unbounded. Like any constraint's parameters they
    can change at runtime (set_constraint_params) and per node (set_stage_constraint_params). Listed
    with OBCA or SwarmCollision, which enforce the box themselves, it only gives their bounds and
    adds no projection of its own.
    """
    x_min: Optional[Sequence[float]] = None
    x_max: Optional[Sequence[float]] = None
    u_min: Optional[Sequence[float]] = None
    u_max: Optional[Sequence[float]] = None
    global_min: Optional[Sequence[float]] = None
    global_max: Optional[Sequence[float]] = None
    aux_min: Optional[Sequence[float]] = None
    aux_max: Optional[Sequence[float]] = None

    def cpp_type(self, model_name: str, nx_bar: int) -> str:
        return f"cuda_mpc::BoxSet<{model_name}>"

    def pack_params(
        self,
        nx_bar: int,
        nx: Optional[int] = None,
        nu_ctrl: Optional[int] = None,
        n_global: int = 0,
        n_aux: int = 0,
    ) -> np.ndarray:
        """(lo, hi) of the stage vector w = (x, u[, glob][, aux]), 2 * nx_bar values."""
        out = np.empty(2 * nx_bar, dtype=np.float32)
        lo, hi = out[:nx_bar], out[nx_bar:]
        lo[:], hi[:] = -1e7, 1e7
        if nx is None:
            if any(v is not None for v in (
                self.x_min, self.x_max, self.u_min, self.u_max,
                self.global_min, self.global_max, self.aux_min, self.aux_max,
            )):
                raise ValueError("Box.pack_params: nx is needed to place the bounds")
            return out
        nu = nx_bar - nx
        nc = nu if nu_ctrl is None else int(nu_ctrl)
        for v, dst, off, n, name, dim in (
            (self.x_min, lo, 0, nx, "x_min", "NX"),
            (self.x_max, hi, 0, nx, "x_max", "NX"),
            (self.global_min, lo, nx + nc, n_global, "global_min", "N_GLOBAL"),
            (self.global_max, hi, nx + nc, n_global, "global_max", "N_GLOBAL"),
            (self.aux_min, lo, nx + nc + n_global, n_aux, "aux_min", "N_AUX"),
            (self.aux_max, hi, nx + nc + n_global, n_aux, "aux_max", "N_AUX"),
        ):
            if v is None:
                continue
            a = np.asarray(v, dtype=np.float32).reshape(-1)
            if a.size != n:
                raise ValueError(f"Box: {name} has {a.size} values, expected {dim} = {n}")
            dst[off:off + n] = a
        for v, dst, name in ((self.u_min, lo, "u_min"), (self.u_max, hi, "u_max")):
            if v is None:
                continue
            a = np.asarray(v, dtype=np.float32).reshape(-1)
            if a.size not in (nc, nu):
                exp = f"NU = {nu}" if nc == nu else f"NU_CTRL = {nc} or NU = {nu}"
                raise ValueError(f"Box: {name} has {a.size} values, expected {exp}")
            dst[nx:nx + a.size] = a
        return out

    def cpp_unpack_params(self, var_expr: str, ptr_expr: str, offset: int, nx_bar: int) -> tuple:
        lines = [f"for (int i = 0; i < {nx_bar}; ++i) {{ {var_expr}.lo[i] = {ptr_expr}[{offset} + i]; "
                 f"{var_expr}.hi[i] = {ptr_expr}[{offset + nx_bar} + i]; }}"]
        return lines, offset + 2 * nx_bar


@dataclass
class SecondOrderCone(ConstraintSpec):
    """Second-order (Lorentz / glideslope / thrust-tilt / friction) cone on raw coordinates:
        || [w[ix_0], w[ix_1], ...] ||_2 <= slope * (w[iz] - offset)

    Args:
        iz: index in w of the cone axis.
        ix: indices in w of the radial entries.
        slope: tangent of the cone half-angle (e.g. tan(55 deg), or a friction coefficient).
        offset: apex position along w[iz] (physical units).
    Fastest cone, no extra variables; for any other cone use AffineSecondOrderCone.
    """
    iz: int
    ix: Sequence[int]
    slope: float = 1.0
    offset: float = 0.0

    def cpp_type(self, model_name: str, nx_bar: int) -> str:
        ix_str = ", ".join(str(int(i)) for i in self.ix)
        return f"cuda_mpc::SecondOrderConeSet<{model_name}, {int(self.iz)}, {ix_str}>"

    def pack_params(self, nx_bar: int) -> np.ndarray:
        return np.array([self.slope, self.offset], dtype=np.float32)

    def cpp_unpack_params(self, var_expr: str, ptr_expr: str, offset: int, nx_bar: int) -> tuple:
        lines = [
            f"{var_expr}.slope  = {ptr_expr}[{offset}];",
            f"{var_expr}.offset = {ptr_expr}[{offset + 1}];",
        ]
        return lines, offset + 2


@dataclass
class L2Ball(ConstraintSpec):
    """Euclidean L2 ball (norm bound / speed cap / thrust sphere):
        || w[indices] - center ||_2 <= radius

    Args:
        indices: indices in w of the constrained entries.
        radius: ball radius (physical units).
        center: one value per index (default: origin).
    """
    indices: Sequence[int]
    radius: float = 1.0
    center: Optional[Sequence[float]] = None

    def cpp_type(self, model_name: str, nx_bar: int) -> str:
        idx_str = ", ".join(str(int(i)) for i in self.indices)
        return f"cuda_mpc::L2BallSet<{model_name}, {idx_str}>"

    def pack_params(self, nx_bar: int) -> np.ndarray:
        d = len(self.indices)
        ctr = np.zeros(d, dtype=np.float32) if self.center is None else np.asarray(self.center, dtype=np.float32).reshape(d)
        return np.concatenate(([np.float32(self.radius)], ctr))

    def cpp_unpack_params(self, var_expr: str, ptr_expr: str, offset: int, nx_bar: int) -> tuple:
        d = len(self.indices)
        lines = [f"{var_expr}.radius = {ptr_expr}[{offset}];"]
        for k in range(d):
            lines.append(f"{var_expr}.center[{k}] = {ptr_expr}[{offset + 1 + k}];")
        return lines, offset + 1 + d


@dataclass
class LinearInequality(ConstraintSpec):
    """Polytopic / half-space inequalities: A @ w <= b.

    Args:
        A: (M, NX_BAR) matrix over the stage vector w = (x_k, u_{k-1}); shorter rows are zero-padded.
        b: (M,) right-hand sides.
    Allocates M dedicated consensus slack copies, each projected in exact closed form.
    """
    A: np.ndarray
    b: np.ndarray

    def __post_init__(self):
        self.A = np.asarray(self.A, dtype=np.float32)
        self.b = np.asarray(self.b, dtype=np.float32).reshape(-1)
        if self.A.ndim == 1:
            self.A = self.A.reshape(1, -1)

    def cpp_type(self, model_name: str, nx_bar: int) -> str:
        return f"cuda_mpc::LinearInequalitySet<{model_name}, {self.A.shape[0]}>"

    def pack_params(self, nx_bar: int) -> np.ndarray:
        m = self.A.shape[0]
        A_pad = np.zeros((m, nx_bar), dtype=np.float32)
        cols = min(nx_bar, self.A.shape[1])
        A_pad[:, :cols] = self.A[:, :cols]
        return np.concatenate((A_pad.reshape(-1), self.b[:m]))

    def cpp_unpack_params(self, var_expr: str, ptr_expr: str, offset: int, nx_bar: int) -> tuple:
        m = self.A.shape[0]
        n_a = m * nx_bar
        lines = [
            f"for (int _k = 0; _k < {n_a}; ++_k) {var_expr}.A[_k] = {ptr_expr}[{offset} + _k];",
            f"for (int _k = 0; _k < {m}; ++_k) {var_expr}.b[_k] = {ptr_expr}[{offset + n_a} + _k];",
        ]
        return lines, offset + n_a + m


@dataclass
class AffineEquality(ConstraintSpec):
    """Linear equality subspace: C @ w == d.

    Args:
        C: (M, NX_BAR) matrix over the stage vector w = (x_k, u_{k-1}); shorter rows are zero-padded.
        d: (M,) right-hand sides.
    """
    C: np.ndarray
    d: np.ndarray

    def __post_init__(self):
        self.C = np.asarray(self.C, dtype=np.float32)
        self.d = np.asarray(self.d, dtype=np.float32).reshape(-1)
        if self.C.ndim == 1:
            self.C = self.C.reshape(1, -1)

    def cpp_type(self, model_name: str, nx_bar: int) -> str:
        return f"cuda_mpc::AffineEqualitySet<{model_name}, {self.C.shape[0]}>"

    def pack_params(self, nx_bar: int) -> np.ndarray:
        m = self.C.shape[0]
        C_pad = np.zeros((m, nx_bar), dtype=np.float32)
        cols = min(nx_bar, self.C.shape[1])
        C_pad[:, :cols] = self.C[:, :cols]
        return np.concatenate((C_pad.reshape(-1), self.d[:m]))

    def cpp_unpack_params(self, var_expr: str, ptr_expr: str, offset: int, nx_bar: int) -> tuple:
        m = self.C.shape[0]
        n_c = m * nx_bar
        lines = [
            f"for (int _k = 0; _k < {n_c}; ++_k) {var_expr}.C[_k] = {ptr_expr}[{offset} + _k];",
            f"for (int _k = 0; _k < {m}; ++_k) {var_expr}.d[_k] = {ptr_expr}[{offset + n_c} + _k];",
        ]
        return lines, offset + n_c + m


@dataclass
class AffineSecondOrderCone(ConstraintSpec):
    """General (affine) second-order cone:  || A @ w + b ||_2 <= c @ w + d

    Args:
        it: index in w of the slack t = c @ w + d.
        iu: M indices in w of the slacks u = A @ w + b (one per row of A).
        A: (M, NX_BAR) matrix over the stage vector w = (x_k, u_{k-1}); shorter rows are zero-padded.
        b: (M,) offset (default 0).
        c: (NX_BAR,) axis vector (default 0); shorter vectors are zero-padded.
        d: scalar offset (default 0).
    Leave it and iu out (the usual case): the solver then appends the M + 1 slacks to the model as
    hidden passive inputs (no dynamics, zero cost, open bounds, Wdu 0) and every solver array keeps
    the model's own size. Give it and iu only to place the slacks yourself in a model that
    already has them as passive inputs (nu_ctrl < nu). Two consensus copies equate the sides: an
    exact affine projection onto {u = A w + b, t = c @ w + d} and the closed-form unit Lorentz cone
    projection ||u||_2 <= t. Columns of A and c at the slack indices are ignored.
    If A only picks out entries of w with one common scale a (each row a single non-zero +-a, on
    distinct entries), b = 0 and c has a single positive entry on another entry, the cone is
    ||w[ix]|| <= (c_iz / a) (w[iz] + d / c_iz): with automatic slacks, compile_solver then builds the
    faster SecondOrderCone with no slacks at all. Runtime updates must keep that shape (same ix, iz);
    set direct=False to always lift.
    """
    it: Optional[int] = None
    iu: Optional[Sequence[int]] = None
    A: Optional[np.ndarray] = None
    b: Optional[np.ndarray] = None
    c: Optional[np.ndarray] = None
    d: float = 0.0
    direct: bool = True

    def __post_init__(self):
        if self.A is None:
            raise ValueError("AffineSecondOrderCone: A is required")
        if (self.it is None) != (self.iu is None):
            raise ValueError("AffineSecondOrderCone: give both slack indices it and iu, or neither (automatic slacks)")
        self.A = np.asarray(self.A, dtype=np.float32)
        if self.A.ndim == 1:
            self.A = self.A.reshape(1, -1)
        if self.iu is not None:
            self.iu = [int(i) for i in self.iu]
        m = self.A.shape[0] if self.iu is None else len(self.iu)
        if self.A.shape[0] != m:
            raise ValueError(f"AffineSecondOrderCone: A has {self.A.shape[0]} rows but len(iu) = {m}")
        self.b = np.zeros(m, dtype=np.float32) if self.b is None else np.asarray(self.b, dtype=np.float32).reshape(-1)
        if self.b.shape[0] != m:
            raise ValueError(f"AffineSecondOrderCone: b has {self.b.shape[0]} entries but len(iu) = {m}")
        self.c = np.zeros(0, dtype=np.float32) if self.c is None else np.asarray(self.c, dtype=np.float32).reshape(-1)
        if self.iu is not None and (int(self.it) in self.iu or len(set(self.iu)) != m):
            raise ValueError("AffineSecondOrderCone: slack indices it and iu must be distinct")

    def as_soc(self) -> Optional["SecondOrderCone"]:
        """The equal SecondOrderCone when A selects entries with one common scale, b = 0 and c is a single
        positive entry on another entry; else None."""
        A, c = self.A, self.c
        if np.any(self.b != 0.0) or c.size == 0:
            return None
        ix = []
        for row in A:
            nz = np.flatnonzero(row)
            if len(nz) != 1:
                return None
            ix.append(int(nz[0]))
        scale = np.abs(A[np.arange(len(ix)), ix]).astype(np.float64)
        cz = np.flatnonzero(c)
        if len(set(ix)) != len(ix) or len(cz) != 1 or int(cz[0]) in ix or c[cz[0]] <= 0.0:
            return None
        if np.any(np.abs(scale - scale[0]) > 1e-6 * scale[0]):
            return None
        cv = float(c[cz[0]])
        out = SecondOrderCone(iz=int(cz[0]), ix=ix, slope=cv / float(scale[0]), offset=-float(self.d) / cv)
        out._nodes = getattr(self, "_nodes", None)
        return out

    def compiled_form(self) -> "ConstraintSpec":
        if self.it is None and self.direct:
            soc = self.as_soc()
            if soc is not None:
                return soc
        return self

    def as_compiled(self, compiled: "ConstraintSpec") -> "ConstraintSpec":
        if not isinstance(compiled, SecondOrderCone):
            return self
        soc = self.as_soc()
        if soc is None or soc.iz != compiled.iz or list(soc.ix) != list(compiled.ix):
            raise ValueError(
                "AffineSecondOrderCone: this solver compiled the cone as SecondOrderCone("
                f"iz={compiled.iz}, ix={list(compiled.ix)}), so new parameters must select the same entries "
                "(rows of A one non-zero each with a common scale, b = 0, c a single positive entry); "
                "compile with direct=False for a general cone")
        return soc

    def cpp_type(self, model_name: str, nx_bar: int) -> str:
        if self.it is None:  # the solver places the M + 1 slacks itself (hidden)
            return f"cuda_mpc::AffineSecondOrderConeSet<{model_name}, {self.A.shape[0]}>"
        idx = ", ".join(str(i) for i in [int(self.it)] + self.iu)
        return f"cuda_mpc::AffineSecondOrderConeSet<{model_name}, {idx}>"

    def pack_params(self, nx_bar: int) -> np.ndarray:
        m = self.A.shape[0]
        A_pad = np.zeros((m, nx_bar), dtype=np.float32)
        cols = min(nx_bar, self.A.shape[1])
        A_pad[:, :cols] = self.A[:, :cols]
        c_pad = np.zeros(nx_bar, dtype=np.float32)
        nc = min(nx_bar, self.c.shape[0])
        c_pad[:nc] = self.c[:nc]
        return np.concatenate((A_pad.reshape(-1), self.b[:m], c_pad, np.array([self.d], dtype=np.float32)))

    def cpp_unpack_params(self, var_expr: str, ptr_expr: str, offset: int, nx_bar: int) -> tuple:
        m = self.A.shape[0]
        n_a = m * nx_bar
        lines = [
            f"for (int _k = 0; _k < {n_a}; ++_k) {var_expr}.A[_k] = {ptr_expr}[{offset} + _k];",
            f"for (int _k = 0; _k < {m}; ++_k) {var_expr}.b[_k] = {ptr_expr}[{offset + n_a} + _k];",
            f"for (int _k = 0; _k < {nx_bar}; ++_k) {var_expr}.c[_k] = {ptr_expr}[{offset + n_a + m} + _k];",
            f"{var_expr}.d = {ptr_expr}[{offset + n_a + m + nx_bar}];",
        ]
        return lines, offset + n_a + m + nx_bar + 1


@dataclass
class OBCA(ConstraintSpec):
    """Generalized N-obstacle Optimization-Based Collision Avoidance (OBCA).
    Supports ANY n_obs >= 1 (exact closed-form active-set for 1-3 obstacles,
    exact per-obstacle closed-form slack splitting with COPIES = 2 + n_obs for 4+).
    Obstacle m is the box [obs_min, obs_max] rotated by obs_theta[m] (radians, counter-clockwise)
    about its center; obs_theta=None keeps every obstacle axis-aligned.

    Args:
        n_obs: number of obstacles.
        pose: the indices in w of the body's pose (x, y, theta), three of the model's states, e.g. [0, 1, 2].
        obs_min, obs_max: 2 * n_obs values [x0, y0, x1, y1, ...], the corners of each obstacle box before rotation.
        ego_g: half-extents [front, rear, left, right] of the ego box (m).
        d_min: minimum ego-obstacle distance (m).
        obs_theta: n_obs rotations of the obstacles about their centers (rad, CCW); None = axis-aligned.
    Several bodies of one model, each with its pose among the states, can each have their own OBCA.
    The 8 * n_obs dual multipliers are added by the
    solver (hidden, >= 0) when the model has no passive inputs (e.g. models.bicycle()); a model may
    also carry them itself after its controls (nu = nu_ctrl + 8 * n_obs, e.g. models.bicycle(n_obs)).
    """
    n_obs: int
    pose: Sequence[int]
    obs_min: Sequence[float]
    obs_max: Sequence[float]
    ego_g: Sequence[float] = field(default_factory=lambda: [3.5, 1.0, 1.0, 1.0])
    d_min: float = 0.25
    obs_theta: Optional[Sequence[float]] = None  # rotation of each obstacle about its center (rad, CCW); None = axis-aligned

    def cpp_type(self, model_name: str, nx_bar: int) -> str:
        if len(self.pose) != 3:
            raise ValueError(f"OBCA: pose takes the 3 indices of (x, y, theta), got {list(self.pose)}")
        ix, iy, ith = (int(i) for i in self.pose)
        return f"cuda_mpc::OBCAConstraint<{model_name}, {int(self.n_obs)}, {ix}, {iy}, {ith}>"

    def pack_params(self, nx_bar: int) -> np.ndarray:
        omin = np.asarray(self.obs_min, dtype=np.float32).reshape(2 * self.n_obs)
        omax = np.asarray(self.obs_max, dtype=np.float32).reshape(2 * self.n_obs)
        eg = np.asarray(self.ego_g, dtype=np.float32).reshape(4)
        th = (np.zeros(self.n_obs, dtype=np.float32) if self.obs_theta is None
              else np.asarray(self.obs_theta, dtype=np.float32).reshape(self.n_obs))
        return np.concatenate((omin, omax, eg, [np.float32(self.d_min)], th))

    def cpp_unpack_params(self, var_expr: str, ptr_expr: str, offset: int, nx_bar: int) -> tuple:
        n2 = 2 * self.n_obs
        lines = [
            f"for (int _k = 0; _k < {n2}; ++_k) {var_expr}.obs_min[_k] = {ptr_expr}[{offset} + _k];",
            f"for (int _k = 0; _k < {n2}; ++_k) {var_expr}.obs_max[_k] = {ptr_expr}[{offset + n2} + _k];",
            f"for (int _k = 0; _k < 4; ++_k) {var_expr}.ego_g[_k] = {ptr_expr}[{offset + 2 * n2} + _k];",
            f"{var_expr}.d_min = {ptr_expr}[{offset + 2 * n2 + 4}];",
            f"for (int _k = 0; _k < {self.n_obs}; ++_k) {var_expr}.obs_theta[_k] = {ptr_expr}[{offset + 2 * n2 + 5} + _k];",
        ]
        return lines, offset + 2 * n2 + 5 + self.n_obs


@dataclass
class OBCA3D(ConstraintSpec):
    """3D Optimization-Based Collision Avoidance (OBCA): a box-shaped body (a quadcopter, a robot's gripper or
    tool) stays at least d_min away from n_obs box obstacles, each with any rotation.

    Args:
        n_obs: number of obstacles.
        pose: where the body is, given as either
            - the 7 indices in w of its position and unit quaternion [x, y, z, qw, qx, qy, qz], states of the
              model (a free rigid body such as a quadcopter), or
            - C++/CUDA statements that set pos[0..2] and R[0..8] (row-major, body to world) from the state x,
              e.g. a robot arm's forward kinematics. Available names: x, NX, p (the params array), sq(v).
        obs_min, obs_max: 3 * n_obs values [x0, y0, z0, x1, ...], the corners of each obstacle before rotation.
        ego_g: extents of the body's box from its reference point along its own axes [+x, -x, +y, -y, +z, -z] (m).
        d_min: minimum body-obstacle distance (m).
        obs_rot: n_obs 3x3 rotation matrices of the obstacles about their centers; None = axis-aligned.
        params: runtime parameters p[0..] of a pose given as statements.
        jacobian_body: optional statements that set the geometric Jacobian of such a pose, Jv[r * NX + c] (position)
            and Jw[r * NX + c] (world-frame rotation), both 3 x NX and pre-zeroed; default: finite differences.
    Several bodies of one model can each have their own OBCA3D. The 12 * n_obs dual multipliers are added by the
    solver (hidden, >= 0) when the model has no passive inputs; a model may also carry them itself after its
    controls (nu = nu_ctrl + 12 * n_obs).
    """
    n_obs: int
    pose: Union[str, Sequence[int]]
    obs_min: Sequence[float]
    obs_max: Sequence[float]
    ego_g: Sequence[float]
    d_min: float = 0.05
    obs_rot: Optional[Sequence[float]] = None
    params: Sequence[float] = ()
    jacobian_body: Optional[str] = None

    def _pose_type(self, model_name: str) -> str:
        if isinstance(self.pose, str):
            key = f"{model_name}|{len(self.params)}|{self.pose}|{self.jacobian_body}"
            return "Pose_" + hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]
        if len(self.pose) != 7:
            raise ValueError(f"OBCA3D: pose takes the 7 indices of (x, y, z, qw, qx, qy, qz) or C++ statements, got {list(self.pose)}")
        return f"cuda_mpc::QuaternionPose<{model_name}::NX, " + ", ".join(str(int(i)) for i in self.pose) + ">"

    def cpp_preamble(self, model_name: str, nx_bar: int) -> str:
        if not isinstance(self.pose, str):
            return ""
        names = f"""        constexpr int NX = {model_name}::NX; (void)NX;
        const float* p = P.p; (void)p;
        auto sq = [](float v) {{ return v * v; }}; (void)sq;"""
        jac = ""
        if self.jacobian_body is not None:
            jac = f"""
    __host__ __device__ static void jacobian(const float* x, const Params& P, float* Jv, float* Jw) {{
{names}
{self.jacobian_body}
    }}"""
        return f"""
struct {self._pose_type(model_name)} {{
    struct Params {{ float p[{max(1, len(self.params))}] = {{}}; }};
    __host__ __device__ static void eval(const float* x, const Params& P, float* pos, float* R) {{
{names}
{self.pose}
    }}{jac}
}};
"""

    def cpp_type(self, model_name: str, nx_bar: int) -> str:
        return f"cuda_mpc::OBCA3DConstraint<{model_name}, {int(self.n_obs)}, {self._pose_type(model_name)}>"

    def pack_params(self, nx_bar: int) -> np.ndarray:
        n = self.n_obs
        lo = np.asarray(self.obs_min, dtype=np.float32).reshape(3 * n)
        hi = np.asarray(self.obs_max, dtype=np.float32).reshape(3 * n)
        rot = np.tile(np.eye(3), (n, 1, 1)) if self.obs_rot is None else np.asarray(self.obs_rot, dtype=np.float64).reshape(n, 3, 3)
        if not np.allclose(rot @ rot.transpose(0, 2, 1), np.eye(3), atol=1e-4):
            raise ValueError("OBCA3D: obs_rot must hold rotation matrices")
        ego = np.asarray(self.ego_g, dtype=np.float32).reshape(6)
        return np.concatenate((0.5 * (lo + hi), 0.5 * (hi - lo), rot.reshape(-1), ego, [self.d_min], self.params)).astype(np.float32)

    def cpp_unpack_params(self, var_expr: str, ptr_expr: str, offset: int, nx_bar: int) -> tuple:
        lines = []
        for name, size in (("obs_center", 3 * self.n_obs), ("obs_half", 3 * self.n_obs), ("obs_rot", 9 * self.n_obs), ("ego_g", 6)):
            lines.append(f"for (int _k = 0; _k < {size}; ++_k) {var_expr}.{name}[_k] = {ptr_expr}[{offset} + _k];")
            offset += size
        lines.append(f"{var_expr}.d_min = {ptr_expr}[{offset}];")
        offset += 1
        if len(self.params):
            lines.append(f"for (int _k = 0; _k < {len(self.params)}; ++_k) {var_expr}.pose.p[_k] = {ptr_expr}[{offset} + _k];")
        return lines, offset + len(self.params)


@dataclass
class SwarmCollision(ConstraintSpec):
    """Multi-agent pairwise collision avoidance: ||p_i - p_j||_2 >= 2 * radius + epsilon for every pair.

    Args:
        n_agents: number of planar agents; agent a has state [px, py, vx, vy] at w[4a..4a+3] and control
            [ax, ay]. The 3 dual multipliers per pair are added by the solver (hidden) when the model has
            only the controls (nu = 2 n); a model may also carry them after its controls
            (nu = 2 n + 3 n (n - 1) / 2).
        radius: agent radius (m).
        epsilon: extra separation margin (m).
        hildreth_sweeps: maximum Hildreth sweeps over the pair half-spaces per ADMM iteration (compile-time).
        hildreth_tol: early-exit threshold on the largest Hildreth step.
    """
    n_agents: int
    radius: float = 0.5
    epsilon: float = 0.6
    hildreth_sweeps: int = 3
    hildreth_tol: float = 1e-7

    def cpp_type(self, model_name: str, nx_bar: int) -> str:
        return f"cuda_mpc::MultiAgentCollisionConstraint<{model_name}, {int(self.n_agents)}, {int(self.hildreth_sweeps)}>"

    def pack_params(self, nx_bar: int) -> np.ndarray:
        return np.array([self.radius, self.epsilon, self.hildreth_tol], dtype=np.float32)

    def cpp_unpack_params(self, var_expr: str, ptr_expr: str, offset: int, nx_bar: int) -> tuple:
        lines = [
            f"{var_expr}.radius       = {ptr_expr}[{offset}];",
            f"{var_expr}.epsilon      = {ptr_expr}[{offset + 1}];",
            f"{var_expr}.hildreth_tol = {ptr_expr}[{offset + 2}];",
        ]
        return lines, offset + 3


@dataclass
class NonlinearInequality(StageFunction, ConstraintSpec):
    """General nonlinear inequalities g(w; p) <= 0 (``rows`` rows), linearized once per SQP iteration.

    At each SQP iteration g and its Jacobian J are evaluated at the node's current trajectory w_bar and
    the constraint becomes the half-spaces J (w - w_bar) + g(w_bar) <= 0, each projected exactly under
    the ADMM metric (like LinearInequality). At convergence w = w_bar, so g(w) <= 0 holds itself
    (a local solution, as with any SQP).

    Best for concave g, i.e. keep-out sets (outside a disk or ellipse): each linearization lies inside
    the true set, so every SQP iterate is feasible and the cost decreases. Affine g is exact. For convex
    g with curvature (speed or thrust caps, keep-in disks) the linearization is an outer approximation
    that full-step SQP can cycle on; use L2Ball, SecondOrderCone or AffineSecondOrderCone for those.

    Args:
        rows: number of inequalities M.
        g_body: C++/CUDA statements that set g[0..M-1]. Available names: w (stage vector (x_k, u_{k-1}),
            physical units, NX_BAR entries), x = w (state), u = w + NX (inputs), p (the params array),
            glob and aux (the extra optimization variables, if the model has them), the constants NX, NU, NX_BAR,
            GLOBAL_OFFSET, AUX_OFFSET (where glob and aux start in w), and the helper sq(v) = v * v.
            Or a Python function of any of (x, u, glob, aux, w, p) that returns the M values.
        params: runtime parameters p[0..], changeable with set_constraint_params and per node with
            set_stage_constraint_params without recompiling (e.g. obstacle centers, radii).
        jacobian_body: optional C++ statements that set J[r * NX_BAR + c] = dg_r / dw_c (J is
            pre-zeroed; same names as g_body). Without it, central finite differences of g_body are used,
            or the exact derivatives if g_body is a Python function.
        n_params: size of the params array (default len(params)); set it to keep room for more values.
    """
    rows: int
    g_body: Union[str, Callable]
    params: Sequence[float] = ()
    jacobian_body: Optional[str] = None
    n_params: Optional[int] = None

    def __post_init__(self):
        self.rows = int(self.rows)
        if self.rows < 1:
            raise ValueError("NonlinearInequality: rows must be >= 1")
        self.params = [float(v) for v in self.params]
        npar = len(self.params) if self.n_params is None else int(self.n_params)
        if npar < len(self.params):
            raise ValueError(f"NonlinearInequality: n_params = {npar} < len(params) = {len(self.params)}")
        self.n_params = npar

    _SET = "NonlinearInequalitySet"
    _CODE = ("g_body", "jacobian_body", "g[{r}]", "J[{r} * NX_BAR + {c}]")

    def _struct_name(self, model_name: str) -> str:
        g_body, jacobian_body = self.code
        key = f"{model_name}|{self.rows}|{self.n_params}|{g_body}|{jacobian_body}"
        return "NLIneq_" + hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]

    def cpp_preamble(self, model_name: str, nx_bar: int) -> str:
        g_body, jacobian_body = self.code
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
    struct Params {{ float p[{np_arr}] = {{}}; }};
    __host__ __device__ static void eval(const float* w, const Params& P, float* g) {{
{names}
{g_body}
    }}{jac}
}};
"""

    def cpp_type(self, model_name: str, nx_bar: int) -> str:
        return f"cuda_mpc::{self._SET}<{model_name}, {self._struct_name(model_name)}>"

    def pack_params(self, nx_bar: int) -> np.ndarray:
        out = np.zeros(max(1, self.n_params), dtype=np.float32)
        out[:len(self.params)] = self.params
        return out

    def cpp_unpack_params(self, var_expr: str, ptr_expr: str, offset: int, nx_bar: int) -> tuple:
        n = max(1, self.n_params)
        return [f"for (int _k = 0; _k < {n}; ++_k) {var_expr}.p[_k] = {ptr_expr}[{offset} + _k];"], offset + n


@dataclass
class NonlinearEquality(NonlinearInequality):
    """General nonlinear equalities g(w; p) = 0 (``rows`` rows), linearized once per SQP iteration.

    The same arguments and names in g_body / jacobian_body as NonlinearInequality. At each SQP iteration
    the rows are linearized at the node's current trajectory into the affine subspace
    J (w - w_bar) + g(w_bar) = 0, which is projected exactly (all rows together, one consensus copy)
    under the ADMM metric, as AffineEquality; at an SQP fixed point g(w) = 0 holds. The rows must be
    linearly independent. For example, tie an auxiliary input to a nonlinear function of the state (a
    contact gap) so that other constraints (complementarity) can act on it.
    """
    _SET = "NonlinearEqualitySet"


@dataclass
class Complementarity(ConstraintSpec):
    """Complementarity:  0 <= w[ia]  perp  w[ib] >= 0  (both nonnegative, at least one zero).

    Args:
        ia, ib: indices in w of the two entries (e.g. a contact force and a gap).
    """
    ia: int
    ib: int

    def __post_init__(self):
        if int(self.ia) == int(self.ib):
            raise ValueError("Complementarity: ia and ib must differ")

    def cpp_type(self, model_name: str, nx_bar: int) -> str:
        return f"cuda_mpc::ComplementaritySet<{model_name}, {int(self.ia)}, {int(self.ib)}>"


@dataclass
class AffineComplementarity(ConstraintSpec):
    """Affine complementarity:  0 <= w[is_idx]  perp  (w[is_idx] + a @ w[ix] + b) >= 0,
    i.e. w[is_idx] = max(0, -(a @ w[ix] + b)).

    Args:
        is_idx: index in w of the complementarity variable s.
        ix: indices in w of the entries of the affine term.
        a: one coefficient per entry of ix.
        b: offset (default 0).
    """
    is_idx: int
    ix: Sequence[int]
    a: Sequence[float]
    b: float = 0.0

    def __post_init__(self):
        self.ix = [int(i) for i in self.ix]
        if len(np.asarray(self.a, dtype=np.float32).reshape(-1)) != len(self.ix):
            raise ValueError("AffineComplementarity: give one coefficient a per index in ix")
        if int(self.is_idx) in self.ix:
            raise ValueError("AffineComplementarity: is_idx must not be in ix")

    def cpp_type(self, model_name: str, nx_bar: int) -> str:
        ix_str = ", ".join(str(i) for i in self.ix)
        return f"cuda_mpc::AffineComplementaritySet<{model_name}, {int(self.is_idx)}, {ix_str}>"

    def pack_params(self, nx_bar: int) -> np.ndarray:
        a_arr = np.asarray(self.a, dtype=np.float32).reshape(len(self.ix))
        return np.concatenate((a_arr, [np.float32(self.b)]))

    def cpp_unpack_params(self, var_expr: str, ptr_expr: str, offset: int, nx_bar: int) -> tuple:
        d = len(self.ix)
        lines = [f"{var_expr}.a[{k}] = {ptr_expr}[{offset + k}];" for k in range(d)]
        lines.append(f"{var_expr}.b = {ptr_expr}[{offset + d}];")
        return lines, offset + d + 1


@dataclass
class SwitchComplementarity(ConstraintSpec):
    """Mode switch between two pieces, selected by s = w[is_idx]:
        off: s = 0 and w[ig] = 0, w[ir] free
        on:  w[ir] = 0 and ||w[ig]||_2 <= cone_slope * s
    With ig empty it is the vector complementarity s >= 0, s * w[ir] = 0.

    Args:
        is_idx: index in w of the switch variable s.
        ir: indices in w of the entries that must vanish when the mode is on.
        ig: indices in w of the entries that must vanish when it is off (default none).
        cone_slope: bound on ||w[ig]|| / s when on (default 1e4); <= 0 leaves w[ig] free.
    """
    is_idx: int
    ir: Sequence[int]
    ig: Sequence[int] = field(default_factory=tuple)
    cone_slope: float = 1e4

    def __post_init__(self):
        self.ir = [int(i) for i in self.ir]
        self.ig = [int(i) for i in self.ig]
        if not self.ir:
            raise ValueError("SwitchComplementarity: ir needs at least one index")
        idx = [int(self.is_idx)] + self.ig + self.ir
        if len(set(idx)) != len(idx):
            raise ValueError("SwitchComplementarity: is_idx, ig and ir must be distinct")

    def cpp_type(self, model_name: str, nx_bar: int) -> str:
        idx_str = ", ".join(str(i) for i in self.ig + self.ir)
        return (f"cuda_mpc::SwitchComplementaritySet<{model_name}, {int(self.is_idx)}, "
                f"{len(self.ig)}, {len(self.ir)}, {idx_str}>")

    def pack_params(self, nx_bar: int) -> np.ndarray:
        return np.array([self.cone_slope], dtype=np.float32)

    def cpp_unpack_params(self, var_expr: str, ptr_expr: str, offset: int, nx_bar: int) -> tuple:
        return [f"{var_expr}.cone_slope = {ptr_expr}[{offset}];"], offset + 1


@dataclass
class VanishingQuadratic(ConstraintSpec):
    """Vanishing quadratic constraint: where s = w[is_idx] > 0, w[indices] must lie in a ball (or slab):
        s >= 0,  s * (||w[indices] - center||_2^2 - radius^2) <= 0
    With `direction` given (nonzero), the slab  s * ((direction @ (w[indices] - center))^2 - radius^2) <= 0.

    Args:
        is_idx: index in w of s.
        indices: indices in w of the constrained entries.
        radius: ball radius / slab half-width (physical units).
        center: one value per index (default the origin).
        direction: slab normal, one value per index (default: ball).
        penalty: None (default) for the hard constraint. A number softens it: the right-hand side 0
            becomes a slack sig >= 0 with cost penalty * sig (an exact penalty: large enough values give
            the hard solution wherever it is feasible). The solver places sig itself.
        isig: index in w of sig, only to place the slack yourself (a passive input, nu_ctrl < nu).
    """
    is_idx: int
    indices: Sequence[int]
    radius: float = 0.0
    center: Optional[Sequence[float]] = None
    direction: Optional[Sequence[float]] = None
    penalty: Optional[float] = None
    isig: Optional[int] = None

    def __post_init__(self):
        self.indices = [int(i) for i in self.indices]
        if not self.indices:
            raise ValueError("VanishingQuadratic: indices needs at least one index")
        if self.isig is not None and self.penalty is None:
            raise ValueError("VanishingQuadratic: isig places the slack of the soft form; give penalty too")
        idx = [int(self.is_idx)] + self.indices + ([int(self.isig)] if self.isig is not None else [])
        if len(set(idx)) != len(idx):
            raise ValueError("VanishingQuadratic: is_idx, indices and isig must be distinct")

    def cpp_type(self, model_name: str, nx_bar: int) -> str:
        idx_str = ", ".join(str(i) for i in self.indices)
        if self.penalty is None:
            return f"cuda_mpc::VanishingQuadraticSet<{model_name}, {int(self.is_idx)}, {idx_str}>"
        if self.isig is None:  # the solver places the slack itself (hidden)
            return f"cuda_mpc::SoftVanishingQuadraticSet<{model_name}, {int(self.is_idx)}, {idx_str}>"
        return f"cuda_mpc::SoftVanishingQuadraticSlackSet<{model_name}, {int(self.isig)}, {int(self.is_idx)}, {idx_str}>"

    def pack_params(self, nx_bar: int) -> np.ndarray:
        d = len(self.indices)
        ctr = np.zeros(d, dtype=np.float32) if self.center is None else np.asarray(self.center, dtype=np.float32).reshape(d)
        dr = np.zeros(d, dtype=np.float32) if self.direction is None else np.asarray(self.direction, dtype=np.float32).reshape(d)
        out = [np.array([self.radius], dtype=np.float32), ctr, dr]
        if self.penalty is not None:
            out.append(np.array([self.penalty], dtype=np.float32))
        return np.concatenate(out)

    def cpp_unpack_params(self, var_expr: str, ptr_expr: str, offset: int, nx_bar: int) -> tuple:
        d = len(self.indices)
        lines = [f"{var_expr}.radius = {ptr_expr}[{offset}];"]
        lines += [f"{var_expr}.center[{k}] = {ptr_expr}[{offset + 1 + k}];" for k in range(d)]
        lines += [f"{var_expr}.dir[{k}] = {ptr_expr}[{offset + 1 + d + k}];" for k in range(d)]
        n = 1 + 2 * d
        if self.penalty is not None:
            lines.append(f"{var_expr}.penalty = {ptr_expr}[{offset + n}];")
            n += 1
        return lines, offset + n
