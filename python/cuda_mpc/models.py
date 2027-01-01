# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/Robora-Lab/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
# B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
# arXiv:2608.03051, 2026.

"""Dynamical model specification and ready-to-use presets for cuda_mpc Python bindings."""

import re
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Union

from .functions import dynamics_code


@dataclass
class ModelSpec:
    """A system dx/dt = f(x, u), written as a few lines of C++ that run on the GPU. Presets:
    models.pendulum(), models.cartpole(), models.bicycle(), models.rocket().

        pendulum = ModelSpec(
            name="Pendulum", nx=2, nu=1,
            params_struct="float g = 9.81f; float l = 1.0f;",
            dynamics_body="dx[0] = x[1]; dx[1] = -(p.g / p.l) * sinf(x[0]) + u[0];",
        )

    or as a Python function, which is turned into that C++ with its exact derivatives when the solver is compiled
    (np.sin, np.where, @, ... work; see docs/python_functions.md):

        def dynamics(x, u, p):
            angle, rate = x
            return [rate, -(p.g / p.l) * np.sin(angle) + u[0]]

    Args:
        name: a C++ identifier.
        nx, nu: numbers of states and control inputs.
        dynamics_body: C++ statements that set dx[0..nx-1] from x, u, glob (if n_global > 0) and the parameters p.
            Or a Python function of any of (x, u, glob, p) that returns dx.
        jacobian_body: C++ statements that set the nonzero derivatives: Jx[r * NX + c] of dx[r] by x[c],
            Ju[r * NU_JAC + c] by u[c] and Ju[r * NU_JAC + NU_CTRL + i] by glob[i]. Default: finite differences for C++ code,
            the exact derivatives for a Python function.
        nu_ctrl: control inputs that act on the dynamics, if the last nu - nu_ctrl do not (e.g. manual slacks).
            Default: nu.
        n_global: number of variables with one value for the whole horizon, e.g. the time a move takes: glob[0],
            glob[1], ... in the dynamics, costs and constraints. Default: 0.
        n_aux: number of extra optimization variables with one value per time step, e.g. the slack of a soft constraint:
            aux[0], aux[1], ... in costs and constraints, not in the dynamics. Default: 0.
        params_struct: C++ members of the parameters p, with their values. MPCSolver.set_model_params changes them
            between solves without recompiling.
        exact_rk4_jacobian: derivatives of the full RK4 step instead of a cheaper approximation; more
            accurate for fast or stiff dynamics.
        use_preconditioning: scale (x, u) from the dynamics (see SolverOptions.preconditioning).
        is_lti: the dynamics are linear and never change, so they are discretized only once.
        has_state_projection: the state must stay on a surface, e.g. a unit quaternion:
            project_state_body sets x back onto it and project_jacobian_body sets that step's derivative P.
        big_layout, use_smem_cache: memory layout on the GPU, for tuning very large models.
        state_names, control_names, global_names, aux_names: optional names of the entries of x, u, glob and aux, e.g.
            state_names=["px", "vx"]. idx("vx") then gives the index a constraint takes.
    """
    name: str
    nx: int
    nu: int
    dynamics_body: Union[str, Callable]
    jacobian_body: Optional[str] = None
    nu_ctrl: Optional[int] = None
    n_global: int = 0
    n_aux: int = 0
    params_struct: str = ""
    exact_rk4_jacobian: bool = False
    use_preconditioning: bool = False
    has_state_projection: bool = False
    is_lti: bool = False
    big_layout: bool = False
    use_smem_cache: bool = True
    project_state_body: str = ""
    project_jacobian_body: str = ""
    state_names: Optional[Sequence[str]] = None
    control_names: Optional[Sequence[str]] = None
    global_names: Optional[Sequence[str]] = None
    aux_names: Optional[Sequence[str]] = None

    def __post_init__(self):
        self.nx = int(self.nx)
        self.nu = int(self.nu)
        self.n_global = int(self.n_global)
        self.n_aux = int(self.n_aux)
        if self.n_global < 0 or self.n_aux < 0:
            raise ValueError(f"ModelSpec: n_global ({self.n_global}) and n_aux ({self.n_aux}) must be >= 0")
        if self.nu_ctrl is not None:
            self.nu_ctrl = int(self.nu_ctrl)
            if self.nu_ctrl < 1:
                raise ValueError(f"ModelSpec: nu_ctrl must be >= 1, got {self.nu_ctrl}")
            if self.n_global > 0 or self.n_aux > 0:
                if self.nu != self.nu_ctrl and self.nu < self.nu_ctrl + self.n_global + self.n_aux:
                    raise ValueError(
                        f"ModelSpec: nu ({self.nu}) must equal nu_ctrl ({self.nu_ctrl}) or be >= "
                        f"nu_ctrl + n_global + n_aux ({self.nu_ctrl + self.n_global + self.n_aux})"
                    )
            elif self.nu < self.nu_ctrl:
                raise ValueError(f"ModelSpec: nu ({self.nu}) must be >= nu_ctrl ({self.nu_ctrl})")
        for field, n, _ in self._name_groups():
            names = getattr(self, field)
            if names is not None:
                if isinstance(names, str) or len(names) != n:
                    raise ValueError(f"ModelSpec: {field} must be a list of {n} names, got {names!r}")
                setattr(self, field, list(names))
        names = [name for name, _ in self._named_entries()]
        if len(set(names)) != len(names):
            raise ValueError(f"ModelSpec: names must be unique, got {names}")
        if callable(self.dynamics_body):
            self._code()  # reports mistakes in the function here

    def _code(self) -> tuple:
        """The C++ code of the dynamics and, unless they are left to finite differences, of their derivatives"""
        if not callable(self.dynamics_body):
            return self.dynamics_body, self.jacobian_body
        dx, jac = dynamics_code(self.dynamics_body, self.nx, self.eff_nu_ctrl, self.n_global, self.params_struct, tuple(self.param_names()))
        return dx, jac if self.jacobian_body is None else self.jacobian_body

    @property
    def eff_nu_ctrl(self) -> int:
        return self.nu if self.nu_ctrl is None else self.nu_ctrl

    @property
    def eff_nu(self) -> int:
        """Total C++ input-side stage dimension: controls + global + aux (+ any manual passive inputs)."""
        if self.nu_ctrl is None:
            return self.nu + self.n_global + self.n_aux
        return max(self.nu, self.nu_ctrl + self.n_global + self.n_aux)

    @property
    def nu_dyn(self) -> int:
        return self.eff_nu_ctrl + self.n_global

    @property
    def global_offset(self) -> int:
        return self.nx + self.eff_nu_ctrl

    @property
    def aux_offset(self) -> int:
        return self.nx + self.eff_nu_ctrl + self.n_global

    @property
    def nx_bar(self) -> int:
        return self.nx + self.eff_nu

    def global_idx(self, g: int = 0) -> int:
        """Position of glob[g] in the stage vector w = (x, u, glob, aux), e.g. for the matrix of a LinearInequality."""
        g = int(g)
        if not (0 <= g < self.n_global):
            raise IndexError(f"ModelSpec.global_idx({g}): n_global = {self.n_global}")
        return self.global_offset + g

    def aux_idx(self, a: int = 0) -> int:
        """Position of aux[a] in the stage vector w = (x, u, glob, aux), e.g. for the matrix of a LinearInequality."""
        a = int(a)
        if not (0 <= a < self.n_aux):
            raise IndexError(f"ModelSpec.aux_idx({a}): n_aux = {self.n_aux}")
        return self.aux_offset + a

    def _name_groups(self):
        """(field, number of entries, position of the first one in w) of each list of names."""
        return (("state_names", self.nx, 0), ("control_names", self.eff_nu_ctrl, self.nx),
                ("global_names", self.n_global, self.global_offset), ("aux_names", self.n_aux, self.aux_offset))

    def _named_entries(self):
        return [(name, start + i) for field, _, start in self._name_groups()
                for i, name in enumerate(getattr(self, field) or ())]

    def idx(self, name: Union[str, Sequence[str]]) -> Union[int, List[int]]:
        """Position of a named entry in the stage vector w = (x, u, glob, aux), or a list of them for a list of names:
        L2Ball(indices=model.idx(["vx", "vy"]), radius=2.0). Needs state_names, control_names, global_names or aux_names."""
        index = dict(self._named_entries())
        names = [name] if isinstance(name, str) else list(name)
        for n in names:
            if n not in index:
                raise ValueError(f"ModelSpec.idx: no entry named {n!r}, the names are {list(index)}")
        return index[name] if isinstance(name, str) else [index[n] for n in names]

    def param_names(self) -> List[str]:
        """Names of the numbers and arrays of numbers in params_struct, which MPCSolver.set_model_params can change.
        Constants (const, constexpr) and members of other types keep the values they have in params_struct."""
        code = re.sub(r"//[^\n]*|/\*.*?\*/", " ", self.params_struct, flags=re.S)
        if re.search(r"#|\b(private|protected)\b", code):
            return []
        while re.search(r"\{[^{}]*\}|\([^()]*\)", code):  # initial values and function bodies
            code = re.sub(r"\{[^{}]*\}|\([^()]*\)", "@", code)
        names = []
        for member in code.split(";"):
            decl = re.fullmatch(r"\s*(?:float|double|int|unsigned|bool)\s+(.+?)\s*", member, re.S)
            declared = [re.fullmatch(r"\s*(\w+)\s*(?:\[[^\]]*\]\s*)*(?:@|=.*)?\s*", d, re.S) for d in decl.group(1).split(",")] if decl else []
            if all(declared):
                names += [d.group(1) for d in declared]
        return names

    def emit_cpp_struct(self) -> str:
        p_body = self.params_struct.strip() if self.params_struct.strip() else "int _unused = 0;"
        eff_nu = self.eff_nu
        eff_nu_ctrl = self.eff_nu_ctrl
        nu_dyn = self.nu_dyn
        dynamics_body, jacobian_body = self._code()
        nu_jac = nu_dyn if (nu_dyn < eff_nu and not self.is_lti) else eff_nu
        flags = [
            f"static constexpr int  NX       = {self.nx};",
            f"static constexpr int  NU_CTRL  = {eff_nu_ctrl};",
            f"static constexpr int  N_GLOBAL = {self.n_global};",
            f"static constexpr int  N_AUX    = {self.n_aux};",
            f"static constexpr int  NU_DYN   = {nu_dyn};",
            f"static constexpr int  NU       = {eff_nu};",
            f"static constexpr int  NU_JAC   = {nu_jac};",
            f"static constexpr int  GLOBAL_OFFSET = {self.global_offset};",
            f"static constexpr int  AUX_OFFSET    = {self.aux_offset};",
            f"static constexpr bool EXACT_RK4_JACOBIAN   = {'true' if self.exact_rk4_jacobian else 'false'};",
            f"static constexpr bool USE_PRECONDITIONING  = {'true' if self.use_preconditioning else 'false'};",
            f"static constexpr bool HAS_STATE_PROJECTION = {'true' if self.has_state_projection else 'false'};",
            f"static constexpr bool IS_LTI               = {'true' if self.is_lti else 'false'};",
            f"static constexpr bool BIG_LAYOUT           = {'true' if self.big_layout else 'false'};",
            f"static constexpr bool USE_SMEM_CACHE       = {'true' if self.use_smem_cache else 'false'};",
            f"static constexpr bool FINITE_DIFF_JACOBIAN = {'true' if jacobian_body is None else 'false'};",
        ]
        proj_code = ""
        if self.has_state_projection:
            proj_code = f"""
    __host__ __device__ static void project_state(float* x, const Params& p) {{
        (void)p;
{self.project_state_body}
    }}
    __host__ __device__ static void project_jacobian(const float* x, float* P, const Params& p) {{
        (void)p;
{self.project_jacobian_body}
    }}"""
        jac_impl = (
            f"""        for (int i = 0; i < NX * NX; ++i) Jx[i] = 0.0f;
        for (int i = 0; i < NX * NU_JAC; ++i) Ju[i] = 0.0f;
        const float* glob = u + NU_CTRL; (void)glob;
{jacobian_body}"""
            if jacobian_body is not None
            else f"        cuda_mpc::finite_diff_jacobian<{self.name}>(x, u, Jx, Ju, p);"
        )
        return f"""
struct {self.name} {{
    {' '.join(flags)}
    struct Params {{ {p_body} }};
{proj_code}
    __host__ __device__ static void dynamics(const float* x, const float* u, float* dx, const Params& p) {{
        (void)p; (void)u;
        const float* glob = u + NU_CTRL; (void)glob;
{dynamics_body}
    }}
    __host__ __device__ static void jacobian(const float* x, const float* u, float* Jx, float* Ju, const Params& p) {{
        (void)p; (void)x; (void)u;
{jac_impl}
    }}
}};
"""


# ============================================
#      BUILT-IN MODEL PRESETS
# ============================================

def pendulum(m: float = 1.0, l: float = 1.0, g: float = 9.81) -> ModelSpec:
    """Pendulum: state [angle, angular velocity] (0 = hanging down), input [torque]; mass m, length l."""
    return ModelSpec(
        name="PyPendulumModel",
        nx=2, nu=1,
        state_names=["angle", "rate"], control_names=["torque"],
        use_preconditioning=True,
        params_struct=f"float m = {m}f; float l = {l}f; float g = {g}f;",
        dynamics_body="""
        dx[0] = x[1];
        dx[1] = -(p.g / p.l) * sinf(x[0]) + u[0] / (p.m * p.l * p.l);
        """,
        jacobian_body="""
        Jx[1] = 1.0f;
        Jx[2] = -(p.g / p.l) * cosf(x[0]);
        Ju[1] = 1.0f / (p.m * p.l * p.l);
        """,
    )


def cartpole(M: float = 1.0, m: float = 0.1, l: float = 5.0, g: float = 9.81) -> ModelSpec:
    """Cart-pole: state [position, velocity, angle, angular velocity] (angle 0 = upright), input [force on the
    cart]; cart mass M, pole mass m, pole length l."""
    return ModelSpec(
        name="PyCartPoleModel",
        nx=4, nu=1,
        state_names=["position", "velocity", "angle", "rate"], control_names=["force"],
        exact_rk4_jacobian=True,
        use_preconditioning=True,
        params_struct=f"float M = {M}f; float m = {m}f; float l = {l}f; float g = {g}f;",
        dynamics_body="""
        const float v = x[1], theta = x[2], omega = x[3], f = u[0];
        const float st = sinf(theta), ct = cosf(theta);
        const float denom = p.M + p.m * st * st;
        dx[0] = v;
        dx[1] = (f + p.m * p.l * omega * omega * st - p.m * p.g * st * ct) / denom;
        dx[2] = omega;
        dx[3] = ((p.M + p.m) * p.g * st - ct * (f + p.m * p.l * omega * omega * st)) / (p.l * denom);
        """,
        jacobian_body="""
        const float theta = x[2], omega = x[3], f = u[0];
        const float st = sinf(theta), ct = cosf(theta), st2 = st * st, ct2 = ct * ct;
        const float denom = p.M + p.m * st2, denom2 = denom * denom;
        Jx[0 * NX + 1] = 1.0f; Jx[2 * NX + 3] = 1.0f;
        const float t1x = p.m * p.l * omega * omega * ct - p.m * p.g * (ct2 - st2);
        const float t2x = f + p.m * p.l * omega * omega * st - p.m * p.g * st * ct;
        Jx[1 * NX + 2] = (t1x * denom - t2x * (2.0f * p.m * st * ct)) / denom2;
        Jx[1 * NX + 3] = (2.0f * p.m * p.l * omega * st) / denom;
        const float t1t = (p.M + p.m) * p.g * ct + f * st - p.m * p.l * omega * omega * (ct2 - st2);
        const float t2t = (p.M + p.m) * p.g * st - f * ct - p.m * p.l * omega * omega * st * ct;
        Jx[3 * NX + 2] = (t1t * denom - t2t * (2.0f * p.m * st * ct)) / (p.l * denom2);
        Jx[3 * NX + 3] = (-2.0f * p.m * omega * st * ct) / denom;
        Ju[1] = 1.0f / denom;
        Ju[3] = -ct / (p.l * denom);
        """,
    )


def bicycle(n_obs: int = 0, wheelbase: float = 2.5) -> ModelSpec:
    """Kinematic bicycle model [x, y, theta, v], u = [accel, steer]. Use it with OBCA as is: the solver
    adds the OBCA duals itself. n_obs > 0 writes 8 * n_obs duals into the model instead (as before)."""
    return ModelSpec(
        name=f"PyBicycleModel_{n_obs}obs",
        nx=4,
        nu_ctrl=2,
        nu=2 + 8 * int(n_obs),
        state_names=["x", "y", "theta", "v"], control_names=["accel", "steer"],
        params_struct=f"float L = {wheelbase}f;",
        dynamics_body="""
        dx[0] = x[3] * cosf(x[2]);
        dx[1] = x[3] * sinf(x[2]);
        dx[2] = (x[3] * tanf(u[1])) / p.L;
        dx[3] = u[0];
        """,
        jacobian_body="""
        const float st = sinf(x[2]), ct = cosf(x[2]), cd = cosf(u[1]);
        Jx[0 * NX + 2] = -x[3] * st; Jx[0 * NX + 3] = ct;
        Jx[1 * NX + 2] =  x[3] * ct; Jx[1 * NX + 3] = st;
        Jx[2 * NX + 3] = tanf(u[1]) / p.L;
        Ju[2 * NU_CTRL + 1] = x[3] / (p.L * cd * cd);
        Ju[3 * NU_CTRL + 0] = 1.0f;
        """,
    )


def rocket(g: float = 9.81, cd: float = 0.005, n_slack: int = 0) -> ModelSpec:
    """3D powered-descent rocket model with gravity and quadratic aerodynamic drag.

    ``n_slack`` appends passive slack inputs (NX_BAR indices 9, 10, ...) for constraints whose slacks you
    place yourself (AffineSecondOrderCone with it/iu). Usually 0: the solver adds hidden slacks itself.
    """
    n_slack = int(n_slack)
    return ModelSpec(
        name="PyRocketModel" if n_slack == 0 else f"PyRocketModel_{n_slack}slack",
        nx=6, nu=3 + n_slack, nu_ctrl=3,
        state_names=["px", "py", "pz", "vx", "vy", "vz"], control_names=["Tx", "Ty", "Tz"],
        params_struct=f"float g = {g}f; float cd = {cd}f;",
        dynamics_body="""
        const float vx = x[3], vy = x[4], vz = x[5];
        const float speed = sqrtf(vx * vx + vy * vy + vz * vz + 1e-8f);
        dx[0] = vx; dx[1] = vy; dx[2] = vz;
        dx[3] = u[0] - p.cd * speed * vx;
        dx[4] = u[1] - p.cd * speed * vy;
        dx[5] = u[2] - p.g - p.cd * speed * vz;
        """,
        jacobian_body="""
        Jx[0 * NX + 3] = 1.0f; Jx[1 * NX + 4] = 1.0f; Jx[2 * NX + 5] = 1.0f;
        const float v[3] = {x[3], x[4], x[5]};
        const float speed = sqrtf(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + 1e-8f);
        const float inv_s = 1.0f / speed;
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                float d = (r == c) ? speed : 0.0f;
                Jx[(3 + r) * NX + (3 + c)] = -p.cd * (d + v[r] * v[c] * inv_s);
            }
            Ju[(3 + r) * NU_CTRL + r] = 1.0f;
        }
        """,
    )

