<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="media/logo_dark.png">
  <img src="media/logo.png" alt="CUDA MPC" width="260">
</picture>

### A GPU-Native Solver for Model Predictive Control

![CUDA](https://img.shields.io/badge/CUDA-11.8%2B%20%7C%2012.x%20%7C%2013.x-76B900?logo=nvidia&logoColor=white)
![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)
![Header-Only](https://img.shields.io/badge/Library-Header--Only-blue)
![Zero Dependencies](https://img.shields.io/badge/Dependencies-Zero-brightgreen)
[![Docs](https://img.shields.io/badge/Docs-website-4568FF)](https://robora-lab.github.io/CUDA-MPC/)
[![PyPI](https://img.shields.io/pypi/v/cuda-mpc?logo=pypi&logoColor=white)](https://pypi.org/project/cuda-mpc/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Robora-Lab/CUDA-MPC/blob/main/notebooks/cuda_mpc_examples_colab.ipynb)
[![arXiv](https://img.shields.io/badge/arXiv-2608.03051-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2608.03051)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

</div>

CUDA MPC is a GPU-native solver for nonlinear model predictive control. It pairs a parallel-in-horizon alternating direction method of multipliers (ADMM) splitting with a fused CUDA kernel that runs the entire iterative solve on the device, so solve time grows slowly with the prediction horizon until the GPU is fully occupied. Intermediate optimization variables stay in on-chip shared memory, and adjacent thread blocks, each holding a segment of the horizon, exchange boundary values point to point rather than through a grid-wide barrier. The library is header-only C++17/CUDA with zero-dependency Python bindings, and supports user-defined dynamics and composable constraints with exact projections.

**Paper:** B. Akbari and M. Greeff, [CUDA MPC: A GPU-Native Solver for Model Predictive Control](https://arxiv.org/abs/2608.03051), arXiv:2608.03051, 2026. See [Citation](#citation).

---

## Examples

Closed-loop simulations from [`examples/`](examples/) (C++) and [`python/examples/`](python/examples/) (Python). Rates are median solve frequencies on an NVIDIA GeForce RTX 3060 Laptop GPU; [Benchmarks](docs/benchmarks.md) lists all of them and how they are measured.

<table>
  <tr>
    <td align="center" width="50%">
      <strong>Multi-Branch MPC: Overtaking in Traffic, 4 MPCs in Parallel (Python)</strong><br/>
      <sub><code>N = 50</code> · <code>NX_BAR = 30</code> · <code>Box + OBCA (3 Nearest Cars)</code> · <code>4 Branches</code> · <strong>256 Hz</strong></sub><br/><br/>
      <img src="media/racing_overtake_homotopy_py.gif" alt="Multi-Branch MPC Overtaking in Traffic CUDA MPC" width="100%" />
    </td>
    <td align="center" width="50%">
      <strong>Multi-Branch MPC: Overtaking on a Curved Road, 4 MPCs in Parallel (Python)</strong><br/>
      <sub><code>N = 50</code> · <code>NX_BAR = 30</code> · <code>Box + LinearIneq + OBCA (3 Nearest Cars)</code> · <code>4 Branches</code> · <strong>224 Hz</strong></sub><br/><br/>
      <img src="media/racing_overtake_curved_homotopy_py.gif" alt="Multi-Branch MPC Overtaking on a Curved Road CUDA MPC" width="100%" />
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <strong>Learning the Map While Flying: a Neural Network as Constraint (Python)</strong><br/>
      <sub><code>N = 40</code> · <code>NX_BAR = 6</code> · <code>NeuralInequality (Learned Map) + Box + 2×L2Ball</code> · <code>4 Branches</code> · <strong>246 Hz</strong></sub><br/><br/>
      <img src="media/quad_learned_map_py.gif" alt="Quadrotor Learns the Map While Flying Neural Network CUDA MPC" width="100%" />
    </td>
    <td align="center" width="50%">
      <strong>Learning the Grip in the Rain: a Neural Network in the Dynamics (Python)</strong><br/>
      <sub><code>N = 150</code> · <code>NX_BAR = 11</code> · <code>NeuralDynamics (Learned Grip) + Nonlinear Costs + Box + NonlinearIneq</code> · <strong>153 Hz</strong></sub><br/><br/>
      <img src="media/racing_learned_grip_py.gif" alt="Race Car Learns the Tire Grip in the Rain Neural Network CUDA MPC" width="100%" />
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <strong>Autonomous Racing on a Hairpin Circuit (Python)</strong><br/>
      <sub><code>N = 150</code> · <code>NX_BAR = 10</code> · <code>Nonlinear Costs (path, progress) + Box + NonlinearIneq</code> · <strong>292 Hz</strong></sub><br/><br/>
      <img src="media/mpcc_racing_py.gif" alt="Autonomous Racing on a Hairpin Circuit CUDA MPC" width="100%" />
    </td>
    <td align="center" width="50%">
      <strong>Franka FR3 Follows a Curve Around a Moving Box, 7-DOF (Python)</strong><br/>
      <sub><code>N = 150</code> · <code>NX_BAR = 45</code> · <code>Nonlinear Cost (tool pose) + Box + 2×OBCA3D</code> · <strong>97 Hz</strong></sub><br/><br/>
      <img src="media/franka_taskspace_fk_py.gif" alt="Franka FR3 Follows a Curve Around a Moving Box CUDA MPC" width="100%" />
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <strong>Unitree G1 Humanoid Standing Backflip (360°) (Python)</strong><br/>
      <sub><code>N = 90</code> · <code>NX_BAR = 34</code> · <code>Box + NonlinearEq + AffineEq + 6×Complementarity + 4×VanishingQuadratic</code> · <strong>1,465 Hz</strong></sub><br/><br/>
      <img src="media/unitree_g1_backflip_py.gif" alt="Unitree G1 Humanoid Standing Backflip Contact CUDA MPC" width="100%" />
    </td>
    <td align="center" width="50%">
      <strong>Unitree G1 Humanoid Standing Frontflip (−360°) (Python)</strong><br/>
      <sub><code>N = 90</code> · <code>NX_BAR = 34</code> · <code>Box + NonlinearEq + AffineEq + 6×Complementarity + 4×VanishingQuadratic</code> · <strong>1,888 Hz</strong></sub><br/><br/>
      <img src="media/unitree_g1_frontflip_py.gif" alt="Unitree G1 Humanoid Standing Frontflip Contact CUDA MPC" width="100%" />
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <strong>Unitree G1 Humanoid Walking, 9-DOF (Python)</strong><br/>
      <sub><code>N = 60</code> · <code>NX_BAR = 56</code> · <code>Box + NonlinearEq + AffineEq + 12×Complementarity + 4×VanishingQuadratic + NonlinearIneq + LinearIneq</code> · <strong>142 Hz</strong></sub><br/><br/>
      <img src="media/unitree_g1_walk_py.gif" alt="Unitree G1 9-DOF Contact-Implicit Walking CUDA MPC" width="100%" />
    </td>
    <td align="center" width="50%">
      <strong>Unitree G1 Humanoid Box Pushing, 12-DOF (Python)</strong><br/>
      <sub><code>N = 60</code> · <code>NX_BAR = 65</code> · <code>Box + NonlinearEq + AffineEq + 4×SecondOrderCone + 9×Complementarity + 5×VanishingQuadratic + 2×NonlinearIneq + LinearIneq</code> · <strong>91 Hz</strong></sub><br/><br/>
      <img src="media/unitree_g1_box_push_py.gif" alt="Unitree G1 Contact-Implicit Box Pushing CUDA MPC" width="100%" />
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <strong>Franka FR3 Peg Pick-and-Insert, 7-DOF (Python)</strong><br/>
      <sub><code>N = 75</code> · <code>NX_BAR = 111</code> · <code>Box + 2×OBCA3D (6 Obstacles) + NonlinearEq + AffineEq + 2×VanishingQuadratic + SecondOrderCone</code> · <strong>94 Hz</strong></sub><br/><br/>
      <img src="media/franka_pick_and_insert_py.gif" alt="Franka FR3 Peg Pick-and-Insert CUDA MPC" width="100%" />
    </td>
    <td align="center" width="50%">
      <strong>3D Quadrotor Vertical Loop at 1.5 g (Python)</strong><br/>
      <sub><code>N = 100</code> · <code>NX_BAR = 17</code> · <code>Box</code> · <strong>2,392 Hz</strong></sub><br/><br/>
      <img src="media/quad_flip_circle_py.gif" alt="3D Quadrotor Circle with Flips CUDA MPC" width="100%" />
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <strong>3D Quadrotor + Inverted Pendulum (C++)</strong><br/>
      <sub><code>N = 240</code> · <code>NX_BAR = 21</code> · Unconstrained · <strong>6,192 Hz</strong></sub><br/><br/>
      <img src="media/quadpend.gif" alt="Quadrotor Inverted Pendulum 3D CUDA MPC" width="100%" />
    </td>
    <td align="center" width="50%">
      <strong>3D Rocket Powered-Descent Soft Landing (Python)</strong><br/>
      <sub><code>N = 100</code> · <code>NX_BAR = 9</code> · <code>Box + 2×AffineSOC + 2×L2Ball</code> · <strong>16,215 Hz</strong></sub><br/><br/>
      <img src="media/rocket_landing_py.gif" alt="3D Rocket Powered Descent CUDA MPC" width="100%" />
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <strong>3D Spacecraft Orbital Rendezvous &amp; Docking (Python)</strong><br/>
      <sub><code>N = 80</code> · <code>NX_BAR = 9</code> · <code>Box + AffineSOC + 3×LinearIneq + 2×L2Ball</code> · <strong>28,301 Hz</strong></sub><br/><br/>
      <img src="media/orbital_docking_py.gif" alt="3D Spacecraft Orbital Rendezvous and Docking CUDA MPC" width="100%" />
    </td>
    <td align="center" width="50%">
      <strong>10-Agent Swarm Antipodal Swap (C++)</strong><br/>
      <sub><code>N = 100</code> · <code>NX_BAR = 195</code> · <code>Box + SwarmCollision (45 Pairs)</code> · <strong>207 Hz</strong></sub><br/><br/>
      <img src="media/swarm.gif" alt="10-Agent Swarm CUDA MPC" width="100%" />
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <strong>High-Speed Drift Parking, Pacejka Tires (Python)</strong><br/>
      <sub><code>N = 90</code> · <code>NX_BAR = 32</code> · <code>Box + OBCA (3 Obstacles)</code> · <strong>2,367 Hz</strong></sub><br/><br/>
      <img src="media/drift_parking_py.gif" alt="High-Speed Drift Parking CUDA MPC" width="100%" />
    </td>
    <td align="center" width="50%">
      <strong>Truck + Trailer Reverse Parking (C++)</strong><br/>
      <sub><code>N = 600</code> · <code>NX_BAR = 43</code> · <code>Box + 2×OBCA</code> · <strong>594 Hz</strong></sub><br/><br/>
      <img src="media/truck_parking.gif" alt="Truck and Trailer Reverse Parking CUDA MPC" width="100%" />
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <strong>Curbside Parallel Parking (Python)</strong><br/>
      <sub><code>N = 200</code> · <code>NX_BAR = 30</code> · <code>Box + OBCA (3 Obstacles)</code> · <strong>7,308 Hz</strong></sub><br/><br/>
      <img src="media/parallel_parking_py.gif" alt="Python Parallel Parking OBCA CUDA MPC" width="100%" />
    </td>
    <td align="center" width="50%">
      <strong>Reverse Parking into a Rotated Bay (Python)</strong><br/>
      <sub><code>N = 1000</code> · <code>NX_BAR = 22</code> · <code>Box + OBCA (2 Rotated Obstacles)</code> · <strong>4,905 Hz</strong></sub><br/><br/>
      <img src="media/reverse_parking_rotated_py.gif" alt="Reverse Parking Rotated Obstacles OBCA CUDA MPC" width="100%" />
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <strong>Cart-Pole Swing-Up (C++)</strong><br/>
      <sub><code>N = 480</code> · <code>NX_BAR = 5</code> · Unconstrained · <strong>5,326 Hz</strong></sub><br/><br/>
      <img src="media/cartpole.gif" alt="Cart-Pole Swing-Up CUDA MPC" width="100%" />
    </td>
    <td align="center" width="50%">
      <strong>Inverted Pendulum Swing-Up (C++)</strong><br/>
      <sub><code>N = 480</code> · <code>NX_BAR = 3</code> · Unconstrained · <strong>41,473 Hz</strong></sub><br/><br/>
      <img src="media/pendulum.gif" alt="Inverted Pendulum Swing-Up CUDA MPC" width="100%" />
    </td>
  </tr>
</table>

---

## Quick Start

### Install

You need an NVIDIA GPU (compute capability 7.0+), CUDA Toolkit 11.8+ and a C++17 compiler. The Python package also needs Python 3.8+ and `nvcc` on `PATH`:

```bash
pip install cuda-mpc
```

If you do not have the CUDA Toolkit and your driver supports CUDA 13 (see `nvidia-smi`), pip can install `nvcc` too: `pip install "cuda-mpc[cuda13]"`.

Solvers are compiled for your GPU on first use, then cached.

For the examples, the C++ library or development, clone the repository (the C++ build needs CMake 3.18+):

```bash
git clone https://github.com/Robora-Lab/CUDA-MPC.git cuda_mpc && cd cuda_mpc
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=native && cmake --build build -j   # C++ examples
pip install -e .                                                                   # Python package
```

Check your setup with `python -m cuda_mpc`: it tests the GPU, driver and compilers, and solves a small example.

### Python

A rocket landing on a pad: write the dynamics as a few lines of CUDA, list the constraints (a glideslope, a thrust-tilt cone, maximum thrust and speed), and solve. The solver is compiled on first use and cached in `~/.cache/cuda_mpc_py`.

```python
import numpy as np
import cuda_mpc

rocket = cuda_mpc.ModelSpec(
    name="PointMassRocket", nx=6, nu=3,          # state (position, velocity), input thrust per unit mass
    state_names=["px", "py", "pz", "vx", "vy", "vz"], control_names=["Tx", "Ty", "Tz"],      # optional
    params_struct="float g = 9.81f;",
    dynamics_body="""
        dx[0] = x[3]; dx[1] = x[4]; dx[2] = x[5];
        dx[3] = u[0]; dx[4] = u[1]; dx[5] = u[2] - p.g;
    """,                                         # Jacobian: finite differences unless jacobian_body is given
)
i = rocket.idx                                   # i("pz") = 2: position in z = (x, u)
constraints = {                                  # the names are yours; a list works too
    "limits": cuda_mpc.Box(x_min=[-1e4, -1e4, 0, -1e4, -1e4, -1e4],                       # pz >= 0
                           u_min=[-1e4, -1e4, 3], u_max=[1e4, 1e4, 16]),                  # 3 <= Tz <= 16
    "glideslope": cuda_mpc.SecondOrderCone(iz=i("pz"), ix=i(["px", "py"]), slope=np.tan(np.radians(55))),
    "tilt": cuda_mpc.SecondOrderCone(iz=i("Tz"), ix=i(["Tx", "Ty"]), slope=np.tan(np.radians(25))),
    "thrust": cuda_mpc.L2Ball(indices=i(["Tx", "Ty", "Tz"]), radius=16.0),                # |T| <= 16
    "speed": cuda_mpc.L2Ball(indices=i(["vx", "vy", "vz"]), radius=18.0),                 # |v| <= 18
}

solver = cuda_mpc.compile_solver(rocket, N=100, constraints=constraints)          # compiled once, cached
solver.set_options(sqp_iterations=3, admm_iterations=250, dt=0.1, exit_tol=1e-4, rel_tol=1e-4, rho=40.0)
solver.set_cost(Q=[10, 10, 10, 1, 1, 1], R=[0.2, 0.2, 0.2], Q_terminal=[200, 200, 200, 50, 50, 50])
solver.set_reference([0, 0, 0, 0, 0, 0], u_ref=[0, 0, 9.81])                       # hover on the pad

u, stats = solver.solve(x_curr=[35, -25, 60, -4, 3, -8], u_prev=[0, 0, 9.81])
plan = solver.plan()                                                              # plan.x: N + 1 states, plan.u: N inputs
```

### C++

The same problem in C++. The library is header-only: include `cuda_mpc/cuda_mpc.cuh`.

```cpp
#include <cuda_mpc/cuda_mpc.cuh>

struct Rocket {
    static constexpr int NX = 6, NU = 3; // state (position, velocity), input thrust per unit mass
    struct Params { float g = 9.81f; };

    __host__ __device__ static void dynamics(const float* x, const float* u, float* dx, const Params& p) {
        dx[0] = x[3]; dx[1] = x[4]; dx[2] = x[5];
        dx[3] = u[0]; dx[4] = u[1]; dx[5] = u[2] - p.g;
    }
    __host__ __device__ static void jacobian(const float* x, const float* u, float* Jx, float* Ju, const Params& p) {
        cuda_mpc::finite_diff_jacobian<Rocket>(x, u, Jx, Ju, p); // or analytic derivatives
    }
};

// z = (px, py, pz, vx, vy, vz, Tx, Ty, Tz); each constraint is named by a struct derived from it
struct Glideslope : cuda_mpc::SecondOrderConeSet<Rocket, 2, 0, 1> {}; // ||(px, py)|| <= slope * pz
struct TiltLimit  : cuda_mpc::SecondOrderConeSet<Rocket, 8, 6, 7> {}; // ||(Tx, Ty)|| <= slope * Tz
struct MaxThrust  : cuda_mpc::L2BallSet<Rocket, 6, 7, 8> {};          // ||T|| <= radius
struct MaxSpeed   : cuda_mpc::L2BallSet<Rocket, 3, 4, 5> {};          // ||v|| <= radius
using Limits      = cuda_mpc::BoxSet<Rocket>;                         // x_min <= x <= x_max, u_min <= u <= u_max
using Constraints = cuda_mpc::CompositeConstraint<Rocket, Limits, Glideslope, TiltLimit, MaxThrust, MaxSpeed>;

int main() {
    cuda_mpc::MPCSolver<Rocket, Constraints> solver(100); // horizon N = 100

    cuda_mpc::SolverOptions opts;
    opts.sqp_iterations = 3; opts.admm_iterations = 250; opts.dt = 0.1f; opts.rho = 40.0f;
    opts.exit_tol = 1e-4f; opts.rel_tol = 1e-4f;
    solver.set_options(opts);

    cuda_mpc::Cost cost;
    cost.Q = {10, 10, 10, 1, 1, 1}; cost.R = {0.2f, 0.2f, 0.2f}; cost.Q_terminal = {200, 200, 200, 50, 50, 50};
    solver.set_cost(cost);

    Constraints::Params cp{};
    cp.get<Limits>().set_x_min({-1e4f, -1e4f, 0, -1e4f, -1e4f, -1e4f}); // pz >= 0
    cp.get<Limits>().set_u_min({-1e4f, -1e4f, 3});
    cp.get<Limits>().set_u_max({1e4f, 1e4f, 16});
    cp.get<Glideslope>().slope = tanf(55.0f * 3.14159265f / 180.0f);
    cp.get<TiltLimit>().slope  = tanf(25.0f * 3.14159265f / 180.0f);
    cp.get<MaxThrust>().radius = 16.0f;
    cp.get<MaxSpeed>().radius  = 18.0f;
    solver.set_constraint_params(cp);
    solver.set_reference({0, 0, 0, 0, 0, 0}, {0, 0, 9.81f}); // hover on the pad

    std::vector<float> x = {35, -25, 60, -4, 3, -8}, u = {0, 0, 9.81f};
    solver.solve(x, u, u);                               // u <- first input of the optimal plan
    cuda_mpc::TrajectoryView plan = solver.trajectory(); // plan.state(k), plan.input(k)
}
```

In a control loop, call `solve` once per step with the measured state: each solve starts from the previous plan, shifted by one step. The input applied last is the second argument; leave it out, `solve(x)`, if it was the one the last solve returned. `solver.last_stats()` (Python: `stats`) reports the outcome: `status` is `Converged`, `IterationLimit` or `NonFinite`, along with the iteration count, the primal and dual residuals and the solve time. On `NonFinite` (NaN or Inf), `solve` returns `u_prev` and resets the solver.

### Solver Options

`SolverOptions` in C++, keywords of `set_options` in Python (strings such as `warm_start="plan"`). In Python, options you do not give stay as they are:

| Option | Default | Meaning |
| --- | --- | --- |
| `sqp_iterations` | 2 | Linearizations of the dynamics and constraints per solve |
| `admm_iterations` | 200 | ADMM iterations per SQP iteration, at most |
| `dt` | 0.05 | Time step of the horizon (s) |
| `exit_tol`, `rel_tol` | 1e-3 | Stop ADMM once the residual is below `exit_tol + rel_tol` × its first value (0 for both: always run `admm_iterations`) |
| `sqp_tol` | 0 (off) | Stop SQP once ADMM has converged and the plan's largest relative change is at most `sqp_tol` (`stats` reports `sqp_iters_used` and `sqp_step`) |
| `rho` | 100 | ADMM penalty; `rho_x`, `rho_u`, `rho_global`, `rho_aux` set it per entry |
| `warm_start` | `Full` | `Full`: shift the previous plan and ADMM state · `Plan`: the plan only · `Off`: start every solve cold |
| `initial_guess` | `Zero` | First solve's plan: zeros, or `HoldState` (`x0` and `u_prev` at every node) |
| `preconditioning` | `Auto` | Diagonal scaling from the dynamics (`Dynamics`), none (`Off`), or `Auto` (the model's `USE_PRECONDITIONING`); `scaling` sets it explicitly |

### Changes Between Solves

Limits, obstacles, targets, weights and model parameters can change between any two solves without recompiling:

| To change | Python | C++ |
| --- | --- | --- |
| One constraint | `update_constraint("speed", radius=12.0)` | `cp.get<MaxSpeed>().radius = 12.0f; set_constraint_params(cp)` |
| One nonlinear cost | `update_cost("goal", params=[1.0, 2.0])` | `set_cost_params(params)` |
| Quadratic cost, target | `set_cost(Q, R)`, `set_reference(x_ref)` | `set_cost(cost)`, `set_reference(x_ref)` |
| Model parameters, e.g. a mass | `set_model_params(g=1.62)` | `set_model_params(params)` |
| The start: forget the last plan | `reset()` | `reset()` |

The names `"speed"` and `"goal"` are those of the dicts given to `compile_solver(..., constraints={...}, costs={...})`. With a list, give the position: `update_constraint(4, radius=12.0)`.

---

## Cost Function

The cost describes the goal of the plan. It is the sum of two parts, and you can use either or both:

```math
\sum_{k=1}^{N} \Big( \underbrace{\tfrac12 \lVert x_k - x^{\mathrm{ref}} \rVert_{Q}^2 + \tfrac12 \lVert u_{k-1} - u^{\mathrm{ref}} \rVert_{R}^2 + \tfrac12 \lVert u_{k-1} - u_{k-2} \rVert_{W_{du}}^2}_{\text{quadratic}} + \underbrace{L(x_k, u_{k-1})}_{\text{nonlinear}} \Big)
```

| Cost | C++ API | Python API | Form |
| --- | --- | --- | --- |
| Quadratic | `solver.set_cost(cost)` | `solver.set_cost(Q, R, Q_terminal, Wdu)` | weighted distance of `x` and `u` to a reference, and change of `u` |
| Nonlinear: sum of squares | `NonlinearLeastSquaresCost<Model, R>` | `cuda_mpc.NonlinearCost(rows, r_body, weights, params, jacobian_body)` | `1/2 * sum_i weights[i] * r_i(x, u)^2` |
| Nonlinear: any smooth function | `ScalarNonlinearCost<Model, F>` | `cuda_mpc.ScalarNonlinearCost(eval_body, grad_body, hessian_body, reg, params)` | `L(x, u)` |
| Several nonlinear costs | `CompositeCost<Model, Cs...>` | `costs=[c1, c2, ...]` | their sum |

**Quadratic cost.** Each state and input is compared with a reference. `Q_terminal` weighs the last state, and `Wdu` the change of the input from one step to the next:

```python
solver.set_cost(Q=[10.0, 1.0], R=[0.1], Q_terminal=[50.0, 5.0], Wdu=[0.01])
solver.set_reference([1.0, 0.0])
```

**Nonlinear cost.** A function of `x`, `u` and parameters `p`, written as a few lines of CUDA, such as the distance of a robot arm's hand to a point:

```python
# Hand of a two-link arm at the point (p[0], p[1]); the joint angles are up to the solver
hand = cuda_mpc.NonlinearCost(
    rows=2,
    r_body="r[0] = cosf(x[0]) + 0.8f * cosf(x[0] + x[1]) - p[0];"
           "r[1] = sinf(x[0]) + 0.8f * sinf(x[0] + x[1]) - p[1];",
    weights=[25.0, 25.0], params=[1.2, 0.7])

solver = cuda_mpc.compile_solver(arm, N=25, constraints=constraints, costs=[hand])
solver.set_cost(Q=[0.0, 0.0, 0.3, 0.3], R=[0.1, 0.1])    # added to the nonlinear cost: here only damping
```

- **Same speed per iteration.** A nonlinear cost is approximated by a quadratic one once per SQP iteration, together with the dynamics. The ADMM iterations stay the same, and a solver without nonlinear costs is compiled without this code.
- **Derivatives are optional.** Without them the GPU uses finite differences.
- **Changes between solves.** `set_cost`, `set_reference` and `set_cost_params` change weights and targets without recompiling. All of them can also differ [per node](#per-node-values).

In C++ a nonlinear cost is a template argument of the solver. All options and the math are in [`docs/cost.md`](docs/cost.md).

---

## Constraints

List constraints in Python, or combine them with `CompositeConstraint<Model, ...>` in C++. Each one is projected exactly (the complementarity constraints are nonconvex: their projection picks the closest of the set's pieces), and its parameters (box bounds, obstacle positions, cone slopes, radii, ...) can change between solves with `set_constraint_params` without recompiling.

| Constraint | C++ API | Python API | Form |
| --- | --- | --- | --- |
| Box bounds | `BoxConstraint<Model>` / `BoxSet<Model>` | `cuda_mpc.Box(x_min, x_max, u_min, u_max)` | `x_min <= x <= x_max`, `u_min <= u <= u_max`; the same for [extra optimization variables](#extra-optimization-variables) |
| Linear inequalities | `LinearInequalitySet<Model, N_ROWS>` | `cuda_mpc.LinearInequality(A, b)` | `A z <= b` |
| Affine equalities | `AffineEqualitySet<Model, N_ROWS>` | `cuda_mpc.AffineEquality(C, d)` | `C z = d` |
| Euclidean ball | `L2BallSet<Model, IDX...>` | `cuda_mpc.L2Ball(indices, radius, center)` | `\|\|z[indices] - center\|\|_2 <= radius` |
| Second-order cone | `SecondOrderConeSet<Model, IZ, IX...>` | `cuda_mpc.SecondOrderCone(iz, ix, slope, offset)` | `\|\|z[ix]\|\|_2 <= slope * (z[iz] - offset)` |
| General second-order cone | `AffineSecondOrderConeSet<Model, IT, IU...>` | `cuda_mpc.AffineSecondOrderCone(A, b, c, d)` | `\|\|A z + b\|\|_2 <= c^T z + d` |
| General nonlinear inequalities | `NonlinearInequalitySet<Model, G>` | `cuda_mpc.NonlinearInequality(rows, g_body, params, jacobian_body)` | `g(z) <= 0`, linearized once per SQP iteration |
| General nonlinear equalities | `NonlinearEqualitySet<Model, G>` | `cuda_mpc.NonlinearEquality(rows, g_body, params, jacobian_body)` | `g(z) = 0`, linearized once per SQP iteration |
| Complementarity | `ComplementaritySet<Model, IA, IB>` | `cuda_mpc.Complementarity(ia, ib)` | `0 <= z[ia] ⊥ z[ib] >= 0` |
| Affine complementarity | `AffineComplementaritySet<Model, IS, IX...>` | `cuda_mpc.AffineComplementarity(is_idx, ix, a, b)` | `0 <= z[is] ⊥ (z[is] + a^T z[ix] + b) >= 0` |
| Mode switch | `SwitchComplementaritySet<Model, IS, N_G, N_R, IDX...>` | `cuda_mpc.SwitchComplementarity(is_idx, ir, ig, cone_slope)` | `(z[is] = 0, z[ig] = 0)` or `(z[ir] = 0, \|\|z[ig]\|\|_2 <= M z[is])` |
| Vanishing quadratic | `VanishingQuadraticSet<Model, IS, IDX...>` / `SoftVanishingQuadraticSet<Model, IS, IDX...>` | `cuda_mpc.VanishingQuadratic(is_idx, indices, radius, center, direction, penalty)` | `z[is] >= 0, z[is] (\|\|z[indices] - center\|\|^2 - radius^2) <= 0`; with `penalty`, `<= sigma` at cost `penalty * sigma` |
| Obstacle avoidance (OBCA) | `OBCAConstraint<Model, N_OBS, IX, IY, ITHETA>` | `cuda_mpc.OBCA(n_obs, pose, obs_min, obs_max, ego_g, d_min, obs_theta)` | Ego box with pose `(z[IX], z[IY], z[ITHETA])` keeps distance `>= d_min` from each rectangular obstacle |
| 3D obstacle avoidance (OBCA3D) | `OBCA3DConstraint<Model, N_OBS, Pose>` | `cuda_mpc.OBCA3D(n_obs, pose, obs_min, obs_max, ego_g, d_min, obs_rot)` | Box-shaped body (quadcopter, gripper) with a pose from its states or from forward kinematics keeps distance `>= d_min` from each rotated box obstacle |
| Multi-agent collision | `MultiAgentCollisionConstraint<Model, N_AGENTS, HILDRETH_SWEEPS>` | `cuda_mpc.SwarmCollision(n_agents, radius, epsilon, hildreth_sweeps, hildreth_tol)` | Pairwise `\|\|p_i - p_j\|\|_2 >= 2 * radius + epsilon` |
| Combination | `CompositeConstraint<Model, Cs...>` | `constraints=[c1, c2, ...]` | Intersection of the listed sets; custom C++ constraint structs are also accepted |

In C++, name each constraint with a struct derived from it, as `Glideslope` and `TiltLimit` above. `cp.get<Name>()` then finds its parameters wherever it is in the list, even when two constraints are of the same kind.

All indices refer to the stage vector `z = (x_k, u_{k-1})`, with `NX_BAR = NX + NU` entries. [`docs/constraints.md`](docs/constraints.md) describes every parameter of every constraint.

---

## Per-Node Values

A *node* is one time step of the horizon: node 0 is the present state, node `N` the last one. By default the cost and the constraints are the same at every node. Both can also change along the horizon: a reference that moves, a higher weight at the end, an obstacle that drives past, or a constraint that holds only at some nodes.

| Per node | Python | C++ | Back to one value |
| --- | --- | --- | --- |
| **Cost:** reference | `set_reference_trajectory(x_ref, u_ref)` | the same | `set_reference(x_ref, u_ref)` |
| **Cost:** quadratic weights | `set_stage_cost(Q, R)` | the same | `clear_stage_cost()` |
| **Cost:** nonlinear cost parameters | `set_stage_cost_params(...)` | the same | `clear_stage_cost_params()` |
| **Cost:** nodes where a nonlinear cost counts | `cost.at_nodes(nodes)`, `set_stage_cost_mask(mask)` | `set_stage_cost_mask(bits)` | `clear_stage_cost_mask()` |
| **Constraints:** parameters, box bounds included | `set_stage_constraint_params(...)` | the same | `clear_stage_constraint_params()` |
| **Constraints:** nodes where a constraint holds | `constraint.at_nodes(nodes)`, `set_stage_constraint_mask(mask)` | `set_stage_constraint_mask(bits)` | `clear_stage_constraint_mask()` |

```python
# Cost: follow a moving target
solver.set_reference_trajectory(x_ref)                                         # shape (N + 1, NX)

# Constraints: a gate to pass in the second half, and a full stop at the end
constraints = {
    "gate": cuda_mpc.LinearInequality(A=A_gate, b=b_gate).at_nodes(range(N // 2, N + 1)),
    "stop": cuda_mpc.AffineEquality(C=C_rest, d=d_rest).at_nodes([N]),
}
```

Arrays have `N + 1` rows, one per node. All of it can change between solves without recompiling. While none of it is set, the solver runs its default kernels at full speed. More examples and the details are in [`docs/per_node.md`](docs/per_node.md).

---

## Extra Optimization Variables

You can add extra optimization variables on top of the state `x` and the input `u`. The solver optimizes them together with `x` and `u`, and what they stand for is up to you. Some examples are a safety distance, the time a move takes, or the slack of a soft limit.

There are two kinds:

| | One value for the whole plan | One value per time step |
| --- | --- | --- |
| Number of them | `n_global` | `n_aux` |
| Name in your code | `glob[0]`, `glob[1]`, ... | `aux[0]`, `aux[1]`, ... |
| May appear in | dynamics, cost, constraints | cost, constraints |
| Examples | safety distance, final time, an unknown parameter | slack of a soft limit |

This example uses one as the slack `s` of a soft limit. A cart should stay below 0.3 m but starts at 0.6 m, so the limit may be exceeded by `s`, at a cost:

```python
cart = cuda_mpc.ModelSpec(
    name="SoftCart", nx=2, nu=1, n_aux=1,                  # aux[0] = s, the slack
    dynamics_body="dx[0] = x[1]; dx[1] = u[0];")

constraints = [
    cuda_mpc.Box(u_min=[-2.0], u_max=[2.0], aux_min=[0.0]),                      # s >= 0
    cuda_mpc.NonlinearInequality(rows=1, g_body="g[0] = x[0] - aux[0] - 0.3f;"),  # x[0] <= 0.3 + s
]
solver = cuda_mpc.compile_solver(cart, N=30, constraints=constraints)
solver.set_options(dt=0.05, sqp_iterations=3, admm_iterations=500, rho=50.0)
solver.set_cost(Q=[2.0, 0.5], R=[0.1], Q_aux=[200.0])      # Q_aux: cost of the slack

u, stats = solver.solve([0.6, 0.0], u_prev=[0.0])
s = solver.predicted_aux()                                 # 0.3 at first, 0 once the cart is back
```

- **Solved together with the rest.** The time steps agree on a global variable within the ADMM iterations. A solver without extra optimization variables is compiled without this code.
- **More examples.** A drone [flies between moving obstacles](python/examples/quad_safety_bubble_py.py) with the largest safety bubble that fits along its plan, and another [lands on a moving platform](python/examples/quad_moving_intercept_py.py) in the shortest time.

In C++ the numbers are members of the model, `N_GLOBAL` and `N_AUX`. Complete programs in Python and C++, for a soft limit, the shortest time and the largest distance, are in [`docs/extra_vars.md`](docs/extra_vars.md).

---

## Multi-Branch MPC

Multi-Branch MPC solves the same MPC problem from several starting plans in parallel on the GPU and applies the best result. Each of these parallel solves is called a *branch*.

This helps when a problem has more than one locally optimal solution, such as passing an obstacle on the left or on the right. A single solve finds only the solution near its starting plan, which may be a poor one. Several branches can find different solutions, and the solver picks the feasible one with the lowest cost. Set the number of branches with `num_branches`:

```python
solver = cuda_mpc.compile_solver(model, N=56, constraints=constraints, num_branches=3)
# ... options, cost and reference as usual ...
solver.set_branch_seed_trajectory(1, plan_left)    # rough plans to start from, shape (N + 1, NX)
solver.set_branch_seed_trajectory(2, plan_right)

u, stats = solver.solve(x, u)                      # stats["best_branch"]: which one won
```

- **The same problem.** All branches have the same model, cost and constraints. Starting plans are only guesses.
- **A checked winner.** The GPU checks every branch on the nonlinear dynamics and constraints and takes the cheapest feasible one.
- **Time per solve.** The branches run side by side on GPU cores that one solve leaves partly idle, and by default the solve does not wait for the slower ones. [Measured times](docs/multi_branch.md#speed) for 1 to 8 branches are in the docs.

`solve_batch` uses the branches for `K` separate problems instead, such as several robots. In C++ the solver is `MultiBranchMPCSolver<Model, Constraints> solver(N, K)`. Everything else is in [`docs/multi_branch.md`](docs/multi_branch.md).

---

## Neural Networks

A small neural network can be a part of the problem where a formula is missing but data is available:

| The network knows | Use it as | Class |
| --- | --- | --- |
| how good a state is, e.g. the critic of a trained policy | a cost | `NeuralCost` |
| how far away the obstacles are | a constraint | `NeuralInequality` |
| what the model gets wrong, e.g. grip or wind | a correction that is added to the dynamics | `NeuralDynamics` |

```python
net = cuda_mpc.TinyMLP.from_torch(torch_net)                                 # or only the sizes, without PyTorch
constraints["clear"] = cuda_mpc.NeuralInequality(net, inputs=[0, 1], margin=0.3)   # net(x, y) >= 0.3 m
solver = cuda_mpc.compile_solver(model, N=50, constraints=constraints)

solver.update_weights(new_weights)                                           # between solves, without recompiling
```

New weights can come straight from GPU memory, so a network can keep learning while it controls the robot. Everything else is in [`docs/neural.md`](docs/neural.md).

---

## Running the Examples and Tests

```bash
./build/examples/example_rocket --config examples/rocket/config.yaml --log-dir logs/rocket   # any of the 8 C++ examples
python3 python/examples/orbital_docking_py.py --gif media/orbital_docking_py.gif           # any of the 21 Python examples
python3 tests/run_all_tests.py                                                              # build and run the whole test suite on the GPU
python3 scripts/generate_gifs.py                                                            # re-render the 8 C++ GIFs into media/
```

The C++ examples are `pendulum`, `cartpole`, `truck`, `truck_parking`, `quadpend`, `car_parking`, `swarm` and `rocket`, each with a `config.yaml`. GIFs need `pip install matplotlib pandas pillow scipy` (and `ffmpeg` for the best quality).

### Using CUDA MPC in Your CMake Project

```cmake
add_subdirectory(cuda_mpc)
target_link_libraries(my_controller PRIVATE cuda_mpc::cuda_mpc)
target_compile_options(my_controller PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math --ftz=true>)  # recommended
```

With plain `nvcc`: `nvcc -std=c++17 -O3 --expt-relaxed-constexpr --use_fast_math --ftz=true -I cuda_mpc/include ...`.

---

## Repository Structure

```text
include/cuda_mpc/      Header-only library: solver.cuh (MPCSolver), cost.cuh (nonlinear costs), common.cuh (options, stats),
  constraints/         one file per kind: box, linear, ball, cone, nonlinear, complementarity, OBCA, swarm; composite combines them
  kernels/             linearization, trajectory and fused ADMM kernels
python/cuda_mpc/       Python package: ModelSpec, constraint specs, nonlinear cost specs, cached nvcc compiler
python/examples/       21 Python examples
examples/              8 C++ examples (main.cu, config.yaml, animate.py) and shared helpers
docs/benchmarks.md     Solve rate of every example, and how it is measured
docs/cost.md           Cost function: quadratic cost, nonlinear costs, changing them between solves
docs/constraints.md    Every constraint parameter
docs/per_node.md       Costs and constraints that change along the horizon
docs/extra_vars.md     Extra optimization variables: soft limits, the shortest time, the largest distance
docs/python_functions.md   Dynamics, constraints and costs as Python functions
docs/multi_branch.md   Multi-Branch MPC: solving from several starting plans at once, and solve_batch
docs/gpu_arrays.md     solve_device: states, references and plans in GPU memory, e.g. PyTorch tensors
docs/neural.md         Neural networks as costs, constraints and dynamics, with weights that change at any time
tests/                 C++ and Python tests; run_all_tests.py runs them all
scripts/               generate_gifs.py, and generate_docs_assets.py for the documentation website
media/                 Example GIFs
.github/workflows/     CI: compile-only build of the examples and tests
```

## Citation

CUDA MPC is described in the following paper. If you use this software or build on it in your research, please cite it:

> B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control," *arXiv preprint arXiv:2608.03051*, 2026.

```bibtex
@misc{akbari2026cudampcgpunativesolver,
  title         = {CUDA MPC: A GPU-Native Solver for Model Predictive Control},
  author        = {Babak Akbari and Melissa Greeff},
  year          = {2026},
  eprint        = {2608.03051},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2608.03051}
}
```

GitHub's **"Cite this repository"** button (from [`CITATION.cff`](CITATION.cff)) provides the same reference in APA and BibTeX.

## License

MIT License, see [LICENSE](LICENSE).
