# Extra optimization variables

You can add extra optimization variables on top of the state `x` and the input `u`. The solver optimizes them together with `x` and `u`, and what they stand for is up to you. Some examples are a safety distance, the time a move takes, or the slack of a soft limit.

![A drone flies between moving obstacles with the largest safety bubble](../media/quad_safety_bubble_py.gif)

*The [safety bubble example](../python/examples/quad_safety_bubble_py.py). The radius of the bubble is an extra optimization variable: the solver finds the largest one that fits along the whole plan. In the [landing example](../python/examples/quad_moving_intercept_py.py), the extra optimization variable is the time until touchdown.*

- [Which variable do I need?](#which-variable-do-i-need)
- [Soft limit](#soft-limit)
- [Shortest time](#shortest-time)
- [Largest distance](#largest-distance)
- [Where each variable can be used](#where-each-variable-can-be-used)
- [C++](#c)
- [Tuning](#tuning)
- [When something goes wrong](#when-something-goes-wrong)
- [How it works](#how-it-works)

## Which variable do I need?

| The unknown | Use | In your code |
| --- | --- | --- |
| changes at every step and moves the system, e.g. a force | an input: count it in `nu` | `u[i]` |
| is one value for the whole plan, e.g. the time a move takes | a **global variable**: `n_global` | `glob[i]` |
| changes at every step but does not move the system, e.g. the excess over a soft limit | an **auxiliary variable**: `n_aux` | `aux[i]` |

Global variables may appear in the dynamics, the cost and the constraints. Auxiliary variables may appear in the cost and the constraints, but not in the dynamics: leaving them out there is what makes them cheaper than inputs.

Both work with every constraint, with [nonlinear costs](cost.md#nonlinear-costs) and with [Multi-Branch MPC](multi_branch.md). The next three sections are complete programs, from the simplest to the most general.

## Soft limit

*One auxiliary variable.* A cart should stay below `x[0] = 0.3`, but the measured position is already 0.6. No plan can satisfy the limit, so make it soft: allow an excess `s >= 0` at every step, and make it expensive:

```math
\min_{x,\,u,\,s} \;\; \sum_{k=1}^{N} \ell_k(x_k, u_{k-1}) + \tfrac12 \, Q_{\mathrm{aux}} \, s_k^2
\qquad \text{s.t.} \quad p_k - s_k \le 0.3, \quad s_k \ge 0,
```

where $p_k$ is the position, `x[0]` at step $k$, and $\ell_k$ the [quadratic cost](cost.md#quadratic-cost) of the state and the input.

```python
import numpy as np
import cuda_mpc

cart = cuda_mpc.ModelSpec(
    name="SoftCart", nx=2, nu=1, n_aux=1,                  # aux[0] = s
    dynamics_body="dx[0] = x[1]; dx[1] = u[0];",
)

A = np.zeros((1, cart.nx_bar))
A[0, 0], A[0, cart.aux_idx(0)] = 1.0, -1.0                 # x[0] - s <= 0.3

constraints = [
    cuda_mpc.Box(u_min=[-2.0], u_max=[2.0], aux_min=[0.0]),
    cuda_mpc.LinearInequality(A=A, b=[0.3]),
]
solver = cuda_mpc.compile_solver(cart, N=30, constraints=constraints)
solver.set_options(dt=0.05, sqp_iterations=3, admm_iterations=500, rho=50.0)
solver.set_cost(Q=[2.0, 0.5], R=[0.1], Q_terminal=[5.0, 1.0], Q_aux=[200.0])
solver.set_reference([0.0, 0.0])

u, stats = solver.solve([0.6, 0.0], [0.0])
s = solver.predicted_aux()[:, 0]                           # one value per step: 0.3 at first, 0 at the end
```

`Q_aux` is the price of the excess. A higher price brings the cart back sooner. Once it is back, `s` is zero and the limit holds as usual.

## Shortest time

*One global variable, in the dynamics.* A cart should move 1 m and stop as fast as it can, with an acceleration of at most 1 m/s². The best answer is known: full throttle for one second, full brake for one second, so `T = 2`.

The horizon has a fixed number of steps. Let it run over `tau` from 0 to 1 and multiply the dynamics by `T`, the time the move takes:

```math
\min_{x,\,u,\,T} \;\; 20 \, T
\qquad \text{s.t.} \quad \frac{dx}{d\tau} = T \, f(x, u), \quad x(0) = (0, 0), \quad x(1) = (1, 0), \quad |u| \le 1
```

A very small weight on the input is added below.

```python
import numpy as np
import cuda_mpc

cart = cuda_mpc.ModelSpec(
    name="MinTimeCart", nx=2, nu=1, n_global=1,            # glob[0] = T
    exact_rk4_jacobian=True,
    dynamics_body="""
        const float T = glob[0];
        dx[0] = T * x[1];                                  // position
        dx[1] = T * u[0];                                  // velocity
    """,
)

N = 40
constraints = [
    cuda_mpc.Box(u_min=[-1.0], u_max=[1.0], global_min=[0.4], global_max=[10.0]),
    cuda_mpc.AffineEquality(C=np.eye(2, cart.nx_bar), d=[1.0, 0.0]).at_nodes([N]),   # at 1 m, at rest
]
time_cost = cuda_mpc.ScalarNonlinearCost(                  # adds up to 20 * T over the N steps
    eval_body="cost = p[0] * glob[0];",
    grad_body="g[GLOBAL_OFFSET] = p[0];",
    params=[20.0 / N], reg=20.0 / N,
)

solver = cuda_mpc.compile_solver(cart, N=N, constraints=constraints, costs=[time_cost])
solver.set_options(dt=1.0 / N, sqp_iterations=20, admm_iterations=1000, rho=80.0,
                   exit_tol=1e-4, sqp_tol=1e-3)
solver.set_cost(Q=[0.0, 0.0], R=[1e-3])
solver.set_reference([1.0, 0.0])

plan = np.zeros((N + 1, cart.nx_bar))                      # a rough first plan: constant speed, T = 3
plan[:, 0] = np.linspace(0.0, 1.0, N + 1)
plan[:, 1] = 1.0 / 3.0
plan[:, cart.global_idx(0)] = 3.0
solver.set_initial_trajectory(plan)

u, stats = solver.solve([0.0, 0.0], [0.0])
T = solver.predicted_global()[0]                           # 2.00
```

![Full throttle for one second, then full brake: the cart stops at 1 m after 2 seconds](assets/shortest_time.svg)

*The solution: the cart stops at 1 m after two seconds.*

Three details matter here:

- **The cost counts at every step.** Each of the `N` steps adds `20 / N * T`, so together they add `20 * T`. Dividing by `N` keeps the total the same when you change the horizon.
- **`reg` calms the search.** It keeps `T` near its last value from one SQP iteration to the next, and has no effect on the result once `T` stops changing. The weight per step, here `20 / N`, is a good first value.
- **The first plan matters.** Without one, `T` starts at zero, where time stands still and the input has no effect. The solver may then stop at a `T` that is far too long. In a control loop only the first solve needs this, since later solves start from the previous plan.

## Largest distance

*One global variable, in the constraints.* A robot drives between two posts and should stay as far from both as it can. The distance `d` that it keeps along the whole plan is the global variable:

```math
\min_{x,\,u,\,d} \;\; \sum_{k=1}^{N} \ell_k(x_k, u_{k-1}) \; - \; w \, d
\qquad \text{s.t.} \quad \lVert p_k - c_j \rVert \ge r + d \quad \text{for every step } k \text{ and post } j,
```

where $p_k$ is the position of the robot, $c_j$ the center of post $j$ and $r$ its radius.

The posts are 2 m apart and have a radius of 0.3 m, so the best possible answer is `d = 0.7`, through the middle of the gap:

```python
import numpy as np
import cuda_mpc

robot = cuda_mpc.ModelSpec(
    name="GapRobot", nx=4, nu=2, n_global=1,               # glob[0] = d
    dynamics_body="dx[0] = x[2]; dx[1] = x[3]; dx[2] = u[0]; dx[3] = u[1];",
)

N, w = 40, 10.0
constraints = [
    cuda_mpc.Box(u_min=[-4.0, -4.0], u_max=[4.0, 4.0], global_min=[0.0], global_max=[2.0]),
    cuda_mpc.NonlinearInequality(                          # radius + d - distance <= 0, for both posts
        rows=2,
        g_body="""
            g[0] = p[4] + glob[0] - sqrtf(sq(x[0] - p[0]) + sq(x[1] - p[1]) + 1e-6f);
            g[1] = p[4] + glob[0] - sqrtf(sq(x[0] - p[2]) + sq(x[1] - p[3]) + 1e-6f);
        """,
        params=[2.0, 1.2,  2.0, -0.8,  0.3],               # post 1, post 2, their radius
    ),
]
reward = cuda_mpc.ScalarNonlinearCost(                     # adds up to -w * d over the N steps
    eval_body="cost = -p[0] * glob[0];",
    grad_body="g[GLOBAL_OFFSET] = -p[0];",
    params=[w / N], reg=w / N,
)

solver = cuda_mpc.compile_solver(robot, N=N, constraints=constraints, costs=[reward])
solver.set_options(dt=0.1, sqp_iterations=20, admm_iterations=1000, rho=20.0, sqp_tol=1e-3)
solver.set_cost(Q=[1.0, 1.0, 0.1, 0.1], R=[0.1, 0.1], Q_terminal=[20.0, 20.0, 5.0, 5.0])
solver.set_reference([4.0, 0.0, 0.0, 0.0])

u, stats = solver.solve([0.0, 0.0, 0.0, 0.0], [0.0, 0.0])
d = solver.predicted_global()[0]                           # 0.70
```

One tight spot limits `d`, so the solver moves the whole plan to widen it. This is a *best worst case*. A separate distance per step could not express it, because every step would only look after itself.

## Where each variable can be used

| Place | Global variable | Auxiliary variable |
| --- | --- | --- |
| `dynamics_body` | `glob[i]` | not available |
| Your functions in nonlinear costs and constraints | `glob[i]` | `aux[i]` |
| `Box`: bounds | `global_min`, `global_max` | `aux_min`, `aux_max` |
| Constraints with matrices or indices | column `model.global_idx(i)` | column `model.aux_idx(i)` |
| `set_cost`: quadratic weight | `Q_global`, for the whole horizon | `Q_aux`, for every step |
| `set_reference`: target of that weight | `global_ref` | `aux_ref` |
| `set_options`: ADMM penalty | `rho_global` | `rho_aux` |
| Names (optional) | `global_names=["T"]`, then `model.idx("T")` | `aux_names=["s"]`, then `model.idx("s")` |
| Result | `solver.plan().glob` or `predicted_global()` | `solver.plan().aux` or `predicted_aux()`, one row per step |
| Result of one branch | `solver.branch_global(b)` | in `solver.branch_trajectory(b)` |

**Derivatives.** Without a `jacobian_body`, the solver finds the derivatives by `glob` with finite differences, like all others. If you write one, set them too: the derivative of `dx[r]` by `glob[i]` goes into `Ju[r * NU_JAC + NU_CTRL + i]`.

## C++

The idea is the same. The main difference is that C++ has no names `glob` and `aux`: the extra optimization variables follow the inputs in one array.

```text
model      NU = NU_CTRL + N_GLOBAL + N_AUX         NU counts all of them
dynamics   u = (inputs, global)                    u[NU_CTRL + i] is global variable i
elsewhere  w = (state, inputs, global, auxiliary)  w[GLOBAL_OFFSET + i], w[AUX_OFFSET + i]
```

`GLOBAL_OFFSET` and `AUX_OFFSET` are members of `cuda_mpc::ModelTraits<Model>`. The array `w` is what the functions of nonlinear costs and constraints receive, and what the columns of constraint matrices refer to.

| | Global variable | Auxiliary variable |
| --- | --- | --- |
| Number, in the model | `N_GLOBAL` | `N_AUX` |
| Bounds, `BoxSet` parameters | `set_global_min({...})`, `set_global_max({...})` | `set_aux_min({...})`, `set_aux_max({...})` |
| Quadratic weight, `Cost` | `Q_global` | `Q_aux` |
| Target, `set_reference(x, u, global, aux)` | third argument | fourth argument |
| ADMM penalty, `SolverOptions` | `rho_global` | `rho_aux` |
| Result | `solver.predicted_global()`, or `plan.global()` | `plan.aux(k)` |

Here `plan` is `solver.trajectory()`. Row `k` of a plan holds the state at step `k` and the input and auxiliary variables that lead to it, so these start at `k = 1`.

### Soft limit in C++

```cpp
#include <cstdio>
#include <cuda_mpc/cuda_mpc.cuh>

struct SoftCart {
    static constexpr int NX = 2, NU_CTRL = 1, N_AUX = 1;   // position and velocity, force, excess s
    static constexpr int NU = NU_CTRL + N_AUX;             // NU counts all of them
    struct Params {};
    __host__ __device__ static void dynamics(const float* x, const float* u, float* dx, const Params&) {
        dx[0] = x[1];
        dx[1] = u[0];
    }
    __host__ __device__ static void jacobian(const float* x, const float* u, float* Jx, float* Ju, const Params& p) {
        cuda_mpc::finite_diff_jacobian<SoftCart>(x, u, Jx, Ju, p);
    }
};

struct Limits    : cuda_mpc::BoxSet<SoftCart> {};
struct SoftLimit : cuda_mpc::LinearInequalitySet<SoftCart, 1> {};
using Constraints = cuda_mpc::CompositeConstraint<SoftCart, Limits, SoftLimit>;

int main() {
    const int N = 30;
    cuda_mpc::MPCSolver<SoftCart, Constraints> solver(N);

    cuda_mpc::SolverOptions opts;
    opts.dt = 0.05f; opts.sqp_iterations = 3; opts.admm_iterations = 500;
    opts.rho = 50.0f; opts.exit_tol = 1e-3f; opts.rel_tol = 1e-3f;
    solver.set_options(opts);

    cuda_mpc::Cost cost;
    cost.Q = {2.0f, 0.5f}; cost.R = {0.1f}; cost.Q_terminal = {5.0f, 1.0f};
    cost.Q_aux = {200.0f};                                 // makes the excess expensive
    solver.set_cost(cost);
    solver.set_reference({0.0f, 0.0f});

    Constraints::Params cp{};
    cp.get<Limits>().set_u_min({-2.0f});
    cp.get<Limits>().set_u_max({2.0f});
    cp.get<Limits>().set_aux_min({0.0f});                  // s >= 0
    cp.get<SoftLimit>().set_row(0, {1.0f, 0.0f, 0.0f, -1.0f}, 0.3f);   // (x0, x1, u0, s): x0 - s <= 0.3
    solver.set_constraint_params(cp);

    std::vector<float> u = solver.solve({0.6f, 0.0f}, {0.0f});
    cuda_mpc::TrajectoryView plan = solver.trajectory();
    for (int k = 1; k <= N; ++k)
        std::printf("x0 = %.3f  s = %.3f\n", plan.state(k)[0], plan.aux(k)[0]);   // s: 0.3 at first, 0 at the end
}
```

### Shortest time in C++

The time cost is a struct, and the solver takes it as a template argument:

```cpp
#include <cstdio>
#include <cuda_mpc/cuda_mpc.cuh>

struct MinTimeCart {
    static constexpr int NX = 2, NU_CTRL = 1, N_GLOBAL = 1;   // position and velocity, acceleration, T
    static constexpr int NU = NU_CTRL + N_GLOBAL;
    static constexpr bool EXACT_RK4_JACOBIAN = true;
    struct Params {};
    __host__ __device__ static void dynamics(const float* x, const float* u, float* dx, const Params&) {
        const float T = u[NU_CTRL];                           // global variables follow the inputs in u
        dx[0] = T * x[1];
        dx[1] = T * u[0];
    }
    __host__ __device__ static void jacobian(const float* x, const float* u, float* Jx, float* Ju, const Params& p) {
        cuda_mpc::finite_diff_jacobian<MinTimeCart>(x, u, Jx, Ju, p);
    }
};

struct TimeCost {                                             // adds up to weight * T over the N steps
    static constexpr int T = cuda_mpc::ModelTraits<MinTimeCart>::GLOBAL_OFFSET;   // where T is in w = (x, u, T)
    struct Params { float per_step = 0.0f; };
    __host__ __device__ static float reg(const Params& p) { return p.per_step; }
    __host__ __device__ static float eval(const float* w, const Params& p) { return p.per_step * w[T]; }
    __host__ __device__ static void gradient(const float*, const Params& p, float* g) { g[T] = p.per_step; }
};

struct Limits : cuda_mpc::BoxSet<MinTimeCart> {};
struct Goal   : cuda_mpc::AffineEqualitySet<MinTimeCart, 2> {};
using Constraints = cuda_mpc::CompositeConstraint<MinTimeCart, Limits, Goal>;
using Cost        = cuda_mpc::ScalarNonlinearCost<MinTimeCart, TimeCost>;

int main() {
    const int N = 40;
    cuda_mpc::MPCSolver<MinTimeCart, Constraints, false, Cost> solver(N);   // false: one branch

    cuda_mpc::SolverOptions opts;
    opts.dt = 1.0f / N; opts.sqp_iterations = 20; opts.admm_iterations = 1000;
    opts.rho = 80.0f; opts.exit_tol = 1e-4f; opts.rel_tol = 1e-3f; opts.sqp_tol = 1e-3f;
    solver.set_options(opts);

    cuda_mpc::Cost weights;
    weights.Q = {0.0f, 0.0f}; weights.R = {1e-3f};
    solver.set_cost(weights);
    solver.set_cost_params({20.0f / N});
    solver.set_reference({1.0f, 0.0f});

    Constraints::Params cp{};
    cp.get<Limits>().set_u_min({-1.0f});
    cp.get<Limits>().set_u_max({1.0f});
    cp.get<Limits>().set_global_min({0.4f});
    cp.get<Limits>().set_global_max({10.0f});
    cp.get<Goal>().set_row(0, {1.0f, 0.0f}, 1.0f);            // at 1 m
    cp.get<Goal>().set_row(1, {0.0f, 1.0f}, 0.0f);            // at rest
    solver.set_constraint_params(cp);

    std::vector<unsigned> on(N + 1, Constraints::bit<Limits>());
    on[N] |= Constraints::bit<Goal>();                        // the goal counts at the last node only
    solver.set_stage_constraint_mask(on);

    std::vector<float> plan;                                  // a rough first plan: constant speed, T = 3
    for (int k = 0; k <= N; ++k)
        plan.insert(plan.end(), {(float)k / N, 1.0f / 3.0f, 0.0f, 3.0f});
    solver.set_initial_trajectory(plan);

    std::vector<float> u = solver.solve({0.0f, 0.0f}, {0.0f});
    std::printf("T = %.2f\n", solver.predicted_global()[0]);   // T = 2.00
}
```

Compile either program with `nvcc` (see [Getting started](getting_started.md)):

```bash
nvcc -std=c++17 -O3 --expt-relaxed-constexpr --use_fast_math --ftz=true -I cuda_mpc/include shortest_time.cu -o shortest_time
```

## Tuning

Start with `rho`, as in every problem (see [Tuning](tuning.md)). Then:

- **`rho_global` counts once per step.** With twice as many steps, halve it to keep the same effect.
- **Long horizons need more iterations** to agree on one value. Use no more steps than the problem needs: 40 to 60 are often enough for a shortest-time problem.
- **Give a reward or a price enough weight.** It competes with the rest of the cost.

## When something goes wrong

| What you see | Likely reason | What to do |
| --- | --- | --- |
| `T` is far too long | the first plan had `T = 0`, or its weight is too small | give a first plan, raise the weight or lower `rho_global` |
| A global variable sits at one of its bounds | its weight pulls harder than the rest of the problem | check that the bound is meant to hold, then lower the weight |
| A global variable jumps between solves | too little damping | raise `reg`, `rho_global` or `rho` |
| The excess of a soft limit never returns to zero | it is too cheap, or the limit really cannot be met | raise `Q_aux`, then check the input bounds |
| `identifier "aux" is undefined` in the dynamics | auxiliary variables are not part of the dynamics | make it an input |

## How it works

An auxiliary variable is part of its time step, like an input, but it is left out of the dynamics. So it does not make the matrices of the dynamics larger.

A global variable is shared, while the solver handles all time steps in parallel. So every step $k$ gets its own copy $z_k$, and ADMM makes the copies equal. In each iteration:

1. Every step updates its copy, as it does its state and inputs.
2. The GPU averages the copies and clips the result to the bounds of the variable.
3. Every step corrects its dual variable $\psi_k$ by the difference.

```math
p \leftarrow \mathrm{clip}\Big( \frac1N \sum_{k=1}^{N} (z_k + \psi_k),\; p_{\min},\; p_{\max} \Big), \qquad \psi_k \leftarrow \psi_k + z_k - p
```

When the iterations have converged, all copies are equal and the result is a solution of the original problem.

If the horizon is split over several GPU cores, each core sends the sum of its copies as soon as it is ready, and one core returns the average. Each message carries the iteration number, so no core has to wait for a global barrier. This takes about 0.14 µs per iteration on an RTX 3060 Laptop GPU.

A solver without global and auxiliary variables is compiled without any of this.
