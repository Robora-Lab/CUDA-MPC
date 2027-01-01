# Extra Variables

MPC chooses a state `x` and an input `u` for every time step. Some problems have more to decide:

- **How safe?** A drone flies between moving obstacles and should keep as far from all of them as it can. The distance it can promise, `d`, is one number for the whole plan.
- **How long?** A drone should land as soon as possible. The time until touchdown, `T`, is one number for the whole plan as well.
- **How much?** A limit may be exceeded a little in an emergency. By how much is one number per time step.

CUDA MPC has two kinds of extra variables for this:

| | Global variable: `n_global` | Auxiliary variable: `n_aux` |
| --- | --- | --- |
| Values | one for the whole horizon | one for every time step |
| Name in your code | `glob[0]`, `glob[1]`, ... | `aux[0]`, `aux[1]`, ... |
| May appear in | dynamics, cost, constraints | cost, constraints |
| Typical use | best worst case, final time, an unknown parameter | slack of a soft constraint |

They work with every constraint, with [nonlinear costs](nonlinear_cost.md) and with [Multi-Branch MPC](multi_branch.md).

![A drone flies between moving obstacles with the largest safety bubble](../media/quad_safety_bubble_py.gif)

| Example | Global variable | Auxiliary variable |
| --- | --- | --- |
| [Largest safety bubble](../python/examples/quad_safety_bubble_py.py), shown above: a drone between moving obstacles | radius `d` of the bubble that fits along the whole plan | |
| [Fastest landing](../python/examples/quad_moving_intercept_py.py): a drone lands on a moving platform, past a tower and through a gust | time `T` until touchdown, which also sets the place, since the platform moves on | part of the safety margin around the tower that is used |

- [Largest distance](#largest-distance)
- [Shortest time](#shortest-time)
- [Soft constraints](#soft-constraints)
- [Where to use them](#where-to-use-them)
- [C++](#c)
- [Tuning](#tuning)
- [How it works](#how-it-works)

## Largest distance

In the example above, `glob[0]` is the radius `d` of the bubble. Every node of the plan keeps this distance from every obstacle, and the cost rewards a large `d`:

```text
minimize    distance to the target + effort - w * d
subject to  distance(x_k, obstacle j at time k) >= radius_j + d      for all nodes k and obstacles j
```

One tight spot anywhere in the plan limits `d`, so the solver moves the whole plan to widen it. This is a *best worst case*. A separate distance per time step could not express it: every step would only look after itself. In Python, with one obstacle, the constraint and the reward are:

```python
keep_distance = cuda_mpc.NonlinearInequality(
    rows=1,
    g_body="g[0] = p[2] + glob[0] - sqrtf(sq(x[0] - p[0]) + sq(x[1] - p[1]) + 1e-6f);",    # <= 0
    params=[x_obs, y_obs, r_obs],
)
reward = cuda_mpc.ScalarNonlinearCost(
    eval_body="cost = -p[0] * glob[0];",                   # adds up to -w * d over the N steps
    grad_body="g[GLOBAL_OFFSET] = -p[0];",
    reg=0.3 * w / N,                                       # damps large changes of d between linearizations
    params=[w / N],
)
```

## Shortest time

A cart should move 1 m and stop, as fast as it can, with an acceleration of at most 1 m/s². The best answer is known: full throttle for one second, full brake for one second, `T = 2`.

The horizon has a fixed number of steps, so let it run over `tau` from 0 to 1 and multiply the dynamics by `T`:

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
    reg=20.0 / N, params=[20.0 / N],
)

solver = cuda_mpc.compile_solver(cart, N=N, constraints=constraints, costs=[time_cost])
solver.set_options(dt=1.0 / N, sqp_iterations=20, admm_iterations=1000, rho=80.0, exit_tol=1e-4, sqp_tol=1e-3)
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

In a control loop the next solves start from the previous plan, as always.

**Give the first solve a plan.** Without one, `T` starts at zero, where time stands still and the input has no effect. The solver may then stop at a `T` that is far too long.

## Soft constraints

`x[0] <= 0.3` cannot hold if the measured state is already at 0.6. Make it soft: allow an excess `s >= 0`, and make it expensive.

```python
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
solver.set_options(dt=0.05, sqp_iterations=3, admm_iterations=500, rho=20.0, rho_aux=[40.0])
solver.set_cost(Q=[2.0, 0.5], R=[0.1], Q_terminal=[5.0, 1.0], Q_aux=[200.0])
solver.set_reference([0.0, 0.0])

u, stats = solver.solve([0.6, 0.0], [0.0])
s = solver.predicted_aux()[:, 0]                           # one value per step: 0.3 at first, 0 at the end
```

## Where to use them

| Place | Global | Auxiliary |
| --- | --- | --- |
| `dynamics_body` | `glob[i]` | not available |
| Functions of nonlinear costs and constraints | `glob[i]` | `aux[i]` |
| `Box` | `global_min`, `global_max` | `aux_min`, `aux_max` |
| Constraints with matrices or indices | column `model.global_idx(i)` | column `model.aux_idx(i)` |
| `set_cost`: quadratic weight | `Q_global`, for the whole horizon | `Q_aux`, for every step |
| `set_reference`: target of that weight | `global_ref` | `aux_ref` |
| `set_options`: ADMM penalty | `rho_global` | `rho_aux` |
| Result | `solver.predicted_global()` | `solver.predicted_aux()`, one row per step |

With Multi-Branch MPC every branch has its own global variables: `solver.branch_global(b)`.

**Your own Jacobian.** Without a `jacobian_body` the derivatives by `glob` come from finite differences, like the others. With one, set them as well: the derivative of `dx[r]` by `glob[i]` goes into `Ju[r * NU_JAC + NU_CTRL + i]`.

## C++

Declare the numbers in the model. `NU` counts all of them: inputs, global and auxiliary variables. In `dynamics` they follow the inputs in `u`:

```cpp
struct MinTimeCart {
    static constexpr int NX = 2, NU_CTRL = 1, N_GLOBAL = 1, NU = 2;
    struct Params {};
    __host__ __device__ static void dynamics(const float* x, const float* u, float* dx, const Params&) {
        const float T = u[NU_CTRL];   // global variable 0
        dx[0] = T * x[1];
        dx[1] = T * u[0];
    }
    __host__ __device__ static void jacobian(const float* x, const float* u, float* Jx, float* Ju, const Params& p) {
        cuda_mpc::finite_diff_jacobian<MinTimeCart>(x, u, Jx, Ju, p);
    }
};
```

The rest has the same names as in Python:

```cpp
opts.rho_global = {80.0f};
cost.Q_global   = {0.0f};
box.set_global_min({0.4f});
box.set_global_max({10.0f});

std::vector<float> g = solver.predicted_global();
auto plan = solver.trajectory();      // plan.global(), plan.aux(k)
```

For constraints with indices, `ModelTraits<Model>::GLOBAL_OFFSET + i` and `AUX_OFFSET + i` are the positions in the stage vector `(x, u, glob, aux)`.

## Tuning

- **Start from a plan with a sensible value** of the global variable, as above.
- **Shortest time: give `T` enough weight.** If `T` settles slowly or stays too long, raise its weight or lower `rho_global`. If it jumps or falls to its lower limit, do the opposite, or raise `rho`.
- **`rho_global` counts once per step.** With twice as many steps, halve it to keep the same effect.
- **Long horizons need more iterations** to agree on one value than short ones. Use no more steps than the problem needs: 40 to 60 are often enough for a shortest-time problem.

## How it works

An auxiliary variable is part of its time step, like an input, but it is left out of the dynamics. So it does not make the matrices of the dynamics larger.

A global variable is shared, while the solver handles all time steps in parallel. So every step `k` gets its own copy `z_k`, and ADMM makes the copies equal. In each iteration:

1. Every step updates its copy, as it does its state and inputs.
2. The GPU averages the copies: `p = clamp(mean_k(z_k + psi_k))`, within the bounds of the variable.
3. Every step corrects its dual variable by the difference: `psi_k += z_k - p`.

When the iterations have converged, all copies are equal and the result is a solution of the original problem.

If the horizon is split over several GPU cores, each core sends the sum of its copies as soon as it is ready, and one core returns the average. Each message carries the iteration number, so no core has to wait for a global barrier. This takes about 0.14 µs per iteration on an RTX 3060 Laptop GPU.

A solver without global and auxiliary variables is compiled without any of this, and is as fast as before.
