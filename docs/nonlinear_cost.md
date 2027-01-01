# Nonlinear costs

`set_cost` weighs the distance of each state and input to a reference. That is enough when you know what every state should be. Often you know only the goal: where the hand of a robot arm should be, but not its joint angles; that a car should get far along a track, but not when to brake. A **nonlinear cost** states such a goal directly, as a function of the state and the input.

![A race car on a hairpin circuit finds its own racing line](../media/mpcc_racing_py.gif)

*The cost only rewards progress along the track. The solver finds the racing line, the braking points and the speed.*

| Example | The cost says | What the solver determines |
| --- | --- | --- |
| [Franka arm](../python/examples/franka_taskspace_fk_py.py): draw a figure-8 around a moving box | tool tip on the curve, tool pointing down | all seven joint angles, and the way around the box |
| [Racing](../python/examples/mpcc_racing_py.py) on a hairpin circuit | get far along the track | the racing line, the braking points and the speed |

- [Quick start](#quick-start)
- [Which cost to use](#which-cost-to-use)
- [Changing a cost between solves](#changing-a-cost-between-solves)
- [Together with other features](#together-with-other-features)
- [When it converges poorly](#when-it-converges-poorly)
- [How it works](#how-it-works)

## Quick start

A two-link arm should hold its hand at a point. The cost is the squared distance between the two, written as residuals `r` that should become zero:

```python
hand = cuda_mpc.NonlinearCost(
    rows=2,
    r_body="""
        r[0] = p[2] * cosf(x[0]) + p[3] * cosf(x[0] + x[1]) - p[0];
        r[1] = p[2] * sinf(x[0]) + p[3] * sinf(x[0] + x[1]) - p[1];
    """,
    weights=[25.0, 25.0],
    params=[1.2, 0.7, 1.0, 0.8],    # p: target x, target y, link lengths
)

solver = cuda_mpc.compile_solver(arm, N=25, constraints=constraints, costs=[hand])
solver.set_options(sqp_iterations=8, admm_iterations=500, dt=0.08, rho=15.0)
solver.set_cost(Q=[0.0, 0.0, 0.3, 0.3], R=[0.1, 0.1])
solver.set_reference([0.0, 0.0, 0.0, 0.0])

u, stats = solver.solve(x, u)
```

Nonlinear costs are **added** to the quadratic cost of `set_cost`. Set a weight in `Q` to 0 where the nonlinear cost takes over, as for the two joint angles here, and keep small weights on velocities and inputs so that the motion stays smooth.

The body is C++ code that runs on the GPU. It can use:

| Name | Meaning |
| --- | --- |
| `x`, `u` | state and input. At node `k` they are `x_k` and `u_{k-1}`, the pair that constraints see as well |
| `glob`, `aux` | global and auxiliary variables, if the model has them ([Extra optimization variables](extra_vars.md)) |
| `w` | all of them in one array: `w[i]` is `x[i]`, `w[NX + i]` is `u[i]`, `w[GLOBAL_OFFSET + g]` is `glob[g]`, `w[AUX_OFFSET + a]` is `aux[a]` |
| `p` | your parameters |
| `NX`, `NU`, `NX_BAR` | sizes, with `NX_BAR = NX + NU` (plus `NU_CTRL`, `N_GLOBAL`, `N_AUX`, `GLOBAL_OFFSET`, `AUX_OFFSET`) |
| `sq(v)` | `v * v` |

In C++, a residual is a struct and the cost is a template argument of the solver:

```cpp
struct Hand {
    static constexpr int ROWS = 2;
    struct Params { float gx = 1.2f, gy = 0.7f, l1 = 1.0f, l2 = 0.8f, weight = 25.0f; };
    __host__ __device__ static void residual(const float* w, const Params& p, float* r) {
        r[0] = p.l1 * cosf(w[0]) + p.l2 * cosf(w[0] + w[1]) - p.gx;
        r[1] = p.l1 * sinf(w[0]) + p.l2 * sinf(w[0] + w[1]) - p.gy;
    }
    // optional, default 1:
    __host__ __device__ static float weight(int row, const Params& p) { return p.weight; }
};

using HandCost = cuda_mpc::NonlinearLeastSquaresCost<Arm, Hand>;
cuda_mpc::MPCSolver<Arm, Constraints, false, HandCost> solver(25);  // false: one branch
solver.set_cost_params(Hand::Params{});
```

For several branches, use `cuda_mpc::MultiBranchMPCSolver<Arm, Constraints, HandCost>`.

## Which cost to use

**`NonlinearCost`: a sum of squares.** Use it whenever something should become zero: a position error, the distance to a path, a difference of angles.

\[
L(w) = \tfrac12 \sum_i \mathrm{weight}_i \; r_i(w)^2
\]

It is the more reliable of the two, because its quadratic approximation always curves upward. For an angle use `sinf(0.5f * (x[2] - p[0]))` as the residual: it does not jump at 180°.

**`ScalarNonlinearCost`: any smooth function.** Use it for what is not a sum of squares, such as a reward (a negative cost), a barrier or a learned value function. The body sets `cost`:

```python
progress = cuda_mpc.ScalarNonlinearCost(          # a reward for speed
    eval_body="cost = -p[0] * u[2];", params=[2.2])
upright = cuda_mpc.ScalarNonlinearCost(
    eval_body="cost = p[0] * (1.0f - cosf(x[0]));", params=[10.0], reg=4.0)
```

By default the solver knows only the slope of such a cost, not its curvature. Two options add it:

- `reg` holds each SQP iteration near the previous plan. It makes the steps smaller, not the solution different: the term is zero once the plan stops changing.
- `hessian_body` gives the second derivatives, `H[i * NX_BAR + j]`. They must not curve downward (positive semidefinite); leave a part that does out, or cover it with `reg`.

**Derivatives.** The solver differentiates both kinds by central finite differences on the GPU. Your own formulas are more accurate and usually faster for long bodies:

| | Python | C++ | Sets |
| --- | --- | --- | --- |
| `NonlinearCost` | `jacobian_body` | `R::jacobian(w, p, J)` | `J[i * NX_BAR + j]`, the derivative of `r[i]` by `w[j]` |
| `ScalarNonlinearCost` | `grad_body` | `F::gradient(w, p, g)` | `g[j]`, the derivative of the cost by `w[j]` |
| `ScalarNonlinearCost` | `hessian_body` | `F::hessian(w, p, H)` | `H[i * NX_BAR + j]` |

The arrays start at zero, so only nonzero entries have to be set.

**Several costs** are a list in Python, `costs=[hand, upright]`, and a `cuda_mpc::CompositeCost<Model, Cost1, Cost2>` in C++, where `params.get<0>()` are the parameters of the first.

## Changing a cost between solves

The code of a cost is compiled in. Its parameters, weights and `reg` can change between solves without recompiling:

```python
hand.params = [0.5, 1.3, 1.0, 0.8]               # a new target
solver.set_cost_params([hand])
```

They can also differ along the horizon. This is how the Franka arm follows a moving target:

```python
rows = np.tile(solver.pack_cost_params([hand]), (N + 1, 1))    # one row per node: the weights, then p
for k in range(N + 1):
    rows[k, 2:4] = target(t + k * dt)            # after the 2 weights: p[0] and p[1]
solver.set_stage_cost_params(rows)
```

| To change | Python | C++ | Undo |
| --- | --- | --- | --- |
| Parameters, the same at all nodes | `set_cost_params(costs)` | `set_cost_params(params)` | |
| Parameters per node | `set_stage_cost_params(rows)`, or a list of costs per node | `set_stage_cost_params(vector)` | `clear_stage_cost_params()` |
| Nodes where a cost counts | `cost.at_nodes([N])` before compiling, or `set_stage_cost_mask(mask)` | `set_stage_cost_mask(bits)` | `clear_stage_cost_mask()` |

A cost at the last node only, `cost.at_nodes([N])`, is a *terminal cost*. Node 0 is the present state, which cannot change, so costs count from node 1.

## Together with other features

- **Constraints.** All of them work as before. OBCA, swarm collision and affine cones add hidden variables to the problem; a nonlinear cost never sees them.
- **Linear models** (`IS_LTI`). The dynamics stay precomputed. Only the cost is approximated anew in each SQP iteration.
- **[Multi-Branch MPC](multi_branch.md).** Each branch approximates the cost around its own plan. The winner is chosen by the true nonlinear cost, not the approximation.

## When it converges poorly

- **Tune `rho` first**, as in every problem. In the racing example a poor `rho` makes the car spin, and a good one also halves the number of SQP iterations.
- **Scale the weights.** A weight far above `rho` makes ADMM slow. The curvature that a residual adds is about `weight * (its derivative)^2`.
- **Allow more than one SQP iteration.** The cost is approximated around the last plan, and one iteration follows a strongly curved cost only slowly.
- **Raise `reg`** of a `ScalarNonlinearCost` if the plan jumps back and forth.

## How it works

ADMM solves quadratic problems. So once per SQP iteration, a nonlinear cost is replaced by a quadratic one that has the same slope at the current plan \(\bar w\):

\[
L(w) \approx L(\bar w) + g^\top (w - \bar w) + \tfrac12 (w - \bar w)^\top H \, (w - \bar w)
\]

For a sum of squares, \(g = J^\top W r\) and \(H = J^\top W J\), where \(J\) are the derivatives of the residuals and \(W\) the weights (the Gauss-Newton method). For a scalar cost, \(g\) is the gradient and \(H\) your `hessian_body` plus `reg` on the diagonal. When the plan stops changing, \(w = \bar w\) and only the true slope \(g\) is left. The solution therefore satisfies the optimality conditions of the real cost, whatever \(H\) was.

Both parts go where the solver already has a place for them:

1. The kernel that linearizes the dynamics adds \(H\) to the matrix of the time step, just before inverting it as always.
2. The ADMM kernel adds \(H \bar w - g\) once to its linear term, before the iterations start.

The iterations themselves do not change: no extra computation, no extra on-chip memory. A solver without nonlinear costs is compiled without any of this.
