# Cost function

The cost describes the goal of the plan. It is the sum of a quadratic cost, which compares states and inputs with a reference, and of any nonlinear costs that you write yourself. You can use either or both:

```math
J = \sum_{k=1}^{N} \Big( \underbrace{\ell_k(x_k, u_{k-1})}_{\text{quadratic cost}} + \underbrace{L(x_k, u_{k-1})}_{\text{nonlinear costs}} \Big)
```

- [Quadratic cost](#quadratic-cost)
- [Nonlinear costs](#nonlinear-costs)
- [Changing a cost between solves](#changing-a-cost-between-solves)
- [Together with other features](#together-with-other-features)
- [When it converges poorly](#when-it-converges-poorly)
- [How it works](#how-it-works)

## Quadratic cost

`set_cost` sets the weights and `set_reference` the target. A cart should move to 1 m and stop:

```python
solver.set_cost(Q=[10.0, 1.0], R=[0.1], Q_terminal=[50.0, 5.0], Wdu=[0.01])
solver.set_reference([1.0, 0.0])    # target state; u_ref is optional
```

```cpp
cuda_mpc::Cost cost;
cost.Q = {10.0f, 1.0f};
cost.R = {0.1f};
cost.Q_terminal = {50.0f, 5.0f};
cost.Wdu = {0.01f};
solver.set_cost(cost);
solver.set_reference({1.0f, 0.0f});
```

Together they stand for

```math
\sum_{k=1}^{N} \ell_k = \tfrac12 \sum_{k=1}^{N} \Big( \lVert x_k - x^{\mathrm{ref}} \rVert_{Q_k}^2 + \lVert u_{k-1} - u^{\mathrm{ref}} \rVert_{R}^2 + \lVert u_{k-1} - u_{k-2} \rVert_{W_{du}}^2 \Big),
```

where $Q_k$ is `Q`, except at the last step, where it is `Q_terminal`. The input before the first one is `u_prev`. A weighted norm is a sum over the entries, $\lVert v \rVert_Q^2 = \sum_i Q_i v_i^2$.

| Weight | Values | Weighs | Default |
| --- | --- | --- | --- |
| `Q` | one per state | distance of the state to the reference | required |
| `R` | one per input | distance of the input to the reference | 0 |
| `Q_terminal` | one per state | the same as `Q`, at the last step | `Q` |
| `Wdu` | one per input | change of the input from one step to the next | 0 |
| `Q_global`, `Q_aux` | one per variable | [extra optimization variables](extra_vars.md) | 0 |

A weight of 0 leaves an entry free. The weights and the reference can also [change along the horizon](per_node.md).

## Nonlinear costs

A reference is enough when you know what every state should be. Often you know only the goal: where the hand of a robot arm should be, but not its joint angles; that a car should get far along a track, but not when to brake. A **nonlinear cost** states such a goal directly, as a function of the state and the input.

![A race car on a hairpin circuit finds its own racing line](../media/mpcc_racing_py.gif)

*The cost only rewards progress along the track. The solver finds the racing line, the braking points and the speed.*

| Example | The cost says | What the solver determines |
| --- | --- | --- |
| [Franka arm](../python/examples/franka_taskspace_fk_py.py): draw a figure-8 around a moving box | tool tip on the curve, tool pointing down | all seven joint angles, and the way around the box |
| [Racing](../python/examples/mpcc_racing_py.py) on a hairpin circuit | get far along the track | the racing line, the braking points and the speed |

### Quick start

A two-link arm should hold its hand at a point. The cost is the squared distance between the two,

```math
L(x) = \tfrac12 \cdot 25 \, r_1(x)^2 + \tfrac12 \cdot 25 \, r_2(x)^2,
\qquad
r(x) = \begin{bmatrix} l_1 \cos x_0 + l_2 \cos(x_0 + x_1) - x^{\mathrm{goal}} \\ l_1 \sin x_0 + l_2 \sin(x_0 + x_1) - y^{\mathrm{goal}} \end{bmatrix},
```

where $x_0$ and $x_1$ are the joint angles. In code, `r` holds the two residuals that should become zero:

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

The body is C++ code that runs on the GPU, or a [Python function](python_functions.md) that is turned into it. It can use:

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

### Which one to use

**`NonlinearCost`: a sum of squares.** Use it whenever something should become zero: a position error, the distance to a path, a difference of angles.

```math
L(w) = \tfrac12 \sum_{i} W_i \, r_i(w)^2, \qquad W_i \ge 0
```

Here $w = (x, u)$ is the state and input of a node, $r_i$ are your residuals (`r_body`) and $W_i$ the `weights`. It is the more reliable of the two, because its quadratic approximation always curves upward. For an angle use `sinf(0.5f * (x[2] - p[0]))` as the residual: it does not jump at 180°.

**`ScalarNonlinearCost`: any smooth function.** Use it for what is not a sum of squares, such as a reward (a negative cost), a barrier or a learned value function. Two examples are a reward for speed $v$ and a cost that is lowest when an angle $\theta$ is zero:

```math
L_{\mathrm{progress}} = -p_0 \, v, \qquad L_{\mathrm{upright}} = p_0 \, (1 - \cos\theta)
```

The body sets `cost`:

```python
progress = cuda_mpc.ScalarNonlinearCost(          # a reward for speed
    eval_body="cost = -p[0] * u[2];", params=[2.2])
upright = cuda_mpc.ScalarNonlinearCost(
    eval_body="cost = p[0] * (1.0f - cosf(x[0]));", params=[10.0], reg=4.0)
```

By default the solver knows only the slope of such a cost, not its curvature. Two options add it:

- `reg` adds $\tfrac12 \mathrm{reg} \lVert w - \bar w \rVert^2$, which holds each SQP iteration near the previous plan $\bar w$. It makes the steps smaller, not the solution different: the term is zero once the plan stops changing.
- `hessian_body` gives the second derivatives, `H[i * NX_BAR + j]`. They must not curve downward (positive semidefinite); leave a part that does out, or cover it with `reg`.

### Derivatives

A [Python function](python_functions.md) comes with its exact derivatives. C++ code is differentiated by central finite differences on the GPU. Your own formulas are more accurate and usually faster for long bodies:

| | Python | C++ | Sets |
| --- | --- | --- | --- |
| `NonlinearCost` | `jacobian_body` | `R::jacobian(w, p, J)` | `J[i * NX_BAR + j]`, the derivative of `r[i]` by `w[j]` |
| `ScalarNonlinearCost` | `grad_body` | `F::gradient(w, p, g)` | `g[j]`, the derivative of the cost by `w[j]` |
| `ScalarNonlinearCost` | `hessian_body` | `F::hessian(w, p, H)` | `H[i * NX_BAR + j]` |

The arrays start at zero, so only nonzero entries have to be set.

### Several costs: the general case

A solver takes any number of nonlinear costs, of both kinds, and adds them to the quadratic one. In general, the cost of node $k$ is

```math
\begin{aligned}
L_k(w) = \; & \tfrac12 \lVert x - x^{\mathrm{ref}} \rVert_Q^2 + \tfrac12 \lVert u - u^{\mathrm{ref}} \rVert_R^2 && \text{the quadratic cost} \\
& + \sum_{a} \tfrac12 \sum_{i} W_{a,i} \, r_{a,i}(w;\, p_a)^2 && \text{every NonlinearCost } a \\
& + \sum_{b} \ell_b(w;\, p_b) && \text{every ScalarNonlinearCost } b
\end{aligned}
```

where $w = (x, u)$ and every cost has its own parameters $p$ (and the change of the input counts through `Wdu`). Add to the arm above a cost for an elbow that comes near a hot surface at $c$, highest at $c$ and fading over the distance $d$:

```math
\ell(x) = p_0 \exp\!\left( -\frac{(l_1 \cos x_0 - c_x)^2 + (l_1 \sin x_0 - c_y)^2}{d^2} \right)
```

In Python, give the costs as a dict, whose names you use later, or as a list:

```python
heat = cuda_mpc.ScalarNonlinearCost(
    eval_body="""
        const float ex = p[4] * cosf(x[0]) - p[1], ey = p[4] * sinf(x[0]) - p[2];
        cost = p[0] * expf(-(ex * ex + ey * ey) / (p[3] * p[3]));
    """,
    params=[5.0, 1.0, 0.0, 0.3, 1.0],    # p: weight, c (2 values), d, link length
    reg=5.0)

solver = cuda_mpc.compile_solver(arm, N=25, constraints=constraints, costs={"hand": hand, "heat": heat})

# the surface moved, the hand's target did not
solver.update_cost("heat", params=[5.0, 0.9, 0.3, 0.3, 1.0])
```

In C++ the list is a type, and each cost finds its parameters by its position:

```cpp
struct Heat {
    struct Params { float weight = 5.0f, cx = 1.0f, cy = 0.0f, d = 0.3f, l1 = 1.0f; };
    __host__ __device__ static float eval(const float* w, const Params& p) {
        const float ex = p.l1 * cosf(w[0]) - p.cx, ey = p.l1 * sinf(w[0]) - p.cy;
        return p.weight * expf(-(ex * ex + ey * ey) / (p.d * p.d));
    }
    __host__ __device__ static float reg(const Params&) { return 5.0f; }  // default 0
};

using HeatCost = cuda_mpc::ScalarNonlinearCost<Arm, Heat>;
using ArmCost = cuda_mpc::CompositeCost<Arm, HandCost, HeatCost>;
cuda_mpc::MPCSolver<Arm, Constraints, false, ArmCost> solver(25);

ArmCost::Params params;
params.get<1>().cx = 0.9f;    // get<0>() is Hand, get<1>() is Heat
solver.set_cost_params(params);
```

## Changing a cost between solves

Call `set_cost` and `set_reference` again at any time. The code of a nonlinear cost is compiled in, but its parameters, weights and `reg` can change too, without recompiling:

```python
solver.update_cost(0, params=[0.5, 1.3, 1.0, 0.8])    # a new target for the first cost
```

With `costs={"hand": hand}` it is `update_cost("hand", params=...)`. `set_cost_params([hand])` sets all costs at once.

| To change | Python | C++ |
| --- | --- | --- |
| Quadratic weights | `set_cost(Q, R)` | `set_cost(cost)` |
| Reference | `set_reference(x_ref, u_ref)` | `set_reference(x_ref, u_ref)` |
| Parameters, weights and `reg` of a nonlinear cost | `update_cost(name, ...)`, `set_cost_params(costs)` | `set_cost_params(params)` |

Each of these can also differ along the horizon, for example to follow a moving target or to weigh only the last step: see [Per-node values](per_node.md).

## Together with other features

- **Constraints.** All of them work as before. OBCA, swarm collision and affine cones add hidden variables to the problem; a nonlinear cost never sees them.
- **Linear models** (`IS_LTI`). The dynamics stay precomputed. Only the cost is approximated anew in each SQP iteration.
- **[Multi-Branch MPC](multi_branch.md).** Each branch approximates the cost around its own plan. The winner is chosen by the true nonlinear cost, not the approximation.

## When it converges poorly

- **Tune `rho` first**, as in every problem: see [Tuning](tuning.md). In the racing example a poor `rho` makes the car spin, and a good one also halves the number of SQP iterations.
- **Scale the weights.** A weight far above `rho` makes ADMM slow. The curvature that a residual adds is about `weight * (its derivative)^2`.
- **Allow more than one SQP iteration.** The cost is approximated around the last plan, and one iteration follows a strongly curved cost only slowly.
- **Raise `reg`** of a `ScalarNonlinearCost` if the plan jumps back and forth.

## How it works

ADMM solves quadratic problems. So once per SQP iteration, a nonlinear cost is replaced by a quadratic one that has the same slope at the current plan $\bar w$:

```math
L(w) \approx L(\bar w) + g^\top (w - \bar w) + \tfrac12 (w - \bar w)^\top H \, (w - \bar w)
```

For a sum of squares, $g = J^\top W r$ and $H = J^\top W J$, where $J$ are the derivatives of the residuals and $W$ the weights (the Gauss-Newton method). For a scalar cost, $g$ is the gradient and $H$ your `hessian_body` plus `reg` on the diagonal. When the plan stops changing, $w = \bar w$ and only the true slope $g$ is left. The solution therefore satisfies the optimality conditions of the real cost, whatever $H$ was.

Both parts go where the solver already has a place for them:

1. The kernel that linearizes the dynamics adds $H$ to the matrix of the time step, just before inverting it as always.
2. The ADMM kernel adds $H \bar w - g$ once to its linear term, before the iterations start.

The iterations themselves do not change: no extra computation, no extra on-chip memory. A solver without nonlinear costs is compiled without any of this.
