# Python functions

The dynamics, a nonlinear constraint or a nonlinear cost can be written in C++ or as a plain Python function. Both give the same solver. A function is shorter to write, and its derivatives come for free and exact.

- [Example](#example)
- [Where a function can go](#where-a-function-can-go)
- [What a function may do](#what-a-function-may-do)
- [How it works](#how-it-works)

## Example

A pendulum swings to an angle $\theta^{\mathrm{goal}}$ with a limited torque, and never turns faster than $\omega_{\max}$:

```math
\begin{aligned}
\min_{x,\, u} \quad & \tfrac12 \sum_{k=1}^{N} \Big( 50 \, \sin^2 \tfrac{\theta_k - \theta^{\mathrm{goal}}}{2} + \omega_k^2 + 0.01 \, u_{k-1}^2 \Big) \\
\text{subject to} \quad & \dot\theta = \omega, \quad \dot\omega = -\tfrac{g}{l} \sin\theta + u \\
& \omega_k^2 - \omega_{\max}^2 \le 0 \\
& |u_{k-1}| \le 12
\end{aligned}
```

```python
import numpy as np
import cuda_mpc

def dynamics(x, u, p):
    theta, omega = x
    return [omega, -p.g / p.l * np.sin(theta) + u[0]]

def too_fast(x, p):
    return x[1]**2 - p[0]**2                        # <= 0

def angle_error(x, p):
    return np.sin((x[0] - p[0]) / 2)

pendulum = cuda_mpc.ModelSpec(name="Pendulum", nx=2, nu=1, dynamics_body=dynamics,
                              params_struct="float g = 9.81f; float l = 1.0f;")
solver = cuda_mpc.compile_solver(
    pendulum, N=50,
    constraints={"torque": cuda_mpc.Box(u_min=[-12.0], u_max=[12.0]),
                 "speed": cuda_mpc.NonlinearInequality(rows=1, g_body=too_fast, params=[2.0])},
    costs={"angle": cuda_mpc.NonlinearCost(rows=1, r_body=angle_error, params=[2.0], weights=[50.0])})
solver.set_options(dt=0.05, sqp_iterations=10, admm_iterations=500, rho=20.0)
solver.set_cost(Q=[0.0, 1.0], R=[0.01])

u, stats = solver.solve([0.0, 0.0])
solver.update_cost("angle", params=[1.0])           # another goal: parameters change without recompiling
```

## Where a function can go

Give the function in place of the C++ code. It names the arguments it needs, in any order:

| Argument | Arguments of the function | It returns |
| --- | --- | --- |
| `ModelSpec(dynamics_body=...)` | `x`, `u`, `glob`, `p` | the `nx` derivatives `dx` |
| `NonlinearInequality(g_body=...)` | `x`, `u`, `glob`, `aux`, `w`, `p` | `rows` values, each `<= 0` |
| `NonlinearEquality(g_body=...)` | the same | `rows` values, each `= 0` |
| `NonlinearCost(r_body=...)` | the same | `rows` residuals |
| `ScalarNonlinearCost(eval_body=...)` | the same | the cost, one number |

In the dynamics, `p.g` is the member `g` of `params_struct`. In constraints and costs, `p[0]`, `p[1]`, ... are the `params`. `glob` and `aux` are the [extra optimization variables](extra_vars.md), and `w` is everything in one array.

Your own derivatives (`jacobian_body`, `grad_body`, as C++) still take precedence. A `ScalarNonlinearCost` gets its exact slope; for its curvature, `reg` and `hessian_body` work [as before](cost.md#which-one-to-use).

## What a function may do

- **Arithmetic and NumPy:** `+ - * / **`, `@`, slices, and `np.sin`, `cos`, `tan`, `arcsin`, `arccos`, `arctan`, `arctan2`, `sinh`, `cosh`, `tanh`, `exp`, `log`, `sqrt`, `square`, `hypot`, `abs`, `sign`, `maximum`, `minimum`, `clip`, `where`, `sum`, `dot`, `cross`, `stack`, `concatenate`, `linalg.norm`.
- **Loops, other functions, constant matrices:** anything that does not depend on the *values* of `x`, `u` or `p`.
- **Not `if` on a state:** the values are only known later, on the GPU. Use `np.where(condition, a, b)`.
- **Not `math.sin`:** use `np.sin`.

Numbers that your function takes from elsewhere are compiled in. What should change between solves belongs in `p`:

```python
limit = 2.0
lambda x: x[1] - limit          # 2.0 for good: another limit is another solver, compiled again
lambda x, p: x[1] - p[0]        # params=[2.0], changed by update_constraint
```

The derivative of `np.sqrt` or a norm is infinite at 0, as in any other tool. Where that can happen, write `np.sqrt(d @ d + 1e-6)`.

## How it works

When the solver is compiled, the function is called **once**, with symbols in place of numbers. This records the arithmetic, which is written out as C++ with its derivatives. What appears several times is computed once. For `angle_error` above, the GPU gets

```cpp
r[0] = sinf(((x[0] - p[0]) / 2.0f));
J[0 * NX_BAR + 0] = (cosf(((x[0] - p[0]) / 2.0f)) / 2.0f);
```

From there on, everything is as with your own C++ code: the same kernels, the same speed, the same cache. No Python runs on the GPU or during a solve, and NumPy is all it needs.

For full control, or for code you already have, C++ remains the direct way. Both can be mixed in one solver.
