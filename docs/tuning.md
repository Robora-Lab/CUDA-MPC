# Tuning

What to change when a problem converges poorly, and how to make a good one faster.

## When is a solve converged?

The solver splits the problem into copies that have to agree. In each ADMM iteration it measures how far they are apart and how much they still move, both squared and weighted by `rho`, and adds the two up to one number $c$. It checks every few iterations and stops as soon as

```math
c \le \mathtt{exit\_tol} + \mathtt{rel\_tol} \cdot c_{\mathrm{first}},
```

where $c_{\mathrm{first}}$ is the value of the first iteration. If that does not happen within `admm_iterations`, the status is `iteration_limit`. Since $c$ contains squares, a 100 times smaller tolerance makes the copies agree about 10 times better.

## When it converges poorly

`stats["status"]` is often `iteration_limit`, or the plan misses the target or a constraint. Go through this list from the top. The first point solves most problems.

1. **Sweep `rho`.** Try values 10 times larger and smaller. A larger `rho` pulls the plan onto the constraints and dynamics faster; a value that is too large slows the progress on the cost.
2. **Set `rho` per entry.** With states of different size or importance, use `rho_x` and `rho_u`. A good start is to follow the proportions of the cost weights. [Extra optimization variables](extra_vars.md#tuning) have `rho_global` and `rho_aux`.
3. **Contact and other nonconvex constraints:** choose `rho` at least as large as the cost weights of the entries involved, the terminal weights included.
4. **More SQP iterations** if the plan still changes a lot from one linearization to the next, for example with obstacles or fast rotations. More ADMM iterations if `stats["status"]` is often `iteration_limit`.
5. **A better starting plan.** `initial_guess="hold_state"` or `set_initial_trajectory`. If there are several ways to the goal, use [Multi-Branch MPC](multi_branch.md).

Two features have tuning advice of their own: [nonlinear costs](cost.md#when-it-converges-poorly) and [extra optimization variables](extra_vars.md#tuning).

## When it works but should be faster

- **Stop early.** Set `exit_tol`, `rel_tol` and `sqp_tol`. In closed loop most solves then need only a part of the iterations.
- **Plan less.** Fewer SQP iterations or a shorter horizon help if the motion stays as good.
- **Give derivatives.** Your own `jacobian_body` is usually faster than finite differences for a large model.

## All options

<!-- README: Solver Options -->
