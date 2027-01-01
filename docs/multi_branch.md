# Multi-Branch MPC

A nonconvex problem can have several good answers: pass an obstacle on the left or on the right, drive around a wall or stop in front of it. One solve follows its starting plan to the nearest of them, which may be a poor one, and warm starts keep it there.

With `num_branches=K` the solver works on **the same problem from `K` starting plans at once** and returns the best result. The branches run side by side on GPU cores that one solve leaves partly idle, so a solve takes little longer than with one branch.

![One branch stops behind the back wall of a parking bay, four branches drive around it and park](../media/u_parking_homotopy_py.gif)

*The same parking problem. One branch gets stuck behind the back wall. With four, one branch finds the way around the bay, and the solver applies it.*

The examples compare one branch with four:

| One branch | Four branches |
| --- | --- |
| [U-bay parking](../python/examples/u_parking_homotopy_py.py): stuck behind the back wall, 6.9 m from the target | drives around the bay and parks within 1 cm |
| [Overtaking in traffic](../python/examples/racing_overtake_homotopy_py.py), with parked, weaving and braking cars: slows to 6 m/s behind the others, passes 4 of 10 | passes 10 of 10 at 11 m/s |
| [Overtaking on a curved road](../python/examples/racing_overtake_curved_homotopy_py.py), the same traffic: passes 4 of 10 | passes 10 of 10 |

- [Quick start](#quick-start)
- [Where each branch starts](#where-each-branch-starts)
- [How the winner is picked](#how-the-winner-is-picked)
- [Speed](#speed)
- [Solving K problems at once](#solving-k-problems-at-once)
- [More options](#more-options)

## Quick start

Set up the problem as usual, add `num_branches`, and give the extra branches a starting plan:

```python
solver = cuda_mpc.compile_solver(model, N=56, constraints=constraints, num_branches=3)
solver.set_options(sqp_iterations=10, admm_iterations=250, sqp_tol=1e-3, dt=0.1, rho=200.0)
solver.set_cost(Q=Q, R=R)
solver.set_reference(x_goal)

solver.set_branch_seed_trajectory(1, plan_left)    # states, shape (N + 1, NX); inputs are optional
solver.set_branch_seed_trajectory(2, plan_right)

u, stats = solver.solve(x, u)                      # the best branch's input
stats["best_branch"]                               # which one that was
```

In C++ the solver is a `MultiBranchMPCSolver`, with the same functions as `MPCSolver`:

```cpp
cuda_mpc::MultiBranchMPCSolver<Model, Constraints> solver(56, 3);  // N = 56, K = 3
solver.set_branch_seed_trajectory(1, plan_left);                   // (N + 1) * NX states; inputs are optional
solver.set_branch_seed_trajectory(2, plan_right);

solver.solve(x, u, u);
int best = solver.last_stats().best_branch;
```

A starting plan is only a guess. It adds no cost and no constraint, and it may be rough: a smooth curve with zero inputs is often enough. Let it arrive well before the end of the horizon: from a plan that takes the whole horizon, the solver can find a solution that dawdles on the way. Set the constraint parameters first, since the solver uses them to choose OBCA multipliers that fit the plan.

## Where each branch starts

By default branch 0 continues the last winner's plan, as a single solve would, and every other branch continues its own. Change this per branch:

```python
solver.set_branch_configs([
    cuda_mpc.BranchConfig("shift_best"),
    cuda_mpc.BranchConfig("seed_trajectory"),
    cuda_mpc.BranchConfig("seed_trajectory"),
])
```

| `seed` | The branch starts each solve from | Use it for |
| --- | --- | --- |
| `"shift_best"` | the last winner's plan, shifted by one step (default of branch 0) | the main branch |
| `"shift_own"` | its own last plan, shifted by one step (default of the others) | almost everything. A starting plan is used once, then the branch improves its own over the next solves |
| `"seed_trajectory"` | the plan of `set_branch_seed_trajectory`, in every solve | plans that need few iterations: the branch starts over each time, so what it cannot finish in one solve is lost |
| `"hold_state"` | the current state and input, held over the horizon | a fresh start without a plan |
| `"zero"` | zeros | the same |

All three examples keep the default seeds. Around fixed walls one starting plan per branch is enough. In traffic the ways past the other cars come and go, so every two seconds the overtaking examples give a new plan to each branch that has no way of its own: its plan is infeasible, or goes the same way as the winner's. A branch with a good plan keeps it.

```python
if k % 20 == 0:
    for b, lane in ((1, -1), (2, 0), (3, 1)):
        if k == 0 or not has_own_way(solver, b, winner):
            solver.set_branch_seed_trajectory(b, *lane_plan(x, lane))
```

A branch that diverges starts afresh in the next solve.

## How the winner is picked

1. Every branch is checked on the nonlinear problem: dynamics, bounds and constraints, in physical units. A branch within the tolerances is *feasible*.
2. The feasible branch with the lowest cost wins. The cost is always the one you set, against the shared reference.
3. The previous winner $b_{\mathrm{prev}}$, if feasible, stays unless another branch is at least 2% cheaper (`switch_margin`), so the plan does not jump between two equally good ways.
4. If no branch is feasible, the one with the lowest cost plus a large penalty on its violations wins.

With $J_b$ the cost of branch $b$, a feasible branch replaces a feasible previous winner only if

```math
J_b < (1 - \mathtt{switch\_margin}) \, J_{b_{\mathrm{prev}}},
```

and the score of step 4 is

```math
J_b + \mathtt{infeasibility\_weight} \cdot (\mathtt{prim\_rms} + \mathtt{dyn\_defect} + \mathtt{box\_viol} + \mathtt{cons\_viol}).
```

`solver.branch_metrics()` returns the numbers behind the choice for each branch: `cost`, `feasible`, `prim_rms`, `dyn_defect`, `box_viol`, `cons_viol` and `iters`. `solver.all_branch_trajectories()` returns all plans, shape `(K, N + 1, NX + NU)`.

The tolerances are options of `solver.set_branch_selector(...)`:

| Option | Default | Meaning |
| --- | --- | --- |
| `switch_margin` | `0.02` | how much cheaper another branch must be to replace a feasible previous winner |
| `max_dyn_defect` | `0.1` | largest error of the dynamics over one step |
| `max_box_viol` | `0.01` | largest violation of the box bounds |
| `max_cons_viol` | `0.05` | largest violation of the nonlinear constraints (OBCA: missing distance in meters) |
| `max_prim_rms` | `0.05` | RMS primal residual of ADMM |
| `infeasibility_weight` | `1e5` | the penalty of step 4, on the sum of the four violations |
| `sqp_grace` | `0` | how long to wait for the other branches, see [Speed](#speed) |

A constraint you write yourself takes part in the check if it has a `violation(w, p)` function. The built-in nonlinear and collision constraints do.

## Speed

**The other branches do not hold up the solve.** Branches need different numbers of iterations, and a poor start can need many. With `sqp_tol > 0`, a solve therefore ends when the previous winner's branch has converged (`sqp_grace=0`). The other branches run the same number of iterations and, with `"shift_own"`, go on from there in the next solve. The first solve waits for all of them.

- `sqp_grace=1`, `2`, ... gives them that many more SQP iterations, for better alternatives at a lower rate.
- `sqp_grace=-1` waits for every branch.

In the parking example the median rate is about 6,000 Hz with `0`, 290 Hz with `1` and 33 Hz with `-1`, with the same motion. The overtaking examples use `-1`: their traffic changes all the time, so finished plans in the other lanes are worth the wait (about 250 Hz, for a control step of 100 ms).

**One iteration costs little more with `K` branches.** The solver splits a horizon into blocks of stages and spreads them over the GPU's cores (SMs). With several branches, each gets its share of the SMs and longer blocks. Time per ADMM iteration on an RTX 3060 Laptop GPU (30 SMs):

| Problem | `K = 1` | `K = 2` | `K = 4` | `K = 8` |
| --- | ---: | ---: | ---: | ---: |
| Pendulum, `N = 50` | 1.12 µs | 1.15 µs | 1.15 µs | 1.19 µs |
| Pendulum, `N = 400` | 1.21 µs | 1.27 µs | 1.52 µs | 2.03 µs |
| Parking with 3 obstacles, `N = 56` | 4.00 µs | 4.30 µs | 4.81 µs | 7.32 µs |
| Parking with 3 obstacles, `N = 100` | 4.12 µs | 4.75 µs | 6.28 µs | 38.3 µs |

The last entry shows the limit: all branches together no longer fit in the SMs' fast shared memory (`stats["used_smem_cache"]` is `False`). Use fewer branches or a shorter horizon then. If the branches cannot run at the same time at all, the solver says so with an error.

A solver without branches is compiled without any of this.

## Solving K problems at once

`solve_batch` uses the branches for `K` separate problems, e.g. several robots or simulations with the same model, cost and constraints. No winner is picked, and each branch warm-starts from its own last plan.

```python
u_all, stats = solver.solve_batch(x_all, u_prev_all)   # shapes (K, NX), (K, NU) -> (K, NU), and K stats
```

```cpp
std::vector<cuda_mpc::SolveStats> stats;
std::vector<float> u_all = solver.solve_batch(x_all, u_prev_all, &stats);
```

## More options

- **Different penalties.** `BranchConfig("shift_best", rho_scale=3.0)` multiplies the ADMM penalty `rho` of a branch, to try several at once.
- **A reference per branch.** `set_branch_reference(b, x_ref)` lets a branch track something else to lead it another way. The winner is still picked by the shared reference, so this too is only a guide. `clear_branch_references()` undoes it.
