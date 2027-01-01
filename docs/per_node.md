# Per-node values

A *node* is one time step of the horizon. Node 0 is the present state, which cannot change, so costs and constraints count from node 1 to node $N$. By default they are the same at each of them. This page shows how to let them change along the horizon.

- [What can change](#what-can-change)
- [Cost](#cost)
- [Constraints](#constraints)
- [Updates in a control loop](#updates-in-a-control-loop)

## What can change

With everything written out per node $k$, the problem is

```math
\begin{aligned}
\min_{x,\,u}\quad & \sum_{k=1}^{N} \tfrac12 \lVert x_k - x^{\mathrm{ref}}_k \rVert_{Q_k}^2 + \tfrac12 \lVert u_{k-1} - u^{\mathrm{ref}}_k \rVert_{R_k}^2 + \tfrac12 \lVert u_{k-1} - u_{k-2} \rVert_{W_{du}}^2 \\
& \quad + \sum_{k=1}^{N} \sum_{c} m_{c,k} \, L_c(x_k, u_{k-1};\, p_{c,k}) \\
\text{s.t.}\quad & x_{k+1} = f(x_k, u_k) \\
& (x_k, u_{k-1}) \in \mathcal{C}_i(\theta_{i,k}) \quad \text{for every constraint } i \text{ that holds at node } k .
\end{aligned}
```

| | Symbol | Python | C++ | Back to one value |
| --- | --- | --- | --- | --- |
| **Cost** | | | | |
| Reference | $x^{\mathrm{ref}}_k, u^{\mathrm{ref}}_k$ | `set_reference_trajectory(x_ref, u_ref)` | the same | `set_reference(x_ref, u_ref)` |
| Quadratic weights | $Q_k, R_k$ | `set_stage_cost(Q, R)` | the same | `clear_stage_cost()` |
| Nonlinear cost parameters, with weights and `reg` | $p_{c,k}$ | `set_stage_cost_params(...)` | the same | `clear_stage_cost_params()` |
| Nodes where a nonlinear cost counts | $m_{c,k}$ (1 or 0) | `cost.at_nodes(nodes)`, `set_stage_cost_mask(mask)` | `set_stage_cost_mask(bits)` | `clear_stage_cost_mask()` |
| **Constraints** | | | | |
| Parameters, box bounds included | $\theta_{i,k}$ | `set_stage_constraint_params(...)` | the same | `clear_stage_constraint_params()` |
| Nodes where a constraint holds | | `constraint.at_nodes(nodes)`, `set_stage_constraint_mask(mask)` | `set_stage_constraint_mask(bits)` | `clear_stage_constraint_mask()` |

Every array has `N + 1` rows, and row `k` belongs to node `k`. Row 0 belongs to the present state: give it the same values as row 1. Values per node replace the single value until you go back to it.

## Cost

**A moving reference.** One row per node, `NX` values for the state and, if you want, `NU` for the input:

```python
times = t + dt * np.arange(N + 1)
x_ref = np.stack([np.cos(times), np.sin(times), -np.sin(times), np.cos(times)], axis=1)    # a circle: position, velocity
solver.set_reference_trajectory(x_ref)
```

**Weights that change.** Row `N` is the weight of the last step and takes the place of `Q_terminal`:

```python
Q = np.tile([10.0, 10.0, 1.0, 1.0], (N + 1, 1))
Q[N] *= 20.0
solver.set_stage_cost(Q)                         # R stays as in set_cost
```

**A nonlinear cost with a moving target.** This is how the [Franka arm](../python/examples/franka_taskspace_fk_py.py) follows a curve. Each row holds the packed parameters of all costs, for a `NonlinearCost` its weights and then `p`:

```python
rows = np.tile(solver.pack_cost_params([hand]), (N + 1, 1))
for k in range(N + 1):
    rows[k, 2:4] = target(t + k * dt)            # after the 2 weights: p[0] and p[1]
solver.set_stage_cost_params(rows)
```

**A cost at some nodes only.** `cost.at_nodes([N])` before compiling makes it a *terminal cost*.

## Constraints

**A constraint at some nodes only.** `at_nodes` before compiling:

```python
constraints = {
    "limits": cuda_mpc.Box(u_min=[-2.0, -2.0], u_max=[2.0, 2.0]),
    "gate": cuda_mpc.LinearInequality(A=A_gate, b=b_gate).at_nodes(range(N // 2, N + 1)),    # the second half
    "stop": cuda_mpc.AffineEquality(C=C_rest, d=d_rest).at_nodes([N]),                       # the last node
}
```

**Parameters that change.** Any parameter can: bounds, slopes, centers, radii, matrices, obstacle poses. Give one list of constraints per node, of the same types and shapes as the compiled one. Here a circle moves while the robot drives:

```python
per_node = [[limits, cuda_mpc.NonlinearInequality(rows=1, g_body=keep_out, params=[*center(t + k * dt), radius])]
            for k in range(N + 1)]
solver.set_stage_constraint_params(per_node)
```

- `None` in place of a constraint switches it off at that node. The lists set the whole on/off mask: a constraint is on unless its entry is `None` or its `at_nodes` leaves the node out.
- In C++, `set_stage_constraint_params` takes a vector of `N + 1` `Constraint::Params`.
- The projections stay exact at every node.

**Switching constraints on and off.** The list is compiled once, with every constraint that any node needs, and a mask picks those that hold at each node. In Python, `set_stage_constraint_mask` takes an `(N + 1, n_constraints)` table of bools, or `N + 1` bitmasks. In C++ it takes the bitmasks, where bit `c` is the `c`-th constraint of the list and `Constraint::bit<T>()` gives the bit of type `T`. A constraint that is off is skipped entirely: off everywhere is the same as not compiled.

## Updates in a control loop

Nothing here recompiles the solver. The fast way to new parameters at every solve is to pack each distinct node once and pass the rows as one array:

```python
rows = np.stack([solver.pack_constraint_params(node) for node in per_node])    # shape (N + 1, number of parameters)
solver.set_stage_constraint_params(rows)
```

Rows change the values only and leave the on/off mask as it is. The first use of a mask records the GPU program once more; after that, a change only uploads `N + 1` integers. While none of these are set, the solver runs its default kernels at full speed.
