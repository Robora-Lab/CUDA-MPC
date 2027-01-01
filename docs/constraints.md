# Constraint reference

Every parameter of every constraint, and how to change it between solves or along the horizon. For a table of all constraints with their C++ and Python names, see the [overview](../README.md#constraints).

- [Limits](#limits): [Box](#box), [LinearInequality](#linearinequality), [AffineEquality](#affineequality), [L2Ball](#l2ball)
- [Cones](#cones): [SecondOrderCone](#secondordercone), [AffineSecondOrderCone](#affinesecondordercone)
- [Your own functions](#your-own-functions): [NonlinearInequality](#nonlinearinequality), [NonlinearEquality](#nonlinearequality)
- [Contact and switching](#contact-and-switching): [Complementarity](#complementarity), [AffineComplementarity](#affinecomplementarity), [SwitchComplementarity](#switchcomplementarity), [VanishingQuadratic](#vanishingquadratic)
- [Collision avoidance](#collision-avoidance): [OBCA](#obca), [OBCA3D](#obca3d), [SwarmCollision](#swarmcollision)
- [Per-node values and masks](#per-node-values-and-masks)

## Conventions

- **The stage vector.** All constraints act on `z = (x_k, u_{k-1})`, the state at node `k` and the input that leads to it: `NX_BAR = NX + NU` entries in physical units. An index (`iz`, `ix`, `indices`, ...) is a position in `z`, and a matrix row has `NX_BAR` columns. In Python, a model with `state_names` and `control_names` finds it by name: `model.idx("vx")`, `model.idx(["vx", "vy"])`. Code that you write yourself calls the same vector `w`. [Extra optimization variables](extra_vars.md) follow the inputs.
- **Exact projections.** Each constraint is projected exactly under the ADMM penalty metric. The one exception are the half-planes of `SwarmCollision`, which Hildreth's method projects iteratively.
- **What can change.** Template arguments in C++ (`IDX...`, `N_ROWS`, ...) are fixed at compile time. All other values can change between solves without recompiling. In Python they are constructor arguments, and `update_constraint(name, radius=2.0)` changes some of one constraint, `set_constraint_params(constraints)` all of them. In C++ they are fields of the constraint's `Params`: in a composite, `cp.get<T>()` is the constraint of type `T`, and `cp.get<i>()` the `i`-th of the list.

## Limits

Bounds, planes and balls.

### Box

Keeps each entry of `z` between a lower and an upper bound.

```math
x_{\min} \le x \le x_{\max}, \qquad u_{\min} \le u \le u_{\max}
```

- `x_min`, `x_max`: bounds on the state (`NX` values). `u_min`, `u_max`: bounds on the inputs (`NU` values). A bound left out is open, and `|value| >= 1e4` means no bound. C++: `set_x_min(...)`, `set_x_max(...)`, `set_u_min(...)`, `set_u_max(...)` of its `Params`. [Extra optimization variables](extra_vars.md) have `global_min`, `global_max`, `aux_min` and `aux_max`.
- Like other parameters, the bounds change at runtime with `set_constraint_params` and per node with `set_stage_constraint_params`. They are used on the CPU, so the GPU kernels run the same code with or without them.
- In C++, use `BoxConstraint` when the box is the only constraint (it adds no work; it is the default constraint of `MPCSolver<Model>`) and `BoxSet` inside a composite. In Python, a solver compiled with no constraints has an open `Box()`.
- OBCA and SwarmCollision enforce the box themselves. Listed with either of them, the box only gives their bounds: it adds no projection, the solver runs exactly as with OBCA or SwarmCollision alone, and it cannot be switched off per node (give it open bounds there instead). Without a box in the list, the bounds are open.

### LinearInequality

A set of half-planes (polytope), e.g. a lane boundary or a gate.

```math
A z \le b
```

- `A`: one row per inequality, `NX_BAR` columns (shorter rows are padded with zeros). `b`: one right-hand side per row.
- C++: `set_row(r, row, b_r)` sets row `r`.

### AffineEquality

Linear equalities, e.g. a terminal state or a fixed input ratio.

```math
C z = d
```

- `C`: one row per equality, `NX_BAR` columns. `d`: one right-hand side per row.
- C++: `set_row(r, row, d_r)` sets row `r`.

### L2Ball

Keeps some entries of `z` within a distance of a point, e.g. a speed or thrust limit. With $v$ the chosen entries, `z[indices]`:

```math
\lVert v - \mathrm{center} \rVert_2 \le \mathrm{radius}
```

- `indices`: the entries of `z` that form the vector, e.g. `[3, 4, 5]` for the velocity.
- `radius`: the largest allowed length (default 1). `center`: the point, one value per index (default the origin).

## Cones

Friction, glideslopes and thrust limits.

### SecondOrderCone

A cone around one axis, e.g. a glideslope, a thrust-tilt limit or a friction cone. With $a$ the entry `z[iz]` along the axis and $v$ the entries `z[ix]` sideways from it:

```math
\lVert v \rVert_2 \le \mathrm{slope} \cdot (a - \mathrm{offset})
```

- `iz`: the entry along the cone's axis. `ix`: the entries measured sideways from it.
- `slope`: how wide the cone opens, the tangent of its half-angle (`tan(55 deg)` for a 55° glideslope, `mu` for a friction cone; default 1).
- `offset`: where the tip of the cone sits on the axis (default 0).
- It works directly on entries of `z`, needs no extra variables, and is the fastest cone. Example, glideslope: `SecondOrderCone(iz=2, ix=[0, 1], slope=np.tan(np.radians(55)))`.

### AffineSecondOrderCone

A cone on any linear combination of entries, when `SecondOrderCone` is not general enough.

```math
\lVert A z + b \rVert_2 \le c^\top z + d
```

- `A` (`M` rows, `NX_BAR` columns) and `b` (`M` values, default 0) build the vector inside the norm. `c` (`NX_BAR` values, default 0) and `d` (default 0) build the right-hand side.
- If `A` only picks out entries (each row a single non-zero, all of the same size), `b = 0` and `c` is a single positive entry, the cone is a `SecondOrderCone`, and Python builds it as one, with no slacks (as in both Python examples). Later parameter updates must keep that shape; pass `direct=False` to always use slacks.
- Otherwise it uses `M + 1` slack variables, `t = c^T z + d` and `u = A z + b`, which the solver adds itself (C++: `AffineSecondOrderConeSet<Model, M>`). The model, `z`, every array you pass (`Q`, bounds, `rho_u`, references, per-node arrays) and `solve`'s result keep their own size. `set_slack_rho(rho)` sets the slacks' `rho` (default: the first input's `rho`). `predicted_trajectory_full()` (Python: `predicted_trajectory(include_slacks=True)`) also returns the slacks.
- To place the slacks yourself, add them to the model as passive inputs after the real controls (`NU_CTRL < NU`), with zero cost, open bounds and `Wdu = 0`, and give their indices: `AffineSecondOrderConeSet<Model, IT, IU...>` (Python: `it`, `iu`). Columns of `A` and `c` at those indices are ignored. LTI models fix node 0's inputs to `u_prev`, so pass the previous plan's slacks in `u_prev`, or set `SolverOptions::carry_passive_inputs`.
- C++: `set_A_row(r, row, b_r)` and `set_c(c, d)`.

## Your own functions

Anything smooth that is not in the list.

### NonlinearInequality

Any inequalities you write yourself, e.g. keeping a point $(p_x, p_y)$ out of a disk with center $(c_x, c_y)$ and radius $r$:

```math
g(z) \le 0, \qquad \text{for the disk} \quad g = r^2 - (p_x - c_x)^2 - (p_y - c_y)^2
```

- `rows`: the number of inequalities.
- `g_body`: C++ code that sets `g[0]`, ..., `g[rows - 1]`. It can use `x` (the state), `u` (the inputs), `w` (all of `z`), `p` (the values in `params`) and `sq(v)` for `v * v`.
- `params`: numbers your code reads as `p[0]`, `p[1]`, ... (e.g. an obstacle's center and radius). They can change at runtime and per node.
- `jacobian_body` (optional): C++ code that sets the derivatives `J[r * NX_BAR + c]` of row `r` with respect to entry `c`. Without it, finite differences are used.
- C++: write a struct with `ROWS`, a `Params` struct, `eval(w, p, g)` and optionally `jacobian(w, p, J)`, and use `NonlinearInequalitySet<Model, YourStruct>` (see `constraints/nonlinear_constraint.cuh`).
- Each SQP iteration replaces $g$ by its tangent half-planes at the current plan $\bar z$, $g(\bar z) + J (z - \bar z) \le 0$ with $J = \partial g / \partial z$, so the converged plan satisfies `g(z) <= 0`. It is most reliable for keep-out regions (outside a disk or ellipse), where every iterate stays feasible. For curved limits such as a speed cap or staying inside a disk, use `L2Ball` or a cone: the tangent approximation can make SQP cycle there.

### NonlinearEquality

Any equalities you write yourself, with the same arguments as `NonlinearInequality`, e.g. tying a passive input $s$ to a contact gap, so that a `Complementarity` can act on the gap:

```math
g(z) = 0, \qquad \text{for the gap} \quad g = s - \mathrm{gap}(x)
```

- Each SQP iteration replaces $g$ by its tangent plane at the current plan, $g(\bar z) + J (z - \bar z) = 0$, and all rows are projected onto it together in closed form (as `AffineEquality`), so the converged plan satisfies `g(z) = 0`. The rows must be linearly independent.
- C++: the same struct as for `NonlinearInequality`, used as `NonlinearEqualitySet<Model, YourStruct>`.

## Contact and switching

Either one thing or the other: touching or apart, sticking or sliding, on or off.

These four sets are nonconvex. Each projection returns the closest point of the set under the ADMM metric (the cheapest of its pieces, each solved in closed form or by a safeguarded 1-D search), and SQP converges to a local solution. ADMM on a nonconvex set converges when `rho` dominates the cost on the entries involved: choose `rho_x`, `rho_u` (and `slack_rho`) at least as large as their `Q` / `Q_terminal` weights. With smaller `rho`, the plan can end with the constraint violated at the most heavily weighted nodes (typically the terminal node).

### Complementarity

Both entries nonnegative and at least one of them zero. With $a$ and $b$ the entries `z[ia]` and `z[ib]`:

```math
0 \le a \perp b \ge 0 \qquad \Longleftrightarrow \qquad a \ge 0, \quad b \ge 0, \quad a \, b = 0
```

Examples are a contact force and a gap, or a sliding velocity and a friction-cone margin (see `python/examples/unitree_g1_flip_py.py`).

- `ia`, `ib` (C++: `IA, IB`, compile-time): the two entries. No runtime parameters.
- To make an entry complementary to an affine expression of others, add that expression as an input and tie it with an `AffineEquality` (as the Unitree G1 flip does for its friction-cone margins `mu fn -+ ft`), or use `AffineComplementarity` when it has its form.

### AffineComplementarity

A complementarity whose second side is an affine expression. With $s$ the entry `z[is_idx]` and $v$ the entries `z[ix]`:

```math
0 \le s \perp (s + a^\top v + b) \ge 0 \qquad \Longleftrightarrow \qquad s = \max\big(0,\, -(a^\top v + b)\big)
```

- `is_idx`: the entry `s`. `ix`: the entries of the affine term, `a`: one coefficient per entry of `ix`, `b`: offset (default 0).

### SwitchComplementarity

A switch between two modes, such as a foot in the air or on the ground. With $s$ the entry `z[is_idx]`, $r$ the entries `z[ir]` and $v$ the entries `z[ig]`:

```math
\underbrace{s = 0, \quad v = 0}_{\text{off: } r \text{ is free}}
\qquad \text{or} \qquad
\underbrace{r = 0, \quad \lVert v \rVert_2 \le \mathrm{cone\ slope} \cdot s}_{\text{on}}
```

- `ir`: the entries that vanish when the mode is on (at least one). `ig`: the entries that vanish when it is off (default none: then it is `s >= 0, s * z[ir] = 0`).
- `cone_slope`: the bound on `||z[ig]|| / s` when on (default `1e4`); `<= 0` leaves `z[ig]` free when on.

### VanishingQuadratic

A limit that holds only where a variable is positive, such as a hand that must be at the object while it grips. With $s$ the entry `z[is_idx]` and $v$ the entries `z[indices]`:

```math
s \ge 0, \qquad s \, \big( \lVert v - \mathrm{center} \rVert^2 - \mathrm{radius}^2 \big) \le 0
```

So where $s > 0$, $v$ lies in a ball, and where $s = 0$ it is free.

- `indices`, `radius`, `center` (default the origin). `direction` (default none): one value per index; if given, a slab `(direction^T (z[indices] - center))^2 <= radius^2` replaces the ball.
- `penalty` (default none: hard): softens it to `s * (...) <= sigma` with a slack `sigma >= 0` and cost `penalty * sigma` (in the units of the stage cost `1/2 z^T Q z`). This is an exact penalty: a large enough `penalty` gives the hard solution wherever that is feasible. The solver places `sigma` itself (C++: `SoftVanishingQuadraticSet<Model, IS, IDX...>`), with `rho` = `set_slack_rho` (default the first input's `rho`). The penalty is applied inside the projection (the prox of `penalty * sigma` plus the set), so it needs no cost term and changes no kernel. To place `sigma` yourself as a passive input, give its index `isig` (C++: `SoftVanishingQuadraticSlackSet<Model, ISIG, IS, IDX...>`).

## Collision avoidance

Bodies with a shape that keep a distance.

### OBCA

Keeps a rectangular vehicle at least `d_min` away from rectangular obstacles.

```math
\mathrm{dist}\big(\mathcal{B}(x_k),\, \mathcal{O}_m\big) \ge d_{\min} \qquad \text{for every obstacle } m
```

$\mathcal{B}(x_k)$ is the vehicle's rectangle at its pose in step $k$, and $\mathcal{O}_m$ the obstacle. This is not an approximation by circles. The distance is rewritten with variables that the solver adds: with the vehicle $\lbrace q : G R^\top (q - t) \le g \rbrace$ at position $t$ and rotation $R$, and the obstacle $\lbrace q : A_m q \le b_m \rbrace$, the two are at least $d_{\min} > 0$ apart exactly if there are $\lambda_m, \mu_m \ge 0$ with

```math
(A_m t - b_m)^\top \lambda_m - g^\top \mu_m \ge d_{\min}, \qquad
G^\top \mu_m + R^\top A_m^\top \lambda_m = 0, \qquad
\lVert A_m^\top \lambda_m \rVert_2 \le 1 .
```

- `n_obs`: the number of obstacles.
- `pose` (C++: `IX, IY, ITHETA`, compile-time): the indices of the body's pose `(x, y, theta)`, three of the model's states, e.g. `[0, 1, 2]`. A model with several bodies, each pose among its states (e.g. a truck and its trailer), can give each body its own OBCA.
- `obs_min`, `obs_max`: the lower-left and upper-right corners of each obstacle before rotation, as `[x0, y0, x1, y1, ...]`. `obs_theta`: each obstacle's rotation about its center (rad, counter-clockwise; default 0).
- `ego_g`: the vehicle's box as distances from its reference point `[front, rear, left, right]` (m). `d_min`: the minimum distance (m).
- $\lambda_m$ and $\mu_m$ are `8` variables per obstacle, which the solver adds itself. To place them yourself, give the model `8 * n_obs` passive inputs after the controls (`NU = NU_CTRL + 8 * n_obs`; Python: `bicycle(n_obs=...)`).

### OBCA3D

Keeps a box-shaped body (a quadcopter, a robot's gripper or tool) at least `d_min` away from box obstacles, each with any rotation. The equations are those of [OBCA](#obca), with boxes in 3D.

- `n_obs`: the number of obstacles.
- `pose`: where the body is. Either the 7 indices of its position and unit quaternion `(x, y, z, qw, qx, qy, qz)` among the model's states (C++: `QuaternionPose<NX, ...>`), or C++/CUDA statements that set `pos[0..2]` and `R[0..8]` (row-major, body to world) from the state `x`, e.g. a robot arm's forward kinematics (C++: a struct with `eval` and optionally `jacobian`). `params`: runtime parameters `p[...]` of these statements. `jacobian_body`: their geometric Jacobian (default: finite differences).
- `obs_min`, `obs_max`: the corners of each obstacle before rotation, as `[x0, y0, z0, x1, ...]`. `obs_rot`: a 3x3 rotation matrix per obstacle about its center (default: none).
- `ego_g`: the body's box as distances from its reference point along its own axes `[+x, -x, +y, -y, +z, -z]` (m). `d_min`: the minimum distance (m).
- $\lambda_m$ and $\mu_m$ are `12` variables per obstacle, which the solver adds itself. Several bodies of one model can each have their own OBCA3D.

### SwarmCollision

Keeps every pair of planar agents apart. With $p_i$ the position of agent $i$:

```math
\lVert p_i - p_j \rVert_2 \ge 2 \cdot \mathrm{radius} + \varepsilon \qquad \text{for all } i < j
```

- `n_agents`: the number of agents. Each agent has state `[px, py, vx, vy]` and control `[ax, ay]`. The method needs `3` dual variables per pair of agents, which the solver adds itself when the model has `NU = 2 * n_agents`. To place them yourself (e.g. to warm-start them through `u_prev`, as the swarm example does), use `NU = 2 * n_agents + 3 * n_agents (n_agents - 1) / 2`.
- `radius`: each agent's radius (m). `epsilon`: $\varepsilon$, extra safety gap (m).
- `hildreth_sweeps` (default 3, compile-time) and `hildreth_tol` (default `1e-7`): how many passes the inner solver for the pair constraints makes per ADMM iteration, and the step size at which it stops early.

## Per-node values and masks

Arrays have `N + 1` rows, row `k` for node `k` (`NX` values for the state, `NU` for the inputs, which are optional). Row 0 is the fixed initial node, and row `N` of the cost is the terminal weight. Constraint parameters take `N + 1` entries: a vector of `Constraint::Params` in C++, or in Python one list per node with the same types and shapes as the compiled list. Any parameter can vary along the horizon, so each node $k$ has its own set $z_k \in \mathcal{C}_{1,k} \cap \mathcal{C}_{2,k} \cap \dots$ (`A, b`, `C, d`, cone slopes, ball centers and radii, OBCA obstacle poses), and the projections stay exact at each node.

The constraint list is compiled once with every constraint any node needs. A per-node on/off mask picks which ones apply at each node: bit `c` is the `c`-th constraint of the list (`Params::get<c>()`; in C++, `Constraint::bit<T>()` gives it by type). A constraint that is off at a node is skipped there entirely, so a constraint off everywhere gives the same result as not compiling it. In Python, `.at_nodes(...)` sets the initial mask, and `set_stage_constraint_mask` takes an `(N + 1, n_constraints)` bool table or `N + 1` bitmasks. The lists passed to `set_stage_constraint_params` set the whole mask: a constraint is on at a node unless that node's list gives `None` for it or its `at_nodes` leaves the node out. For updates at every solve, pack each distinct node once with `pack_constraint_params(list)` and pass the stacked `(N + 1, n_params)` rows instead; rows change only the parameter values and leave the mask as it is.

Per-node values and masks can change between solves without recompiling. A mask's first use re-captures the graph once; after that, a change only uploads `N + 1` integers. While none of these are set, the solver runs the default kernels at full speed.
