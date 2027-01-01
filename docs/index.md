---
title: CUDA MPC
template: home.html
hide: [navigation, toc]
---

<div class="lead" markdown>
<div markdown>

## Overview

CUDA MPC solves nonlinear model predictive control (MPC) problems on an NVIDIA GPU. At each control step, MPC plans the motion over a fixed number of time steps and applies the first input of the plan.

A problem consists of a model, constraints and a cost, written in Python or C++. It is compiled once, and `solve` is then called at each control step with the measured state.

[Getting started](getting_started.md)

</div>
<div markdown>

```python
import cuda_mpc

cart = cuda_mpc.ModelSpec(
    name="Cart", nx=2, nu=1,                       # state (position, velocity), input force
    dynamics_body="dx[0] = x[1]; dx[1] = u[0];",   # C++ code: dx/dt from x and u
)
solver = cuda_mpc.compile_solver(cart, N=50, constraints=[cuda_mpc.Box(u_min=[-2.0], u_max=[2.0])])
solver.set_options(dt=0.05, admm_iterations=500, rho=20.0, exit_tol=1e-5, rel_tol=1e-5)
solver.set_cost(Q=[10.0, 1.0], R=[0.1])
solver.set_reference([1.0, 0.0])                   # move 1 m and stop

u, stats = solver.solve([0.0, 0.0], u_prev=[0.0])  # the input to apply now
```

</div>
</div>

## Examples

Closed-loop simulations. The rates are median solve rates on an NVIDIA GeForce RTX 3060 Laptop GPU.

<div class="reel" markdown>

[![A Unitree G1 humanoid does a backflip](assets/unitree_g1_backflip_py.gif){ loading=lazy } **Humanoid backflip** 1,465 Hz](../python/examples/unitree_g1_flip_py.py)

[![A robot arm picks up a peg and inserts it](assets/franka_pick_and_insert_py.gif){ loading=lazy } **Pick and insert** 94 Hz](../python/examples/franka_pick_and_insert_py.py)

[![A race car on a hairpin circuit](assets/mpcc_racing_py.gif){ loading=lazy } **Racing on a hairpin circuit** 292 Hz](../python/examples/mpcc_racing_py.py)

</div>

[All examples](examples.md) and [benchmarks](benchmarks.md)

## Scope

Problems are nonconvex in general, so a result is a local solution. ADMM gives moderate accuracy, in single precision. Each new model or set of constraint types needs `nvcc` to compile it once. [What to expect](how_it_works.md#what-to-expect)
