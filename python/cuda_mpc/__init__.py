# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/Robora-Lab/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
# B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
# arXiv:2608.03051, 2026.

"""CUDA MPC: a GPU-native solver for model predictive control (MPC).

How it works
    1. Describe the system with a ModelSpec (or take a preset from cuda_mpc.models).
    2. List the constraints.
    3. compile_solver() builds a solver for your GPU, once; later runs load it from a cache.
    4. Call solver.solve(x, u_prev) in your control loop: it returns the input to apply now.

Example: move a cart 1 m and stop, with a limited force

    import cuda_mpc

    cart = cuda_mpc.ModelSpec(
        name="Cart", nx=2, nu=1,                       # state (position, velocity), input force
        dynamics_body="dx[0] = x[1]; dx[1] = u[0];",   # C++ code: dx/dt from x and u
        state_names=["position", "velocity"],          # optional, see Names and updates
    )
    limits = cuda_mpc.Box(u_min=[-2.0], u_max=[2.0])

    solver = cuda_mpc.compile_solver(cart, N=50, constraints=[limits])
    solver.set_options(dt=0.05, admm_iterations=500, rho=20.0)
    solver.set_cost(Q=[10.0, 1.0], R=[0.1])
    solver.set_reference([1.0, 0.0])                   # target state

    u, stats = solver.solve([0.0, 0.0], u_prev=[0.0])
    print(u, stats["status"], stats["solve_ms"])
    plan = solver.plan()                               # plan.x: the states, plan.u: the inputs

Constraints
    Box                     limits on the states and inputs
    LinearInequality        A w <= b
    AffineEquality          C w = d
    L2Ball                  norm limit, e.g. a maximum speed or thrust
    SecondOrderCone         friction cone, glideslope, thrust tilt
    AffineSecondOrderCone   any other second-order cone
    NonlinearInequality     g(w) <= 0, from your own function
    NonlinearEquality       g(w) = 0, from your own function
    NeuralInequality        a network stays above a margin, e.g. a learned distance to obstacles
    OBCA                    2D collision avoidance between polygons, e.g. a car
    OBCA3D                  3D collision avoidance between boxes, e.g. a drone or a gripper
    SwarmCollision          agents keep apart from each other
    Complementarity         0 <= a, 0 <= b, and at least one of them is zero, e.g. contact
    AffineComplementarity   the same with an affine expression
    SwitchComplementarity   switch between two modes
    VanishingQuadratic      a limit that applies only where a variable is positive
    Here w = (x, u) is the state followed by the input: entry i is x[i], entry nx + i is u[i].
    Extra optimization variables follow: entry model.global_idx(i) is glob[i], entry model.aux_idx(i) is aux[i].

Names and updates
    cart.idx("velocity")                               the index a constraint takes, here 1
    compile_solver(..., constraints={"limits": limits})
    solver.update_constraint("limits", u_max=[1.0])    new values for one constraint, without recompiling
    solver.update_cost("goal", params=[1.0, 2.0])      the same for a nonlinear cost
    solver.set_model_params(m=1.4)                     the same for the parameters in params_struct
    solver.set_options(rho=50.0)                       options not given stay as they are

Nonlinear costs
    NonlinearCost           a sum of squares of your own functions, e.g. the hand's distance to a point
    ScalarNonlinearCost     any smooth function, e.g. a reward for progress or a learned value function
    Pass them as compile_solver(..., costs=[...]); they are added to set_cost. update_cost changes targets and
    weights between solves, cost.at_nodes([N]) applies a cost to the last node only.

Neural networks
    TinyMLP                 a small network, TinyMLP.from_torch(net) takes one from PyTorch
    NeuralCost              its output as a cost, e.g. a trained critic at the last node
    NeuralDynamics          a model plus what a network learned about the real system
    solver.update_weights(weights) changes the weights from GPU memory, without recompiling.
    compile_trainer(net)    trains it on the GPU between two control steps

Extra optimization variables
    ModelSpec(..., n_global=1)   one value for the whole horizon, glob[0], e.g. the time a move takes
    ModelSpec(..., n_aux=1)      one value per time step, aux[0], e.g. the slack of a soft constraint
    Bounds: Box(global_min, global_max, aux_min, aux_max). Weights: set_cost(Q_global=..., Q_aux=...).
    Results: solver.predicted_global() and solver.predicted_aux(). See docs/extra_vars.md.

Python functions instead of C++ code
    def dynamics(x, u, p): return [x[1], u[0] / p.m]    with params_struct="float m = 1.0f;"
    ModelSpec(..., dynamics_body=dynamics). The same for g_body, r_body and eval_body of nonlinear constraints and
    costs. Use np.sin, np.where, ... The function becomes C++ with exact derivatives: docs/python_functions.md.

States and inputs on the GPU
    solver.solve_device(x, out=u)                       PyTorch, CuPy, JAX, Warp arrays, without copies to the CPU
    solver.solve_batch_device(xs, us, out=us)           K problems. See docs/gpu_arrays.md.
    set_reference_device, set_branch_references_device, set_branch_seeds_device: goals and starting plans
    solver.plan_device(out=plan)                        the whole plan

Multi-Branch MPC
    compile_solver(..., num_branches=K) solves the problem from K starting plans at once and returns the best
    result, e.g. left and right around an obstacle: see set_branch_seed_trajectory, help(cuda_mpc.BranchConfig)
    and docs/multi_branch.md. MPCSolver.solve_batch solves K separate problems at once.

More help
    help(cuda_mpc.compile_solver), help(cuda_mpc.SolverOptions), help(cuda_mpc.BranchConfig),
    help(cuda_mpc.BranchSelectorOptions), help(cuda_mpc.OBCA3D), ...
    python -m cuda_mpc               check the GPU, driver and compilers, and solve the example above
    python -m cuda_mpc examples      robots and vehicles to run, also with: from cuda_mpc import examples
    https://github.com/Robora-Lab/CUDA-MPC      documentation

Copyright (c) 2026 Babak Akbari and Melissa Greeff, MIT License
    If you use this code in your research, please cite:
    B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
    arXiv:2608.03051, 2026.
"""

__version__ = "1.5.0"  # the version in pyproject.toml

from . import models
from .compiler import BranchConfig, BranchSelectorOptions, MPCSolver, Plan, SolverOptions, compile_solver
from .constraints import (
    ConstraintSpec,
    Box,
    LinearInequality,
    AffineEquality,
    L2Ball,
    SecondOrderCone,
    AffineSecondOrderCone,
    NonlinearInequality,
    NonlinearEquality,
    OBCA,
    OBCA3D,
    SwarmCollision,
    Complementarity,
    AffineComplementarity,
    SwitchComplementarity,
    VanishingQuadratic,
)
from .costs import (
    CostSpec,
    NonlinearCost,
    ScalarNonlinearCost,
)
from .models import ModelSpec
from .neural import NeuralCost, NeuralDynamics, NeuralInequality, TinyMLP
from .training import NetworkTrainer, compile_trainer

__all__ = [
    "BranchConfig",
    "BranchSelectorOptions",
    "MPCSolver",
    "ModelSpec",
    "Plan",
    "SolverOptions",
    "compile_solver",
    "models",
    "ConstraintSpec",
    "CostSpec",
    "NonlinearCost",
    "ScalarNonlinearCost",
    "Box",
    "LinearInequality",
    "AffineEquality",
    "L2Ball",
    "SecondOrderCone",
    "AffineSecondOrderCone",
    "NonlinearInequality",
    "NonlinearEquality",
    "OBCA",
    "OBCA3D",
    "SwarmCollision",
    "Complementarity",
    "AffineComplementarity",
    "SwitchComplementarity",
    "VanishingQuadratic",
    "NeuralCost",
    "NeuralDynamics",
    "NeuralInequality",
    "TinyMLP",
]
