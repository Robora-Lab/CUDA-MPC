# Python API

Everything here is also in the package's own help: start with `help(cuda_mpc)`.

## Build a solver

::: cuda_mpc.compile_solver

::: cuda_mpc.ModelSpec

::: cuda_mpc.models
    options:
      members: [pendulum, cartpole, bicycle, rocket]

## Solve

::: cuda_mpc.MPCSolver

::: cuda_mpc.Plan
    options:
      members: false

::: cuda_mpc.SolverOptions
    options:
      members: false

## Multi-Branch MPC

::: cuda_mpc.BranchConfig
    options:
      members: false

::: cuda_mpc.BranchSelectorOptions
    options:
      members: false

## Nonlinear costs

::: cuda_mpc.NonlinearCost
    options:
      members: false

::: cuda_mpc.ScalarNonlinearCost
    options:
      members: false

## Neural networks

::: cuda_mpc.TinyMLP
    options:
      members: false

::: cuda_mpc.NeuralCost
    options:
      members: false

::: cuda_mpc.NeuralInequality
    options:
      members: false

::: cuda_mpc.NeuralDynamics
    options:
      members: false

::: cuda_mpc.compile_trainer

::: cuda_mpc.NetworkTrainer

## Constraints

::: cuda_mpc.Box
    options:
      members: false

::: cuda_mpc.LinearInequality
    options:
      members: false

::: cuda_mpc.AffineEquality
    options:
      members: false

::: cuda_mpc.L2Ball
    options:
      members: false

::: cuda_mpc.SecondOrderCone
    options:
      members: false

::: cuda_mpc.AffineSecondOrderCone
    options:
      members: false

::: cuda_mpc.NonlinearInequality
    options:
      members: false

::: cuda_mpc.NonlinearEquality
    options:
      members: false

::: cuda_mpc.OBCA
    options:
      members: false

::: cuda_mpc.OBCA3D
    options:
      members: false

::: cuda_mpc.SwarmCollision
    options:
      members: false

::: cuda_mpc.Complementarity
    options:
      members: false

::: cuda_mpc.AffineComplementarity
    options:
      members: false

::: cuda_mpc.SwitchComplementarity
    options:
      members: false

::: cuda_mpc.VanishingQuadratic
    options:
      members: false

