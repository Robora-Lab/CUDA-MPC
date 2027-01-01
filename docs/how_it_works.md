# How it works

CUDA MPC splits a planning problem into many small ones that a GPU can solve at the same time. This page is a short tour of the method; the [paper](https://arxiv.org/abs/2608.03051) has the derivation and the comparisons with other solvers.

## The problem

At every control step, MPC looks $N$ time steps ahead and finds the cheapest motion from the present state that respects the limits:

```math
\begin{aligned}
\min_{x,\,u}\quad & \sum_{k=1}^{N} \ell_k(x_k, u_{k-1}) + L(x_k, u_{k-1}) \\
\text{s.t.}\quad & x_0 = x^{\mathrm{measured}}, \qquad x_{k+1} = f(x_k, u_k), \qquad (x_k, u_{k-1}) \in \mathcal{C}_1 \cap \dots \cap \mathcal{C}_m .
\end{aligned}
```

Here $\ell_k$ is the quadratic cost and $L$ your nonlinear costs ([Cost function](cost.md)), $f$ is one time step of the model, and each $\mathcal{C}_i$ is one constraint. The robot applies the first input $u_0$, measures its new state and solves again. The faster the solve, the longer the horizon or the more detailed the model can be.

## Two loops

1. **Outer loop (SQP).** The dynamics and nonlinear constraints are linearized around the current plan, and a [nonlinear cost](cost.md#nonlinear-costs) is replaced by a quadratic one, which gives a quadratic problem. At the current plan $(\bar x, \bar u)$ the dynamics become $x_{k+1} \approx A_k x_k + B_k u_k + c_k$, with $A_k = \partial f / \partial x$ and $B_k = \partial f / \partial u$. `sqp_iterations` sets how many times this is repeated in one solve.
2. **Inner loop (ADMM).** The quadratic problem is split into small pieces that agree with each other over the iterations. `admm_iterations` is the most it may take.

Each solve starts from the previous plan, shifted by one step, so few iterations are usually enough in closed loop.

## Every time step in parallel

![The nodes of a plan, spread over GPU cores](assets/horizon.svg)

Classic solvers sweep through the horizon, one time step after another. Here the splitting cuts the horizon between the steps instead. Each step keeps its own copy of the variables it shares with its neighbor, and ADMM drives the copies together. In every iteration, all steps do the same small jobs at the same time:

- solve a small linear system, whose inverse was computed once per linearization;
- project onto the constraints;
- exchange copies with the neighboring step, and update the multipliers.

Each constraint also has its own copy. With $z$ the variables of a time step, $y_i$ the copy of constraint $i$ and $\phi_i$ its multiplier (scaled), an iteration does

```math
y_i \leftarrow \Pi_{\mathcal{C}_i}(z + \phi_i), \qquad \phi_i \leftarrow \phi_i + z - y_i, \qquad \Pi_{\mathcal{C}}(v) = \arg\min_{y \in \mathcal{C}} \lVert y - v \rVert_{\rho}^2 .
```

Each copy is projected $(\Pi)$ alone, exactly, in the metric given by the penalty `rho`. So constraints of different kinds can be combined: none depends on the others.

## One kernel for the whole solve

A GPU loses time when it starts kernels, moves data through its large but slow memory, or makes all threads wait for each other. CUDA MPC avoids all three:

- **One fused kernel** runs all ADMM iterations. Nothing returns to the CPU in between.
- **On-chip memory.** Each block of threads holds a segment of the horizon and keeps its variables in fast shared memory.
- **Only neighbors talk.** Blocks exchange the values at their borders directly, through small mailboxes with flags. No barrier stops the whole GPU.

The complete solve, with linearization and warm start, is recorded once as a CUDA graph and then replayed.

## A solver per problem

The model and the *types* of the constraints are compiled in, so the GPU code contains only what your problem needs. Everything else can change between two solves without compiling again: obstacle positions, limits, costs, references and the horizon length for a new solver.

## What to expect

- The problems are nonconvex in general, so the result is a **local** solution. [Multi-Branch MPC](multi_branch.md) helps when there are several.
- ADMM reaches moderate accuracy in few iterations, but high accuracy takes many. Check `stats["status"]`, and see [Tuning](tuning.md) if a solve ends at the iteration limit.
- Computation is in single precision.
