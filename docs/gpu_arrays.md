# Solving in GPU memory

`solve` takes the state from CPU memory and returns the input there. If your simulation or your policy runs on the GPU, that means a copy each way, and waiting. `solve_device` reads the state from GPU memory and writes the input to GPU memory, without either.

- [Python](#python)
- [References, starting plans and results](#references-starting-plans-and-results)
- [C++](#c)
- [What you can rely on](#what-you-can-rely-on)
- [Which one to use](#which-one-to-use)

## Python

```python
import torch

x = torch.tensor([5.0, -4.0, 20.0, -1.0, 1.0, -3.0], device="cuda")
u = torch.zeros(3, device="cuda")

for _ in range(100):
    solver.solve_device(x, out=u)              # u: the input to apply now
    x = simulate(x, u)                         # your simulation, on the GPU

stats = solver.wait()                          # the statistics of the last solve
plan = solver.plan()                           # its plan, as always
```

It works with any array that has `__cuda_array_interface__`, the common way to share GPU arrays: PyTorch tensors (which our tests use), CuPy, Warp, Numba, JAX. `cuda_mpc` itself needs none of these libraries.

- Arrays are `float32`, with their values one after the other (contiguous).
- `out` is written in place. JAX arrays are not meant to change, so there use them for the state only, and an array of another library for `out`. JAX computes its arrays in the background, so a call that takes one waits until it is ready.
- `u_prev` is the input applied before this step. Without it, that is the result of the last solve. It may be the same array as `out`.

**Many problems at once.** `solve_batch_device` solves `K = num_branches` problems, with one row each:

```python
solver = cuda_mpc.compile_solver(model, N=50, constraints=constraints, num_branches=256)
xs = torch.zeros(256, model.nx, device="cuda")
us = torch.zeros(256, model.nu, device="cuda")
solver.solve_batch_device(xs, us, out=us)      # the last inputs in, the new ones out
```

**Your own streams.** The arrays are taken to belong to the default stream, as in PyTorch unless you change it. Otherwise, name the stream:

```python
stream = torch.cuda.Stream()
with torch.cuda.stream(stream):
    solver.solve_device(x, out=u, stream=stream.cuda_stream)
```

## References, starting plans and results

The rest of a control step can stay on the GPU as well. All arrays hold one row of `NX + NU` values, the state and then the input, for each of the `N + 1` time steps. As in the plan, the input in row `k` is the one that led to the state in row `k`.

```python
solver.set_reference_device(ref)                     # (N+1, NX+NU): where to go
solver.solve_device(x, out=u)
solver.plan_device(out=plan)                         # (N+1, NX+NU): the whole plan
```

A goal that is the same at every step: `goal.expand(N + 1, -1).contiguous()`.

With `num_branches=K`, each problem of a batch can have its own goal, and each branch its own plan to start from, for example `K` proposals of a diffusion policy:

```python
solver.set_branch_references_device(goals)           # (K, N+1, NX+NU)
solver.set_branch_seeds_device(proposals)            # (K, N+1, NX+NU)
solver.solve_batch_device(xs, us, out=us)
solver.plan_device(out=plans)                        # (K, N+1, NX+NU): the plan of every branch
```

A starting plan has states as well as inputs. If your policy gives only inputs, simulate them first. Problems with `OBCA` take starting plans from the CPU only (`set_branch_seed_trajectory`).

A [neural network](neural.md) in the problem takes new weights from the GPU in the same way.

## C++

```cpp
void solve_device(const float* d_x, const float* d_u_prev, float* d_u_out, cudaStream_t stream = nullptr);
void solve_batch_device(const float* d_x, const float* d_u_prev, float* d_u_out, cudaStream_t stream = nullptr);
std::vector<SolveStats> wait();

void set_reference_device(const float* d_ref, cudaStream_t stream = nullptr);              // (N+1) x NX_BAR
void set_branch_references_device(const float* d_refs, cudaStream_t stream = nullptr);     // K x (N+1) x NX_BAR
void set_branch_seeds_device(const float* d_plans, cudaStream_t stream = nullptr);
void plan_device(float* d_plan, cudaStream_t stream = nullptr);                            // of the winner
void branch_plans_device(float* d_plans, cudaStream_t stream = nullptr);                   // of all branches
```

`d_x` holds `NX` floats and `d_u_out` `NU_CTRL`, for a batch `K` times as many. `d_u_prev` may be `nullptr` in `solve_device` and may equal `d_u_out`.

```cpp
solver.solve_device(d_x, nullptr, d_u, stream);              // returns without waiting for the result
my_simulation_kernel<<<1, 32, 0, stream>>>(d_x, d_u);        // runs after it
```

## What you can rely on

- **The same numbers.** The results are bit-identical to those of `solve` and `solve_batch`, and both can be mixed in any order. Warm starts carry over.
- **The right order.** The solve starts after the work already in your stream, and what you add to the stream later runs after the solve. You do not have to synchronize anything.
- **Updates in between.** `update_constraint`, `set_reference` and all others apply to the next solve, as usual.
- **A solve that fails** (a state that is not finite, for example) writes `u_prev` to `out`, and the next solve starts cold. This is decided on the GPU, so a loop that never calls `wait` recovers too.

## Which one to use

Use `solve` if the state comes from a sensor or a CPU simulation, and `solve_device` if it is already on the GPU. On an RTX 3060 Laptop GPU, for the rocket landing with `N = 100` and 100 ADMM iterations, from a PyTorch tensor to a PyTorch tensor:

| | Time |
| --- | --- |
| `solve`, with the tensors copied to the CPU and back | 436 µs |
| `solve_device` | 352 µs |
