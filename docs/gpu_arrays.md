# Solving in GPU memory

`solve` takes the state from CPU memory and returns the input there. If your simulation or your policy runs on the GPU, that means a copy each way, and waiting. `solve_device` reads the state from GPU memory and writes the input to GPU memory, without either.

- [Python](#python)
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
- `out` is written in place. JAX arrays are not meant to change, so there use them for the state only, and an array of another library for `out`.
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

## C++

```cpp
void solve_device(const float* d_x, const float* d_u_prev, float* d_u_out, cudaStream_t stream = nullptr);
void solve_batch_device(const float* d_x, const float* d_u_prev, float* d_u_out, cudaStream_t stream = nullptr);
std::vector<SolveStats> wait();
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
