# Neural networks

A small neural network can be part of the optimization problem. It helps where a formula is missing, but data is available:

| The network knows | Use it as | For example |
| --- | --- | --- |
| how good a state is | [a cost](#as-a-cost) | the value function of a reinforcement learning policy, for what comes after the horizon |
| how far away the obstacles are | [a constraint](#as-a-constraint) | a map learned from a range sensor |
| what the model gets wrong | [part of the dynamics](#in-the-dynamics) | grip, wind or an unknown payload |

The solver evaluates the network and its exact derivatives on the GPU. The size of the network is compiled into the solver, but its weights are not: **new weights take effect at the next solve, without recompiling**. So a network can keep learning while it controls the robot.

![A drone learns the map of an unknown room while it flies through it](../media/quad_learned_map_py.gif)

*A drone crosses a room that it does not know. In every control step, a small network learns from the range measurements how far the obstacles are, and the solver plans with what the network knows at that moment. The plans of all [four branches](multi_branch.md) keep clear of the learned map. They can cross a dotted box that the drone has not seen yet, and a branch that just started again needs a moment to find a valid plan.*

Run it yourself: [example with `compile_trainer`](../python/examples/quad_learned_map_py.py), [example with JAX](../python/examples/quad_learned_map_jax_py.py), or in the browser as a [Colab notebook](https://colab.research.google.com/github/Robora-Lab/CUDA-MPC/blob/main/notebooks/learned_map_colab.ipynb).

- [Describe the network](#describe-the-network)
- [As a cost](#as-a-cost)
- [As a constraint](#as-a-constraint)
- [In the dynamics](#in-the-dynamics)
- [New weights](#new-weights)
- [Learn while you control](#learn-while-you-control)
- [C++](#c)
- [Speed](#speed)

## Describe the network

The solver takes fully connected networks, in which every layer has an activation $a$ except the last:

```math
h_1 = a(W_1 x + b_1), \quad h_{i+1} = a(W_{i+1} h_i + b_{i+1}), \quad y = W_{\text{out}} h_L + b_{\text{out}}
```

The activation is `tanh`, `silu` or `elu`. These are smooth, which the solver needs for its derivatives, so `relu` is not supported. From PyTorch:

```python
import torch.nn as nn

net = nn.Sequential(nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1))
# ... train it ...
distance = cuda_mpc.TinyMLP.from_torch(net)          # its sizes and a copy of its weights
```

Without PyTorch, give the sizes and the weights: `cuda_mpc.TinyMLP(inputs=2, hidden=64, layers=2, activation="silu", weights=w)`. `w` holds, for each layer, the matrix row by row and then the bias.

The network gets the raw states and inputs. If you trained it on normalized inputs $(x - m) / s$, put that into the first layer:

```python
with torch.no_grad():
    net[0].bias -= net[0].weight @ (m / s)
    net[0].weight /= s
```

`inputs=` of the classes below selects the entries of $w = (x, u)$ that the network reads, by default the first ones.

## As a cost

`NeuralCost` adds the output of a network, times `scale`, to the cost. A typical case is the critic of a reinforcement learning policy, a network that estimates the reward still to come from a state. At the last step it stands for everything after the horizon, so the horizon can be short:

```python
value = cuda_mpc.NeuralCost(critic, scale=-1.0, reg=5.0).at_nodes([N])   # a reward: minus
solver = cuda_mpc.compile_solver(model, N=N, constraints=constraints, costs={"value": value})
```

`reg` keeps each SQP iteration near the previous plan. Raise it if the plan jumps back and forth; it does not change the solution. As with every [nonlinear cost](cost.md#nonlinear-costs), only the slope of the network is used, not its curvature.

## As a constraint

`NeuralInequality` keeps every output of the network at or above `margin`, here a distance to the obstacles learned as a function of the position:

```python
clear = cuda_mpc.NeuralInequality(distance, inputs=model.idx(["px", "py"]), margin=0.3)
solver = cuda_mpc.compile_solver(model, N=50, constraints={"limits": limits, "clear": clear})
```

The plan respects what the network says, not the real obstacle. Choose the margin larger than the largest error of the network, which you can measure on test points.

## In the dynamics

`NeuralDynamics` adds what the network learned to a model, $\dot x = f(x, u) + d(x, u)$, and is used like the model:

```python
learned = cuda_mpc.NeuralDynamics(quadrotor, residual, outputs=quadrotor.idx(["vx", "vy", "vz"]))
solver = cuda_mpc.compile_solver(learned, N=50, constraints=constraints)
```

`outputs` are the states whose derivatives are corrected, here the accelerations.

![A race car learns the grip of its tires while the track gets wet](../media/racing_learned_grip_py.gif)

*It starts to rain during a race, and all tires lose 40 % of their grip. Both cars solve the same problem. The gray one keeps the model of the dry car and slides off in a wet corner, and its race is over. The orange one compares its measured accelerations with the model in every control step, and the network learns the difference: it stays on the track all the time. Here is the [code](../python/examples/racing_learned_grip_py.py).*

The network does not replace the model. It starts at zero and only adds what is missing, so it needs little data.

**Practice first, then learn only the last layer.** A car has no time to learn from nothing: in the first wet corner, it is too late for a wrong guess. In the example, the network therefore practices before the race, in simulation, on 64 random tires. Its hidden layers then know how tires behave in general. In the race only the last layer is learned, by least squares on the newest measurements. This needs fractions of a second of data and less than 1 ms in every control step.

## New weights

```python
solver.update_weights(net)                           # a PyTorch network of the same layout
solver.update_weights(flat)                          # or all weights in one float32 array
solver.update_weights(flat, distance)                # which network, if the solver has several
```

A flat array has the order [described above](#describe-the-network). An array on the GPU (PyTorch, JAX, CuPy, Warp) is not copied to the CPU.

The next solve uses the new weights, and they never change during a solve. `scale`, `reg` and `margin` change with `update_cost` and `update_constraint`.

## Learn while you control

In each control step, first learn from the newest measurements, then solve:

```python
while flying:
    x, y = ...                                       # inputs for the network, and the outputs it should give
    weights = ...                                    # train
    solver.update_weights(weights)
    u, stats = solver.solve(state, u)                # plans with what was just learned
```

Training and solving run one after the other, so together they must take less time than one control step.

### Choose a trainer

You can train with any library. The solver only needs the weights. What matters for speed is that the GPU gets many training steps at once:

| Trainer | 40 training steps | Use it if |
| --- | --- | --- |
| [`cuda_mpc.compile_trainer`](python_api.md#neural-networks) | 2.5 ms | your loss is the mean squared error; you need no other library for the training |
| JAX, all steps in one `jax.jit` with `jax.lax.scan` | 2.8 ms | you use JAX, or need another loss or optimizer |
| PyTorch, one step in `torch.compile` | 15 ms | you use PyTorch and need another loss or optimizer |
| PyTorch, without `torch.compile` | 79 to 138 ms | a few training steps are enough |

*Each step uses 2048 samples. The network has 2 inputs, two hidden layers of 64 values and one output. Measured on an RTX 3060 Laptop GPU with PyTorch 2.9 and JAX 0.10.*

`compile_trainer` takes the steps of `torch.optim.Adam`:

```python
trainer = cuda_mpc.compile_trainer(distance, learning_rate=2e-3, average=0.98)
weights = torch.empty(distance.num_weights, device="cuda")

trainer.train(x, y, out=weights)                     # x: (steps, batch, inputs), y: (steps, batch, outputs)
solver.update_weights(weights)
```

For JAX, see the `train` function of [this example](../python/examples/quad_learned_map_jax_py.py). Note that Flax stores each matrix transposed.

**Use a running average of the weights.** Every training step shakes the weights a little, and the constraint with them. The average is steadier. `average=0.98` returns it; in PyTorch or JAX, compute `mean = 0.98 * mean + 0.02 * weights` after every training step.

### Does it fit into the control step?

The drone of the example controls at 10 Hz, so it has 100 ms. This is what one control step takes, as the median and the longest of a flight:

| In every control step | `compile_trainer` | JAX |
| --- | --- | --- |
| 1. Add the new measurements to the map | 1.3 ms (longest 2.9) | 0.8 ms (1.7) |
| 2. Learn: 320 training steps | 22.6 ms (23.7) | 19.1 ms (21.6) |
| 3. Give the weights to the solver | 0.1 ms (0.4) | 0.2 ms (0.6) |
| 4. Solve: horizon of 40 steps, 4 branches | 4.1 ms (7.8) | 3.7 ms (7.6) |
| **Total, of 100 ms** | **28 ms (32)** | **24 ms (31)** |

JAX compiles a function when it first runs, which takes seconds. Call it once before the robot moves, and keep the shapes of its arrays the same.

## C++

```cpp
using Net   = cuda_mpc::TinyMLP<2, 64, 2, 1, cuda_mpc::Activation::SiLU>;     // inputs, hidden, layers, outputs
using Clear = cuda_mpc::NeuralInequalitySet<Model, Net, cuda_mpc::Entries<0, 1>>;

cuda_mpc::NetworkWeights<Net> weights(values);       // std::vector<float>, in the order above
cuda_mpc::MPCSolver<Model, Clear> solver(50);

Clear::Params p;
p.weights = weights.data();                          // stays valid when the weights change
p.margin  = 0.3f;
solver.set_constraint_params(p);

solver.update_weights(weights, d_values, stream);    // new weights from GPU memory
```

`NeuralCost<Model, Net, Entries<...>>` and `NeuralDynamics<Model, Net, Outputs, Inputs>` work the same way. Keep `weights` alive as long as the solver.

Training, from `cuda_mpc/neural_training.cuh`:

```cpp
cuda_mpc::NetworkTrainer<Net> trainer(values, 2e-3f, 0.98f);          // first weights, learning rate, average
trainer.train(d_x, d_y, steps, batch, d_values, stream);              // then solver.update_weights(weights, d_values, stream)
```

## Speed

How much longer does a solve take with a network in it? This table gives the time of one SQP iteration, the step of the solver in which the network is evaluated. A solve takes a few of them.

| One SQP iteration | Small model (4 states, 2 inputs) | Larger model (8 states, 4 inputs) |
| --- | --- | --- |
| Without a network | 22 µs | 31 µs |
| With a network in the cost | 25 µs | 40 µs |
| With a network in a constraint | 31 µs | 42 µs |
| With a network in the dynamics | 31 µs | 54 µs |

*Horizon of 100 steps, network with two hidden layers of 64 values, RTX 3060 Laptop GPU.*

- **Smaller networks cost less.** With 32 instead of 64 values per layer, the network adds at most 8 µs.
- **The dynamics cost the most**, because the solver evaluates them several times per time step to integrate them.
- **A problem without a network is as fast as before**: none of this code is compiled into its solver.

Weights are 32-bit floats. We also tried 16-bit and 8-bit weights. They made no clear difference in speed at these sizes, and with 8 bits the drone came closer to the obstacles than its margin allows.
