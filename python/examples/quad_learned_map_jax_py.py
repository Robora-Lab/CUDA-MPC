#!/usr/bin/env python3
# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/Robora-Lab/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
# B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
# arXiv:2608.03051, 2026.

"""
Python example: a drone learns the map of an unknown room with JAX while it flies through it, with cuda_mpc.

Problem, model, cost, constraints, MPC, branches and animation are those of quad_learned_map_py.py.

Learning:    a small neural network d(x, y) learns the distance to the nearest obstacle from the range measurements, with
             320 steps of Adam in JAX in every control step. jax.jit and jax.lax.scan turn them into one call of about
             20 ms. Its new weights go to the solver in GPU memory (update_weights), which is never compiled again.

Needs JAX with CUDA.

Usage:
  python3 python/examples/quad_learned_map_jax_py.py
  python3 python/examples/quad_learned_map_jax_py.py --show
  python3 python/examples/quad_learned_map_jax_py.py --gif learned_map_jax.gif
"""
import os
import sys
from functools import partial

import numpy as np

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")  # JAX would take most of the GPU memory for itself
try:
    import jax
    import jax.numpy as jnp
    assert jax.default_backend() == "gpu"
except (ImportError, AssertionError):
    sys.exit("This example needs JAX with CUDA: https://docs.jax.dev/en/latest/installation.html")

from quad_learned_map_py import RANGE, ROOM, cuda_mpc, main


class JaxMap:
    """The distance to the obstacles as a neural network, learned from the scans so far. What no ray has reached counts as
    free, except next to a surface, on the far side of it: that is taken to be the obstacle."""
    FAR, DEPTH = 1.5, 0.8                                        # largest distance learned, depth assumed behind a surface (m)
    CELL = 0.1                                                   # the measurements are kept on a grid (m)

    def __init__(self, seed=0):
        self.key, *keys = jax.random.split(jax.random.PRNGKey(seed), 4)
        net = []                                                 # (W, b) of each layer, W of shape (outputs, inputs)
        for key, (inputs, outputs) in zip(keys, ((2, 64), (64, 64), (64, 1))):
            w = jax.random.uniform(key, (outputs, inputs + 1), minval=-1.0, maxval=1.0) / np.sqrt(inputs)
            net.append((w[:, :-1], w[:, -1]))
        net[-1] = (0.1 * net[-1][0], jnp.full(1, self.FAR, dtype=jnp.float32))      # nothing seen yet: free
        zeros = jax.tree_util.tree_map(jnp.zeros_like, net)
        self.adam = (net, zeros, zeros, net, jnp.zeros(()))      # network, two averages of Adam, running average of the network, steps
        self.cells = jnp.stack(jnp.meshgrid(*(jnp.arange(-h, h + 1e-3, self.CELL) for h in ROOM), indexing="ij"), -1)
        self.free = self.behind = jnp.zeros(self.cells.shape[:2], dtype=bool)
        self.weights = flat(net)
        self.spec = cuda_mpc.TinyMLP(inputs=2, hidden=64, layers=2, outputs=1, activation="silu", weights=self.weights)

    def add(self, p, rays, r, reach=RANGE):
        """Mark the cells that the rays of a scan passed, and those behind the surfaces they hit."""
        self.free, self.behind = mark(self.free, self.behind, p, rays, r, reach)

    def learn(self, steps):
        """Steps of Adam towards the distance on the grid, negative inside the obstacles."""
        self.key, key = jax.random.split(self.key)
        self.adam, self.weights = train(self.adam, self.cells, self.behind & ~self.free, key, steps)

    def __call__(self, p):
        return np.asarray(evaluate(self.adam[3], jnp.asarray(p, dtype=jnp.float32)))


def flat(net):
    """The weights in the order of cuda_mpc.TinyMLP."""
    return jnp.concatenate([part.ravel() for layer in net for part in layer])


@jax.jit
def evaluate(net, p):
    for W, b in net[:-1]:
        p = jax.nn.silu(p @ W.T + b)
    return (p @ net[-1][0].T + net[-1][1])[..., 0]


@jax.jit
def mark(free, behind, p, rays, r, reach):
    steps = jnp.arange(0.0, 8.0 + JaxMap.DEPTH, 0.5 * JaxMap.CELL)[:, None]                     # along every ray, up to 8 m
    cell = jnp.round((p + steps[..., None] * rays + ROOM) / JaxMap.CELL).astype(int)
    cell = jnp.where((cell >= 0).all(-1, keepdims=True), cell, free.size)                       # outside the room: dropped
    passed, hit = steps < r - 0.5 * JaxMap.CELL, (steps >= r) & (steps < r + JaxMap.DEPTH) & (r < reach - 1e-3)
    return free.at[cell[..., 0], cell[..., 1]].max(passed, mode="drop"), behind.at[cell[..., 0], cell[..., 1]].max(hit, mode="drop")


def distance_to(cells):
    """Distance from every cell of the grid to the nearest marked one, up to FAR: first along y, then along x."""
    reach = round(JaxMap.FAR / JaxMap.CELL)
    d = jnp.where(cells, 0.0, jnp.inf)
    for axis, n in ((1, cells.shape[1]), (0, cells.shape[0])):
        wide = jnp.pad(d, [(reach * (a == axis),) * 2 for a in (0, 1)], constant_values=jnp.inf)
        d = jnp.stack([jax.lax.slice_in_dim(wide, k, k + n, axis=axis) + (k - reach) ** 2 for k in range(2 * reach + 1)]).min(0)
    return jnp.minimum(JaxMap.CELL * jnp.sqrt(d), JaxMap.FAR)


@partial(jax.jit, static_argnames="steps")
def train(adam, cells, solid, key, steps):
    y = jnp.where(solid, -distance_to(~solid), distance_to(solid)).ravel()
    near = jnp.cumsum(y < 0.9 * JaxMap.FAR)                      # half of the points where there is something to learn
    pick = jax.random.randint(key, (steps, 2048), 0, len(y))
    some = jnp.searchsorted(near, jax.random.randint(key, (steps, 1024), 1, jnp.maximum(near[-1], 1) + 1))
    pick = jnp.where(near[-1] > 0, pick.at[:, 1024:].set(some), pick)

    def step(adam, pick):
        net, m, v, mean, k = adam
        g = jax.grad(lambda net: ((evaluate(net, cells.reshape(-1, 2)[pick]) - y[pick]) ** 2).mean())(net)
        k, each = k + 1, jax.tree_util.tree_map
        m, v = each(lambda m, g: 0.9 * m + 0.1 * g, m, g), each(lambda v, g: 0.999 * v + 0.001 * g * g, v, g)
        net = each(lambda w, m, v: w - 2e-3 * m / (1 - 0.9 ** k) / (jnp.sqrt(v / (1 - 0.999 ** k)) + 1e-8), net, m, v)
        mean = each(lambda a, w: a + 0.02 * (w - a), mean, net)  # a running average is a steadier map
        return (net, m, v, mean, k), None

    adam, _ = jax.lax.scan(step, adam, pick)                     # all steps in one call: this is what makes it fast
    return adam, flat(adam[3])


if __name__ == "__main__":
    main(JaxMap)
