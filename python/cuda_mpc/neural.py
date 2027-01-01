# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/Robora-Lab/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
# B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
# arXiv:2608.03051, 2026.

"""Small neural networks inside the solver: a learned cost, constraint or part of the dynamics. Their weights can change at any
time (MPCSolver.update_weights), from GPU memory and without recompiling (docs/neural.md).
"""

from dataclasses import dataclass, fields
from typing import List, Optional, Sequence

import numpy as np

from .constraints import ConstraintSpec
from .costs import CostSpec
from .models import ModelSpec

_ACTIVATIONS = {"tanh": "Tanh", "silu": "SiLU", "elu": "ELU"}


class TinyMLP:
    """A fully connected network: layers hidden layers of hidden values, each followed by the activation, then a linear layer.

        critic = cuda_mpc.TinyMLP.from_torch(net)                       # an nn.Sequential, with its weights
        critic = cuda_mpc.TinyMLP(inputs=4, hidden=64, layers=2)        # weights follow, with MPCSolver.update_weights

    Use it in a NeuralCost, a NeuralInequality or NeuralDynamics. The sizes are compiled in, the weights are not.

    Args:
        inputs, outputs: numbers of inputs and outputs.
        hidden: size of every hidden layer, e.g. 16 to 64.
        layers: number of hidden layers.
        activation: "tanh", "silu" or "elu".
        weights: num_weights values: for each layer the matrix (row by row), then the bias, which is the order of
            torch.nn.utils.parameters_to_vector(net.parameters()). Default: all 0, for a network that gives 0.
    """

    def __init__(self, inputs: int, hidden: int = 64, layers: int = 2, outputs: int = 1, activation: str = "tanh", weights=None):
        self.inputs, self.hidden, self.layers, self.outputs = (int(v) for v in (inputs, hidden, layers, outputs))
        if min(self.inputs, self.hidden, self.layers, self.outputs) < 1:
            raise ValueError("TinyMLP: inputs, hidden, layers and outputs must be >= 1")
        if activation not in _ACTIVATIONS:
            raise ValueError(f"TinyMLP: activation must be one of {', '.join(map(repr, _ACTIVATIONS))}, got {activation!r}")
        self.activation = activation
        self.weights = None if weights is None else self._flat(weights)

    @classmethod
    def from_torch(cls, net) -> "TinyMLP":
        """The sizes, the activation and a copy of the weights of a PyTorch network: Linear layers with one activation between
        them, and none at the end."""
        parts = [m for m in net.modules() if not list(m.children())]
        linear, between = parts[::2], parts[1::2]
        kinds = {type(m).__name__.lower() for m in between}
        plain = (len(parts) >= 3 and len(parts) % 2 == 1 and all(type(m).__name__ == "Linear" and m.bias is not None for m in linear)
                 and len(kinds) == 1 and kinds <= set(_ACTIVATIONS) and all(getattr(m, "alpha", 1.0) == 1.0 for m in between))
        if not plain or len({m.out_features for m in linear[:-1]}) != 1:
            raise ValueError("TinyMLP.from_torch: expected Linear, activation, ..., Linear with bias, hidden layers of one size and "
                             f"one activation out of {', '.join(_ACTIVATIONS)} (elu with alpha = 1), got {parts}")
        return cls(linear[0].in_features, linear[0].out_features, len(between), linear[-1].out_features, kinds.pop(),
                   np.concatenate([p.detach().cpu().numpy().reshape(-1) for m in linear for p in (m.weight, m.bias)]))

    @property
    def num_weights(self) -> int:
        h = self.hidden
        return (self.inputs + 1) * h + (self.layers - 1) * (h + 1) * h + (h + 1) * self.outputs

    def _flat(self, weights) -> np.ndarray:
        w = np.ascontiguousarray(weights, dtype=np.float32).reshape(-1)
        if w.size != self.num_weights:
            raise ValueError(f"TinyMLP: expected {self.num_weights} weights, got {w.size}")
        return w

    def cpp_type(self) -> str:
        return (f"cuda_mpc::TinyMLP<{self.inputs}, {self.hidden}, {self.layers}, {self.outputs}, "
                f"cuda_mpc::Activation::{_ACTIVATIONS[self.activation]}>")

    @property
    def cpp_weights(self) -> str:
        """Stands for the address of the weights in the generated code, until every network of the solver has its number"""
        return f"@weights of {id(self)}@"


def _entries(indices: Optional[Sequence[int]], n: int, limit: int, what: str) -> str:
    """The C++ type that names n entries below limit (None: the first ones)"""
    if indices is None:
        if n > limit:
            raise ValueError(f"{what}: the network has {n}, there are only {limit}")
        return "cuda_mpc::Entries<>"
    idx = [int(i) for i in np.asarray(indices).reshape(-1)]
    if len(idx) != n or len(set(idx)) != n or not all(0 <= i < limit for i in idx):
        raise ValueError(f"{what}: expected {n} different positions from 0 to {limit - 1}, got {idx}")
    return f"cuda_mpc::Entries<{', '.join(map(str, idx))}>"


@dataclass(eq=False)
class NeuralCost(CostSpec):
    """scale * V(...) for a network V with one output, e.g. the critic of a trained policy as the cost of the last state:

        costs={"critic": cuda_mpc.NeuralCost(critic, scale=-1.0, reg=5.0).at_nodes([N])}     # V is a reward here

    Args:
        net: the TinyMLP.
        inputs: the entries of w = (x, u, glob, aux) that it reads, e.g. model.idx(["px", "py"]). Default: the first ones,
            which are the states.
        scale: factor of the output.
        reg: holds each SQP iteration near the previous plan. Raise it when the plan jumps back and forth; it does not change
            the solution.

    scale and reg can change without recompiling (MPCSolver.update_cost), and the weights with MPCSolver.update_weights.
    """

    net: TinyMLP
    inputs: Optional[Sequence[int]] = None
    scale: float = 1.0
    reg: float = 0.0

    def __post_init__(self):
        if self.net.outputs != 1:
            raise ValueError(f"NeuralCost: the network must have one output, got {self.net.outputs}")
        if self.reg < 0.0:
            raise ValueError("NeuralCost: reg must be >= 0")

    def cpp_type(self, model_name: str, nx_bar: int) -> str:
        return f"cuda_mpc::NeuralCost<{model_name}, {self.net.cpp_type()}, {_entries(self.inputs, self.net.inputs, nx_bar, 'NeuralCost: inputs')}>"

    def pack_params(self, nx_bar: int) -> np.ndarray:
        return np.array([self.scale, self.reg], dtype=np.float32)

    def cpp_unpack_params(self, var_expr: str, ptr_expr: str, offset: int, nx_bar: int) -> tuple:
        return [f"{var_expr} = {{{self.net.cpp_weights}, {ptr_expr}[{offset}], {ptr_expr}[{offset + 1}]}};"], offset + 2


@dataclass(eq=False)
class NeuralInequality(ConstraintSpec):
    """d(...) >= margin for every output of a network d, e.g. a learned distance to the obstacles:

        constraints=[cuda_mpc.NeuralInequality(distance, inputs=model.idx(["px", "py", "pz"]), margin=0.3)]

    It is linearized once per SQP iteration, like NonlinearInequality.

    Args:
        net: the TinyMLP.
        inputs: the entries of w = (x, u, glob, aux) that it reads. Default: the first ones, which are the states.
        margin: smallest value allowed. Can change without recompiling (MPCSolver.update_constraint).
    """

    net: TinyMLP
    inputs: Optional[Sequence[int]] = None
    margin: float = 0.0

    def cpp_type(self, model_name: str, nx_bar: int) -> str:
        return (f"cuda_mpc::NeuralInequalitySet<{model_name}, {self.net.cpp_type()}, "
                f"{_entries(self.inputs, self.net.inputs, nx_bar, 'NeuralInequality: inputs')}>")

    def pack_params(self, nx_bar: int) -> np.ndarray:
        return np.array([self.margin], dtype=np.float32)

    def cpp_unpack_params(self, var_expr: str, ptr_expr: str, offset: int, nx_bar: int) -> tuple:
        return [f"{var_expr}.weights = {self.net.cpp_weights}; {var_expr}.margin = {ptr_expr}[{offset}];"], offset + 1


class NeuralDynamics(ModelSpec):
    """A model plus what a network learned about the difference to the real system (friction, wind, ...):
    dx/dt = f(x, u) + d(x, u). Use it like the model itself:

        learned = cuda_mpc.NeuralDynamics(quadrotor, residual, outputs=quadrotor.idx(["vx", "vy", "vz"]))

    Args:
        model: the ModelSpec for f.
        net: the TinyMLP for d.
        outputs: the states to whose derivatives the outputs are added. Default: the first ones.
        inputs: the entries of (x, u, glob) that the network reads. Default: the first ones.
    """

    def __init__(self, model: ModelSpec, net: TinyMLP, outputs: Optional[Sequence[int]] = None, inputs: Optional[Sequence[int]] = None):
        if model.is_lti:
            raise ValueError("NeuralDynamics: the sum is not linear, so the model needs is_lti=False")
        self.base, self.net = model, net
        for f in fields(ModelSpec):
            setattr(self, f.name, getattr(model, f.name))
        self.name = model.name + "_Neural"
        self._cpp = (f"using {self.name} = cuda_mpc::NeuralDynamics<{model.name}, {net.cpp_type()}, "
                     f"{_entries(outputs, net.outputs, model.nx, 'NeuralDynamics: outputs')}, "
                     f"{_entries(inputs, net.inputs, model.nx + model.nu_dyn, 'NeuralDynamics: inputs')}>;")

    def emit_cpp_struct(self) -> str:
        return self.base.emit_cpp_struct() + "\n" + self._cpp


def networks(*specs) -> List[TinyMLP]:
    """Every network of the model, constraints and costs, once"""
    found = []
    for s in specs:
        net = getattr(s, "net", None)
        if isinstance(net, TinyMLP) and not any(net is f for f in found):
            found.append(net)
    return found
