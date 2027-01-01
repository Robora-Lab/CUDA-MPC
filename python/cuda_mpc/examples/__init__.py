# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/Robora-Lab/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
# B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
# arXiv:2608.03051, 2026.

"""Ready-to-run examples: robots and vehicles controlled by CUDA MPC in simulation.

    from cuda_mpc import examples

    examples.run("rocket_landing")     # solve it and save the animation; a notebook also shows it
    examples.copy()                    # copy the scripts to a folder, to read and change them

Examples
    drift_parking             car: handbrake turn into a parallel slot
    franka_peg_in_hole        Franka FR3 arm: put a held peg into a tilted hole
    franka_pick_and_insert    Franka FR3 arm: pick up a peg, then put it into a tilted hole
    franka_taskspace_fk       Franka FR3 arm: follow a curve with the tool tip around a moving box
    mpcc_racing               car: race a hairpin circuit, with progress as the cost
    orbital_docking           spacecraft: rendezvous and docking
    parallel_parking          car: park between two cars
    quad_flip_circle          quadrotor: fast vertical circle, upside down at the top
    quad_learned_map          quadrotor: learn the map of an unknown room while flying through it (needs PyTorch)
    quad_learned_map_jax      the same with the network trained in JAX (needs JAX with CUDA)
    quad_moving_intercept     quadrotor: land on a moving platform in the shortest time
    quad_safety_bubble        quadrotor: fly between moving obstacles with the largest safety bubble
    racing_learned_grip       car: learn the grip of the tires while the race track gets wet (needs PyTorch)
    racing_overtake_curved_homotopy  car: overtake on a curved road, with one and with four branches
    racing_overtake_homotopy  car: overtake in dense traffic, with one and with four branches
    reverse_parking_rotated   car: reverse into a bay between two rotated cars
    rocket_landing            rocket: powered descent to a soft landing
    u_parking_homotopy        car: park in a U-shaped bay from behind, with one and with four branches
    unitree_g1_box_push       Unitree G1 humanoid: walk to a box and push it to a target
    unitree_g1_flip           Unitree G1 humanoid: backflip (or "--flip", "front")
    unitree_g1_walk           Unitree G1 humanoid: walk

The first run of an example compiles its solver, which takes from seconds to a few minutes.
Animations need: pip install matplotlib

In a terminal:
    python -m cuda_mpc examples                                     this list
    python -m cuda_mpc examples rocket_landing --gif rocket.gif     run one

Copyright (c) 2026 Babak Akbari and Melissa Greeff, MIT License
    If you use this code in your research, please cite:
    B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
    arXiv:2608.03051, 2026.
"""

import base64
import importlib.metadata
import importlib.util
import os
import shutil
import subprocess
import sys

__all__ = ["run", "copy"]

_HERE = os.path.dirname(os.path.abspath(__file__))
# The scripts, the helpers they share and the license, installed with the package or in the repository when run from
# a checkout
_SCRIPTS, _COMMON = os.path.join(_HERE, "python"), os.path.join(_HERE, "common")
if not os.path.isdir(_SCRIPTS):
    _ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
    _SCRIPTS, _COMMON = os.path.join(_ROOT, "python", "examples"), os.path.join(_ROOT, "examples", "common")

_SOURCE = "https://github.com/Robora-Lab/CUDA-MPC/blob/main/python/examples"
_PAPER = 'B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control," arXiv:2608.03051, 2026'


def _license():
    if _SCRIPTS != os.path.join(_HERE, "python"):
        return os.path.join(_ROOT, "LICENSE")
    return next(f.locate() for f in importlib.metadata.files("cuda-mpc") if f.name == "LICENSE")


def _names():
    return sorted(f[:-len("_py.py")] for f in os.listdir(_SCRIPTS) if f.endswith("_py.py"))


def _run_script(name, options):
    """Run an example's script with this Python and this cuda_mpc, printing its output as it comes."""
    if name not in _names():
        raise ValueError(f"no example {name!r}; choose one of: {', '.join(_names())}")
    path = os.pathsep.join(filter(None, [os.path.dirname(os.path.dirname(_HERE)), os.environ.get("PYTHONPATH")]))
    command = [sys.executable, "-u", os.path.join(_SCRIPTS, f"{name}_py.py"), *options]
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          env={**os.environ, "PYTHONPATH": path}) as process:
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
        except BaseException:  # e.g. a notebook's stop button
            process.kill()
            raise
    if process.returncode == 0:
        print(f"\nSource: {_SOURCE}/{name}_py.py\nPlease cite: {_PAPER}")
    return process.returncode


def _show_in_notebook(gif):
    shell = sys.modules["IPython"].get_ipython() if "IPython" in sys.modules else None
    if hasattr(shell, "kernel"):
        from IPython.display import HTML, display
        with open(gif, "rb") as f:  # as HTML: not every notebook viewer shows image/gif outputs
            data = base64.b64encode(f.read()).decode()
        display(HTML(f'<img src="data:image/gif;base64,{data}" width="900">'))


def run(name: str, *options: str, animate: bool = True) -> None:
    """Run an example: simulate the system under MPC, print the results and save the animation.

    Args:
        name: the example, e.g. "rocket_landing". help(cuda_mpc.examples) lists them all.
        options: command-line options of the script, e.g. run("unitree_g1_flip", "--flip", "front").
        animate: save the animation as <name>.gif in the current folder and show it in a notebook. This can
            take longer than the simulation; False only solves.
    """
    gif = f"{name}.gif"
    if animate:
        if importlib.util.find_spec("matplotlib") is None:
            raise ImportError("animations need matplotlib. Run: pip install matplotlib, or use animate=False")
        options += ("--gif", gif)
    code = _run_script(name, options)
    if code != 0:
        raise RuntimeError(f"example {name} failed (exit code {code}); see its output above")
    if animate:
        _show_in_notebook(gif)


def copy(folder: str = "cuda_mpc_examples") -> str:
    """Copy all example scripts and their license to a new folder, to read and change them. The scripts
    are in python/examples/ and run on their own, e.g. python cuda_mpc_examples/python/examples/rocket_landing_py.py. Returns the folder."""
    if os.path.exists(folder):
        raise FileExistsError(f"{folder} already exists; give another folder")
    ignore = shutil.ignore_patterns("__pycache__")
    shutil.copytree(_SCRIPTS, os.path.join(folder, "python", "examples"), ignore=ignore)
    shutil.copytree(_COMMON, os.path.join(folder, "examples", "common"), ignore=ignore)
    shutil.copy(_license(), folder)
    return folder
