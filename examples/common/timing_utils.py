# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/BabakAkbari/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License with Citation Requirement (see LICENSE). Any public work that uses
# this code must cite: B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive
# Control," arXiv:2608.03051, 2026.

"""One timing statistic for every example, C++ and Python alike (same as sim::print_summary):
the median of the CPU wall-clock times of solver.solve(...), skipping the first solve (CUDA graph
capture and warm-up), and the rate 1000 / median_ms. tail_solve_ms gives the p99 and the maximum
over the same solves, the latency a real-time loop has to budget for; status_summary counts the
solve statuses."""

import numpy as np


def _ms_after_first(solve_ms=None, freq_hz=None):
    """Solve times in ms (given directly or as logged rates 1000 / ms), without the first solve
    (unless it is the only one)."""
    if solve_ms is None:
        f = np.asarray(freq_hz, dtype=np.float64).reshape(-1)
        solve_ms = np.where(f > 0.0, 1000.0 / np.maximum(f, 1e-12), 0.0)
    ms = np.asarray(solve_ms, dtype=np.float64).reshape(-1)
    return ms[1:] if ms.size > 1 else ms


def median_solve_ms(solve_ms):
    """Median solve time in ms over all solves but the first (the only one if there is just one)."""
    ms = _ms_after_first(solve_ms)
    return float(np.median(ms)) if ms.size else 0.0


def median_solve_hz(solve_ms=None, freq_hz=None):
    """Median solver rate 1000 / median_solve_ms; give the solve times or the logged rates (1000 / ms)."""
    ms = _ms_after_first(solve_ms, freq_hz)
    med = float(np.median(ms)) if ms.size else 0.0
    return 1000.0 / med if med > 0.0 else 0.0


def tail_solve_ms(solve_ms=None, freq_hz=None):
    """(p99, max) solve time in ms (nearest rank, as sim::print_summary) over all solves but the first."""
    ms = np.sort(_ms_after_first(solve_ms, freq_hz))
    if ms.size == 0:
        return 0.0, 0.0
    return float(ms[int(np.ceil(0.99 * ms.size)) - 1]), float(ms[-1])


def status_summary(statuses):
    """How many solves ended in each status (the "status" of the solve stats), as sim::print_summary."""
    n = lambda s: sum(1 for v in statuses if v == s)
    return (f"converged {n('converged')}/{len(statuses)} "
            f"(iteration limit {n('iteration_limit')}, non-finite {n('non_finite')})")
