# Getting started

Install the package, then land a rocket, first in Python and then in C++. Every program has the same four parts: a **model**, its **constraints**, a **cost** with a target, and a call to `solve` at each control step.

## Install

<!-- README: Install -->

## Python

<!-- README: Python -->

## C++

<!-- README: C++ -->

## Use it in your CMake project

<!-- README: Using CUDA MPC in Your CMake Project -->

## Next steps

- **Change an example.** `examples.copy()` puts all Python examples into a folder of yours. Pick the one closest to your robot in [Examples](examples.md).
- **Add what your robot must not do.** [Constraints](constraints_overview.md) lists everything that can be combined.
- **Get it to converge.** If `stats["status"]` is often `iteration_limit`, go through [Tuning](tuning.md). The first step, changing `rho`, solves most cases.
