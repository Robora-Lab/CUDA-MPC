// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/Robora-Lab/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
// B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
// arXiv:2608.03051, 2026.
//
// Regression test: invalid input and resource failures raise C++ exceptions (never std::exit),
// and a solver stays usable after a rejected call.

#include <cuda_mpc/cuda_mpc.cuh>
#include <cstdio>
#include <cstring>
#include <stdexcept>

struct Integrator {
    static constexpr int NX = 2, NU_CTRL = 1, NU = 1;
    using Params = cuda_mpc::EmptyParams;
    __host__ __device__ static void dynamics(const float* x, const float* u, float* dx, const Params&) {
        dx[0] = x[1]; dx[1] = u[0];
    }
    __host__ __device__ static void jacobian(const float*, const float*, float* Jx, float* Ju, const Params&) {
        Jx[0] = 0.0f; Jx[1] = 1.0f; Jx[2] = 0.0f; Jx[3] = 0.0f;
        Ju[0] = 0.0f; Ju[1] = 1.0f;
    }
};

using Solver = cuda_mpc::MPCSolver<Integrator>;

static void configure(Solver& s) {
    std::vector<float> Q = {10.0f, 1.0f, 0.1f}, xmin(3, -1e7f), xmax(3, 1e7f);
    xmin[2] = -2.0f; xmax[2] = 2.0f;
    s.set_cost_and_bounds(Q, Q, xmin, xmax, {50.0f, 50.0f}, {50.0f}, {0.0f}, 0.05f);
    cuda_mpc::SolverOptions o; o.exit_tol = o.rel_tol = 0.0f;
    o.sqp_iterations = 1; o.admm_iterations = 200; o.dt = 0.05f;
    s.set_options(o);
    s.set_constant_reference({0.0f, 0.0f});
}

template <typename Ex, typename F>
static bool expect_throw(const char* name, F&& f, const char* must_contain = nullptr) {
    try {
        f();
    } catch (const Ex& e) {
        const bool ok = !must_contain || std::strstr(e.what(), must_contain) != nullptr;
        printf("[%s] %-38s threw: %s\n", ok ? "ok" : "FAIL", name, e.what());
        return ok;
    } catch (const std::exception& e) {
        printf("[FAIL] %-38s threw unexpected exception type: %s\n", name, e.what());
        return false;
    }
    printf("[FAIL] %-38s did not throw\n", name);
    return false;
}

int main() {
    bool ok = true;

    ok &= expect_throw<std::invalid_argument>("horizon N = 0", [] { Solver s(0); });

    Solver s(20);
    configure(s);
    ok &= expect_throw<std::invalid_argument>("solve() with short x_curr", [&] { s.solve({1.0f}, {0.0f}); });

    // The same solver must still work after the rejected call
    auto u = s.solve({1.0f, 0.0f}, {0.0f});
    const bool usable = u.size() == 1 && std::isfinite(u[0]) && u[0] < 0.0f;
    printf("[%s] %-38s u0 = %.4f\n", usable ? "ok" : "FAIL", "solver usable after rejected call", u.empty() ? 0.0f : u[0]);
    ok &= usable;

    // A horizon far beyond one cooperative launch must fail with a clear message, not a warning.
    // (Memory may also run out first on small GPUs: either error type is acceptable.)
    ok &= expect_throw<std::runtime_error>("oversized horizon", [] {
        Solver big(4000000);
        configure(big);
        big.solve({1.0f, 0.0f}, {0.0f});
    });

    // A fresh solver must still work after the failed one was destroyed
    Solver s2(20);
    configure(s2);
    auto u2 = s2.solve({1.0f, 0.0f}, {0.0f});
    const bool same = u2.size() == 1 && u2[0] == u[0];
    printf("[%s] %-38s u0 = %.4f\n", same ? "ok" : "FAIL", "new solver after failure", u2.empty() ? 0.0f : u2[0]);
    ok &= same;

    printf("%s\n", ok ? "ERROR_HANDLING_TEST PASS" : "ERROR_HANDLING_TEST FAIL");
    return ok ? 0 : 1;
}
