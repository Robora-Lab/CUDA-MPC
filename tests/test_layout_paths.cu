// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/Robora-Lab/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
// B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
// arXiv:2608.03051, 2026.
//
// Regression test: the same linear dynamics solved through every layout and
// linearization code path must yield the same first control. Any mismatch is a layout bug.

#include <cuda_mpc/cuda_mpc.cuh>
#include <cstdio>
#include <cmath>

// Chain of 4 double integrators: NX = 8, NU = 4 -> NX_BAR = 12 (> 8: warp linearization)
template <bool BIG, bool LTI, bool SMEM = !BIG>
struct Chain {
    static constexpr int NX = 8;
    static constexpr int NU = 4;
    static constexpr bool BIG_LAYOUT     = BIG;
    static constexpr bool IS_LTI         = LTI;
    static constexpr bool USE_SMEM_CACHE = SMEM;
    using Params = cuda_mpc::EmptyParams;
    __host__ __device__ static void dynamics(const float* x, const float* u, float* dx, const Params&) {
        for (int a = 0; a < 4; ++a) { dx[2 * a] = x[2 * a + 1]; dx[2 * a + 1] = u[a] + 0.3f * u[(a + 1) % 4]; }
    }
    __host__ __device__ static void jacobian(const float*, const float*, float* Jx, float* Ju, const Params&) {
        for (int i = 0; i < NX * NX; ++i) Jx[i] = 0.0f;
        for (int i = 0; i < NX * NU; ++i) Ju[i] = 0.0f;
        for (int a = 0; a < 4; ++a) {
            Jx[(2 * a) * NX + 2 * a + 1] = 1.0f;
            Ju[(2 * a + 1) * NU + a] = 1.0f;
            Ju[(2 * a + 1) * NU + (a + 1) % 4] = 0.3f;
        }
    }
};

// Small model (NX_BAR = 5 <= 8: thread linearization) with 2 passive "dual" inputs.
// Default traits auto-enable BLOCK_DIAGONAL_DUALS (NU_CTRL < NU, !IS_LTI).
template <bool BD>
struct SmallDual {
    static constexpr int NX = 2;
    static constexpr int NU_CTRL = 1;
    static constexpr int NU = 3;
    static constexpr bool BLOCK_DIAGONAL_DUALS = BD;
    using Params = cuda_mpc::EmptyParams;
    __host__ __device__ static void dynamics(const float* x, const float* u, float* dx, const Params&) {
        dx[0] = x[1]; dx[1] = u[0];
    }
    __host__ __device__ static void jacobian(const float*, const float*, float* Jx, float* Ju, const Params&) {
        constexpr int NU_EFF = BD ? NU_CTRL : NU;
        for (int i = 0; i < NX * NX; ++i) Jx[i] = 0.0f;
        for (int i = 0; i < NX * NU_EFF; ++i) Ju[i] = 0.0f;
        Jx[1] = 1.0f; Ju[1 * NU_EFF + 0] = 1.0f;
    }
};


// LTI model with passive dual inputs: analytic vs finite-difference Jacobian (Ju stride NU)
template <bool FD>
struct LtiDual {
    static constexpr int NX = 2, NU_CTRL = 1, NU = 3;
    static constexpr bool IS_LTI = true;
    using Params = cuda_mpc::EmptyParams;
    __host__ __device__ static void dynamics(const float* x, const float* u, float* dx, const Params&) {
        dx[0] = x[1]; dx[1] = u[0];
    }
    __host__ __device__ static void jacobian(const float* x, const float* u, float* Jx, float* Ju, const Params& p) {
        if constexpr (FD) { cuda_mpc::finite_diff_jacobian<LtiDual>(x, u, Jx, Ju, p); }
        else {
            for (int i = 0; i < NX * NX; ++i) Jx[i] = 0.0f;
            for (int i = 0; i < NX * NU; ++i) Ju[i] = 0.0f;
            Jx[1] = 1.0f; Ju[1 * NU + 0] = 1.0f;
        }
    }
};

// Affine drift (gravity): LTI host precompute vs nonlinear RK4 path
template <bool LTI>
struct Drift {
    static constexpr int NX = 2, NU = 1;
    static constexpr bool IS_LTI = LTI;
    using Params = cuda_mpc::EmptyParams;
    __host__ __device__ static void dynamics(const float* x, const float* u, float* dx, const Params&) {
        dx[0] = x[1]; dx[1] = u[0] - 9.81f;
    }
    __host__ __device__ static void jacobian(const float*, const float*, float* Jx, float* Ju, const Params&) {
        Jx[0] = 0.0f; Jx[1] = 1.0f; Jx[2] = 0.0f; Jx[3] = 0.0f; Ju[0] = 0.0f; Ju[1] = 1.0f;
    }
};

// Preconditioned model: reference set before vs after set_cost_and_bounds
struct Precond {
    static constexpr int NX = 2, NU = 1;
    static constexpr bool USE_PRECONDITIONING = true;
    using Params = cuda_mpc::EmptyParams;
    __host__ __device__ static void dynamics(const float* x, const float* u, float* dx, const Params&) {
        dx[0] = 4.0f * x[1]; dx[1] = 3.0f * u[0];
    }
    __host__ __device__ static void jacobian(const float*, const float*, float* Jx, float* Ju, const Params&) {
        Jx[0] = 0.0f; Jx[1] = 4.0f; Jx[2] = 0.0f; Jx[3] = 0.0f; Ju[0] = 0.0f; Ju[1] = 3.0f;
    }
};

template <typename M>
std::vector<float> run_small(int nx_bar, int nx, int nu, bool ref_first, float uprev0) {
    cuda_mpc::MPCSolver<M> s(30);
    cuda_mpc::SolverOptions o; o.exit_tol = o.rel_tol = 0.0f; o.sqp_iterations = 3; o.admm_iterations = 600; o.dt = 0.1f;
    std::vector<float> Q(nx_bar, 0.0f); Q[0] = 20.0f; Q[1] = 2.0f; for (int i = nx; i < nx_bar; ++i) Q[i] = 0.05f;
    std::vector<float> xmin(nx_bar, -1e7f), xmax(nx_bar, 1e7f); xmin[nx] = -30.0f; xmax[nx] = 30.0f;
    std::vector<float> ref(nx_bar, 0.0f); ref[0] = 1.0f; ref[nx] = uprev0;
    if (ref_first) s.set_constant_reference(ref);
    s.set_cost_and_bounds(Q, Q, xmin, xmax, std::vector<float>(nx, 20.0f), std::vector<float>(nu, 20.0f),
                          std::vector<float>(nu, 0.01f), 0.1f);
    s.set_options(o);
    if (!ref_first) s.set_constant_reference(ref);
    std::vector<float> x(nx, 0.0f), u;
    std::vector<float> up(nu, 0.0f); up[0] = uprev0;
    for (int k = 0; k < 3; ++k) u = s.solve(x, up);
    return u;
}

template <typename M>
std::vector<float> run(int nx_bar, int nx, int nu) {
    cuda_mpc::MPCSolver<M> s(40);
    cuda_mpc::SolverOptions o; o.exit_tol = o.rel_tol = 0.0f; o.sqp_iterations = 2; o.admm_iterations = 400; o.dt = 0.05f;
    std::vector<float> Q(nx_bar, 0.0f);
    for (int i = 0; i < nx; ++i) Q[i] = 10.0f;
    for (int i = nx; i < nx_bar; ++i) Q[i] = 0.1f;
    std::vector<float> xmin(nx_bar, -1e7f), xmax(nx_bar, 1e7f);
    for (int i = nx; i < nx_bar; ++i) { xmin[i] = -3.0f; xmax[i] = 3.0f; }
    s.set_cost_and_bounds(Q, Q, xmin, xmax, std::vector<float>(nx, 50.0f), std::vector<float>(nu, 50.0f),
                          std::vector<float>(nu, 0.01f), 0.05f);
    s.set_options(o);
    s.set_constant_reference(std::vector<float>(nx_bar, 0.0f));
    std::vector<float> x(nx, 0.0f);
    for (int i = 0; i < nx; ++i) x[i] = (i % 2 == 0) ? 0.05f + 0.02f * i : 0.0f;
    std::vector<float> u;
    for (int k = 0; k < 3; ++k) u = s.solve(x, std::vector<float>(nu, 0.0f));
    return u;
}

static float maxdiff(const std::vector<float>& a, const std::vector<float>& b) {
    float d = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) d = fmaxf(d, fabsf(a[i] - b[i]));
    return d;
}

// Custom constraint whose data is the step from the previous node: it must get wp without declaring anything
struct StepConstraint {
    using Traits = cuda_mpc::ModelTraits<SmallDual<false>>;
    using Params = cuda_mpc::EmptyParams;
    static constexpr int DATA_SIZE = 1;
    __device__ static void linearize(int, const float* w, const float* wp,
                                     const cuda_mpc::SolverVectors<Traits::NX_BAR, Traits::NU>*, const Params&, float* data) {
        data[0] = w[0] - wp[0];
    }
};

// Largest error of the steps computed by the thread and the warp constraint kernels
static float prev_node_error() {
    using Model = SmallDual<false>;
    using Traits = StepConstraint::Traits;
    constexpr int N = 4, NXB = Traits::NX_BAR;
    cuda_mpc::SolverVectors<NXB, Traits::NU>* sv;
    float *traj, *cons;
    CUDA_MPC_CHECK(cudaMallocManaged(&sv, sizeof(*sv)));
    CUDA_MPC_CHECK(cudaMallocManaged(&traj, (N + 1) * NXB * sizeof(float)));
    CUDA_MPC_CHECK(cudaMallocManaged(&cons, 2 * N * sizeof(float)));
    for (int i = 0; i < NXB; ++i) { sv->XMin[i] = -100.0f; sv->XMax[i] = 100.0f; }
    for (int i = 0; i < (N + 1) * NXB; ++i) traj[i] = 0.0f;
    for (int k = 0; k <= N; ++k) traj[k * NXB] = (float)(k * k);
    cuda_mpc::cons_data_kernel<Model, StepConstraint><<<1, 32>>>(N, traj, sv, {}, cons);
    cuda_mpc::cons_data_kernel_warp<Model, StepConstraint><<<N, 32, cuda_mpc::ConsWarpLayout<Model, StepConstraint>::BYTES>>>(
        N, traj, sv, {}, cons + N);
    CUDA_MPC_CHECK(cudaGetLastError());
    CUDA_MPC_CHECK(cudaDeviceSynchronize());
    float err = 0.0f;
    for (int k = 0; k < 2 * N; ++k) err = fmaxf(err, fabsf(cons[k] - (float)(2 * (k % N) + 1)));
    cudaFree(sv); cudaFree(traj); cudaFree(cons);
    return err;
}

int main() {
    auto ref  = run<Chain<false, false>>(12, 8, 4);
    auto big  = run<Chain<true,  false>>(12, 8, 4);
    auto lti  = run<Chain<false, true >>(12, 8, 4);
    auto ltib = run<Chain<true,  true >>(12, 8, 4);
    // BIG_LAYOUT with the shared-memory matrix cache (transposed JB must not take the row-major du path)
    auto bigc  = run<Chain<true, false, true>>(12, 8, 4);
    auto ltibc = run<Chain<true, true,  true>>(12, 8, 4);
    printf("chain ref       u = [%.5f %.5f %.5f %.5f]\n", ref[0], ref[1], ref[2], ref[3]);
    printf("chain BIG (NL)  u = [%.5f %.5f %.5f %.5f]  maxdiff=%.3e\n", big[0], big[1], big[2], big[3], maxdiff(ref, big));
    printf("chain LTI       u = [%.5f %.5f %.5f %.5f]  maxdiff=%.3e\n", lti[0], lti[1], lti[2], lti[3], maxdiff(ref, lti));
    printf("chain LTI+BIG   u = [%.5f %.5f %.5f %.5f]  maxdiff=%.3e\n", ltib[0], ltib[1], ltib[2], ltib[3], maxdiff(ref, ltib));
    printf("chain BIG+cache u = [%.5f %.5f %.5f %.5f]  maxdiff=%.3e\n", bigc[0], bigc[1], bigc[2], bigc[3], maxdiff(ref, bigc));
    printf("chain LTI+BIG+cache u = [%.5f %.5f %.5f %.5f]  maxdiff=%.3e\n", ltibc[0], ltibc[1], ltibc[2], ltibc[3], maxdiff(ref, ltibc));

    auto full = run<SmallDual<false>>(5, 2, 3);
    auto bd   = run<SmallDual<true >>(5, 2, 3);
    printf("small dual full u = [%.5f]\n", full[0]);
    printf("small dual BD   u = [%.5f]  maxdiff=%.3e\n", bd[0], maxdiff(full, bd));

    auto lan = run_small<LtiDual<false>>(5, 2, 3, false, 0.0f);
    auto lfd = run_small<LtiDual<true >>(5, 2, 3, false, 0.0f);
    printf("lti dual analytic u = %.5f | finite-diff u = %.5f  diff=%.3e\n", lan[0], lfd[0], fabsf(lan[0] - lfd[0]));
    auto dnl = run_small<Drift<false>>(3, 2, 1, false, 9.81f);
    auto dlt = run_small<Drift<true >>(3, 2, 1, false, 9.81f);
    printf("drift nonlinear u = %.5f | LTI u = %.5f  diff=%.3e\n", dnl[0], dlt[0], fabsf(dnl[0] - dlt[0]));
    auto pa = run_small<Precond>(3, 2, 1, false, 0.0f);
    auto pb = run_small<Precond>(3, 2, 1, true,  0.0f);
    printf("precond ref-after u = %.5f | ref-before u = %.5f  diff=%.3e\n", pa[0], pb[0], fabsf(pa[0] - pb[0]));

    const float prev_err = prev_node_error();
    printf("custom constraint, previous node  err=%.3e\n", prev_err);

    const bool ok = prev_err < 1e-6f && fabsf(lan[0] - lfd[0]) < 1e-2f && fabsf(dnl[0] - dlt[0]) < 1e-2f && fabsf(pa[0] - pb[0]) < 1e-5f &&
                    maxdiff(ref, big) < 1e-3f && maxdiff(ref, lti) < 1e-3f && maxdiff(ref, ltib) < 1e-3f &&
                    maxdiff(ref, bigc) < 1e-3f && maxdiff(ref, ltibc) < 1e-3f &&
                    maxdiff(full, bd) < 1e-3f && std::isfinite(bd[0]) && std::isfinite(big[0]);
    printf("%s\n", ok ? "LAYOUT_TEST PASS" : "LAYOUT_TEST FAIL");
    return ok ? 0 : 1;
}
