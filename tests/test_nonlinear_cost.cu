// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/Robora-Lab/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
// B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
// arXiv:2608.03051, 2026.
//
// Comprehensive unit & end-to-end GPU tests for Nonlinear Cost Functions:
//   1. Exact equivalence between NonlinearLeastSquaresCost (quadratic residual) and standard quadratic MPC,
//      under both isotropic and anisotropic scaling E != 1, analytic and FD Jacobians.
//   2. Direct first-order KKT stationarity verification (exact backward costate recursion in double precision)
//      for true nonlinear task-space FK cost (2-link planar manipulator) + ScalarNonlinearCost (both with
//      analytic Hessian and proximal reg > 0 without Hessian).
//   3. LTI model (IS_LTI = true) + nonlinear cost (exercises nonlinear_cost_lti_kernel).
//   4. CompositeCost + per-node cost mask (terminal-only) + runtime set_cost_params (zero recapture)
//      + per-node set_stage_cost_params.
//   5. Auto-lifted OBCA (LIFT = true, BLOCK_DIAGONAL_DUALS) + nonlinear cost (exercises rebind_cost).
//   6. Multi-Branch (K = 4) + bimodal nonlinear cost (verifies score_branches_kernel selects the lower true
//      nonlinear-cost branch even when quadratic cost is identical/zero).
//   7. Warp-cooperative linearization path (NX_BAR = 14 > 12) + nonlinear cost (exercises accumulate_warp).

#include <cuda_mpc/cuda_mpc.cuh>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace {

// -----------------------------------------------------------------------------
// Model 1: 2D Double Integrator (LTI: IS_LTI = true, NX=4, NU=2, NX_BAR=6)
// -----------------------------------------------------------------------------
struct PointMassLTI {
    static constexpr int NX = 4, NU_CTRL = 2, NU = 2;
    static constexpr bool IS_LTI = true;
    using Params = cuda_mpc::EmptyParams;
    __host__ __device__ static void dynamics(const float* x, const float* u, float* dx, const Params&) {
        dx[0] = x[2]; dx[1] = x[3]; dx[2] = u[0]; dx[3] = u[1];
    }
    __host__ __device__ static void jacobian(const float*, const float*, float* Jx, float* Ju, const Params&) {
        for (int i = 0; i < NX * NX; ++i) Jx[i] = 0.0f;
        for (int i = 0; i < NX * NU_CTRL; ++i) Ju[i] = 0.0f;
        Jx[0 * NX + 2] = 1.0f; Jx[1 * NX + 3] = 1.0f;
        Ju[2 * NU_CTRL + 0] = 1.0f; Ju[3 * NU_CTRL + 1] = 1.0f;
    }
};

// Same model marked nonlinear (IS_LTI = false) to exercise linearization_kernel_thread
struct PointMassNL {
    static constexpr int NX = 4, NU_CTRL = 2, NU = 2;
    static constexpr bool IS_LTI = false;
    using Params = cuda_mpc::EmptyParams;
    __host__ __device__ static void dynamics(const float* x, const float* u, float* dx, const Params&) {
        dx[0] = x[2]; dx[1] = x[3]; dx[2] = u[0]; dx[3] = u[1];
    }
    __host__ __device__ static void jacobian(const float*, const float*, float* Jx, float* Ju, const Params&) {
        for (int i = 0; i < NX * NX; ++i) Jx[i] = 0.0f;
        for (int i = 0; i < NX * NU_CTRL; ++i) Ju[i] = 0.0f;
        Jx[0 * NX + 2] = 1.0f; Jx[1 * NX + 3] = 1.0f;
        Ju[2 * NU_CTRL + 0] = 1.0f; Ju[3 * NU_CTRL + 1] = 1.0f;
    }
};

// -----------------------------------------------------------------------------
// Model 2: 2-Link Planar Arm (kinematic velocity-controlled joints, nonlinear FK cost)
// State: (q1, q2, dq1, dq2), Input: (ddq1, ddq2) with gentle damping (nonlinear dynamics too)
// -----------------------------------------------------------------------------
struct TwoLinkArm {
    static constexpr int NX = 4, NU_CTRL = 2, NU = 2;
    static constexpr bool IS_LTI = false;
    using Params = cuda_mpc::EmptyParams;
    __host__ __device__ static void dynamics(const float* x, const float* u, float* dx, const Params&) {
        dx[0] = x[2];
        dx[1] = x[3];
        dx[2] = u[0] - 0.1f * x[2] - 0.2f * sinf(x[0]);
        dx[3] = u[1] - 0.1f * x[3] - 0.1f * sinf(x[0] + x[1]);
    }
    __host__ __device__ static void jacobian(const float* x, const float*, float* Jx, float* Ju, const Params&) {
        for (int i = 0; i < NX * NX; ++i) Jx[i] = 0.0f;
        for (int i = 0; i < NX * NU_CTRL; ++i) Ju[i] = 0.0f;
        Jx[0 * NX + 2] = 1.0f;
        Jx[1 * NX + 3] = 1.0f;
        Jx[2 * NX + 0] = -0.2f * cosf(x[0]);
        Jx[2 * NX + 2] = -0.1f;
        Jx[3 * NX + 0] = -0.1f * cosf(x[0] + x[1]);
        Jx[3 * NX + 1] = -0.1f * cosf(x[0] + x[1]);
        Jx[3 * NX + 3] = -0.1f;
        Ju[2 * NU_CTRL + 0] = 1.0f;
        Ju[3 * NU_CTRL + 1] = 1.0f;
    }
};

// -----------------------------------------------------------------------------
// Model 3: 1D Double Integrator for bimodal Multi-Branch nonlinear cost test
// -----------------------------------------------------------------------------
struct Cart1D {
    static constexpr int NX = 2, NU_CTRL = 1, NU = 1;
    static constexpr bool IS_LTI = true;
    using Params = cuda_mpc::EmptyParams;
    __host__ __device__ static void dynamics(const float* x, const float* u, float* dx, const Params&) {
        dx[0] = x[1]; dx[1] = u[0];
    }
    __host__ __device__ static void jacobian(const float*, const float*, float* Jx, float* Ju, const Params&) {
        Jx[0] = 0.0f; Jx[1] = 1.0f; Jx[2] = 0.0f; Jx[3] = 0.0f;
        Ju[0] = 0.0f; Ju[1] = 1.0f;
    }
};

// -----------------------------------------------------------------------------
// Model 4: High-dim nonlinear model (NX=10, NU=4, NX_BAR=14 > 12 -> warp lin path!)
// -----------------------------------------------------------------------------
struct HighDimNL {
    static constexpr int NX = 10, NU_CTRL = 4, NU = 4;
    static constexpr bool IS_LTI = false;
    using Params = cuda_mpc::EmptyParams;
    __host__ __device__ static void dynamics(const float* x, const float* u, float* dx, const Params&) {
        for (int i = 0; i < 4; ++i) {
            dx[i]     = x[4 + i];
            dx[4 + i] = u[i] - 0.1f * x[4 + i];
        }
        dx[8] = x[9] + 0.05f * sinf(x[0]);
        dx[9] = -0.2f * x[8] - 0.1f * x[9] + 0.3f * u[0];
    }
    __host__ __device__ static void jacobian(const float* x, const float*, float* Jx, float* Ju, const Params&) {
        for (int i = 0; i < NX * NX; ++i) Jx[i] = 0.0f;
        for (int i = 0; i < NX * NU_CTRL; ++i) Ju[i] = 0.0f;
        for (int i = 0; i < 4; ++i) {
            Jx[i * NX + (4 + i)] = 1.0f;
            Jx[(4 + i) * NX + (4 + i)] = -0.1f;
            Ju[(4 + i) * NU_CTRL + i] = 1.0f;
        }
        Jx[8 * NX + 0] = 0.05f * cosf(x[0]);
        Jx[8 * NX + 9] = 1.0f;
        Jx[9 * NX + 8] = -0.2f;
        Jx[9 * NX + 9] = -0.1f;
        Ju[9 * NU_CTRL + 0] = 0.3f;
    }
};

// -----------------------------------------------------------------------------
// Model 5: Simple 2D Unicycle/Car for OBCA + Nonlinear Cost (LIFT = true)
// -----------------------------------------------------------------------------
struct Car2D {
    static constexpr int NX = 4, NU_CTRL = 2, NU = 2; // (px, py, th, v), (a, w)
    static constexpr bool IS_LTI = false;
    using Params = cuda_mpc::EmptyParams;
    __host__ __device__ static void dynamics(const float* x, const float* u, float* dx, const Params&) {
        dx[0] = x[3] * cosf(x[2]);
        dx[1] = x[3] * sinf(x[2]);
        dx[2] = u[1];
        dx[3] = u[0];
    }
    __host__ __device__ static void jacobian(const float* x, const float*, float* Jx, float* Ju, const Params&) {
        for (int i = 0; i < NX * NX; ++i) Jx[i] = 0.0f;
        for (int i = 0; i < NX * NU_CTRL; ++i) Ju[i] = 0.0f;
        Jx[0 * NX + 2] = -x[3] * sinf(x[2]);
        Jx[0 * NX + 3] =  cosf(x[2]);
        Jx[1 * NX + 2] =  x[3] * cosf(x[2]);
        Jx[1 * NX + 3] =  sinf(x[2]);
        Ju[2 * NU_CTRL + 1] = 1.0f;
        Ju[3 * NU_CTRL + 0] = 1.0f;
    }
};

// -----------------------------------------------------------------------------
// Cost Functors
// -----------------------------------------------------------------------------

// Linear residual expressing standard diagonal quadratic cost: r[i] = w[i] - ref[i]
struct QuadResFD {
    static constexpr int ROWS = 6;
    struct Params {
        float w[6]   = {2.0f, 3.0f, 0.5f, 0.7f, 0.2f, 0.3f};
        float ref[6] = {1.5f, -0.8f, 0.0f, 0.0f, 0.0f, 0.0f};
    };
    __host__ __device__ static float weight(int row, const Params& p) { return p.w[row]; }
    __host__ __device__ static void residual(const float* w, const Params& p, float* r) {
        for (int i = 0; i < 6; ++i) r[i] = w[i] - p.ref[i];
    }
};

struct QuadResAnalytic : QuadResFD {
    __host__ __device__ static void jacobian(const float*, const Params&, float* J) {
        for (int i = 0; i < 6; ++i) J[i * 6 + i] = 1.0f;
    }
};

// 2-Link End-Effector FK tracking residual: r = (l1 cos q1 + l2 cos(q1+q2) - gx, l1 sin q1 + l2 sin(q1+q2) - gy)
struct FKResidualFD {
    static constexpr int ROWS = 2;
    struct Params {
        float gx = 1.1f, gy = 0.9f, l1 = 1.0f, l2 = 0.8f, wx = 20.0f, wy = 20.0f;
    };
    __host__ __device__ static float weight(int row, const Params& p) { return row == 0 ? p.wx : p.wy; }
    __host__ __device__ static void residual(const float* w, const Params& p, float* r) {
        const float q1 = w[0], q12 = w[0] + w[1];
        r[0] = p.l1 * cosf(q1) + p.l2 * cosf(q12) - p.gx;
        r[1] = p.l1 * sinf(q1) + p.l2 * sinf(q12) - p.gy;
    }
};

struct FKResidualAnalytic : FKResidualFD {
    __host__ __device__ static void jacobian(const float* w, const Params& p, float* J) {
        const float q1 = w[0], q12 = w[0] + w[1];
        const float s1 = sinf(q1), c1 = cosf(q1), s12 = sinf(q12), c12 = cosf(q12);
        J[0 * 6 + 0] = -p.l1 * s1 - p.l2 * s12;
        J[0 * 6 + 1] = -p.l2 * s12;
        J[1 * 6 + 0] =  p.l1 * c1 + p.l2 * c12;
        J[1 * 6 + 1] =  p.l2 * c12;
    }
};

// Smooth nonlinear scalar cost: L(w) = alpha * (1 - cos(q1 + q2 - th_g))
struct OrientationScalar {
    struct Params { float alpha = 8.0f, th_g = 1.0f, reg = 4.0f; };
    __host__ __device__ static float reg(const Params& p) { return p.reg; }
    __host__ __device__ static float eval(const float* w, const Params& p) {
        return p.alpha * (1.0f - cosf(w[0] + w[1] - p.th_g));
    }
    __host__ __device__ static void gradient(const float* w, const Params& p, float* g) {
        const float s = p.alpha * sinf(w[0] + w[1] - p.th_g);
        g[0] = s;
        g[1] = s;
    }
};

// Same scalar cost with analytic Gauss-Newton/PSD-clamped Hessian
struct OrientationScalarHess : OrientationScalar {
    __host__ __device__ static void hessian(const float* w, const Params& p, float* H) {
        const float c = p.alpha * fmaxf(0.0f, cosf(w[0] + w[1] - p.th_g));
        H[0 * 6 + 0] = c; H[0 * 6 + 1] = c;
        H[1 * 6 + 0] = c; H[1 * 6 + 1] = c;
    }
};

// Bimodal double-well scalar potential for Multi-Branch test:
// Well at x = -2 has depth 4.0, well at x = +2 has depth 0.0 (global min!)
struct DoubleWellCost {
    struct Params { float reg = 10.0f; };
    __host__ __device__ static float reg(const Params& p) { return p.reg; }
    __host__ __device__ static float eval(const float* w, const Params&) {
        const float x = w[0];
        const float d = x * x - 4.0f;
        // 0.5 * (x^2 - 4)^2 - 1.5 * x + 3.5 -> min near x=+2 (~0.5) vs local min near x=-2 (~6.5)
        return 0.5f * d * d - 1.5f * x + 3.5f + 0.05f * w[2] * w[2];
    }
    __host__ __device__ static void gradient(const float* w, const Params&, float* g) {
        const float x = w[0];
        g[0] = 2.0f * x * (x * x - 4.0f) - 1.5f;
        g[2] = 0.1f * w[2];
    }
    __host__ __device__ static void hessian(const float* w, const Params&, float* H) {
        const float x = w[0];
        const float h00 = fmaxf(0.0f, 6.0f * x * x - 8.0f);
        H[0 * 3 + 0] = h00;
        H[2 * 3 + 2] = 0.1f;
    }
};

// Orbit tracking nonlinear least squares on LTI 2D point mass
struct OrbitResidual {
    static constexpr int ROWS = 2;
    struct Params { float R = 1.5f, w_rad = 30.0f, w_ang = 5.0f, target_x = 1.5f; };
    __host__ __device__ static float weight(int row, const Params& p) { return row == 0 ? p.w_rad : p.w_ang; }
    __host__ __device__ static void residual(const float* w, const Params& p, float* r) {
        const float rad = sqrtf(w[0] * w[0] + w[1] * w[1] + 1e-4f);
        r[0] = rad - p.R;
        r[1] = w[0] - p.target_x;
    }
};

// Heading + position nonlinear residual for Car2D + OBCA
struct CarPoseResidual {
    static constexpr int ROWS = 3;
    struct Params { float gx = 4.0f, gy = 0.0f, gth = 0.0f, wp = 10.0f, wth = 6.0f; };
    __host__ __device__ static float weight(int row, const Params& p) { return row < 2 ? p.wp : p.wth; }
    __host__ __device__ static void residual(const float* w, const Params& p, float* r) {
        r[0] = w[0] - p.gx;
        r[1] = w[1] - p.gy;
        r[2] = sinf(0.5f * (w[2] - p.gth));
    }
};

// Warp-path nonlinear residual on HighDimNL (NX_BAR = 14)
struct HighDimResidual {
    static constexpr int ROWS = 3;
    struct Params { float gx = 1.2f, gy = -0.7f, gz = 0.5f, weight = 15.0f; };
    __host__ __device__ static float weight(int, const Params& p) { return p.weight; }
    __host__ __device__ static void residual(const float* w, const Params& p, float* r) {
        r[0] = w[0] + 0.3f * sinf(w[1]) - p.gx;
        r[1] = w[1] + 0.2f * cosf(w[2]) - p.gy;
        r[2] = w[2] * w[2] + w[3] - p.gz;
    }
};

// Helper: RK4 step in double precision for exact KKT stationarity check of TwoLinkArm
static void rk4_arm_step_and_jac(const double x[4], const double u[2], double dt,
                                 double xn[4], double A[4][4], double B[4][2]) {
    auto f = [](const double s[4], const double c[2], double d[4]) {
        d[0] = s[2];
        d[1] = s[3];
        d[2] = c[0] - 0.1 * s[2] - 0.2 * std::sin(s[0]);
        d[3] = c[1] - 0.1 * s[3] - 0.1 * std::sin(s[0] + s[1]);
    };
    auto step = [&](const double s[4], const double c[2], double out[4]) {
        double k1[4], k2[4], k3[4], k4[4], tmp[4];
        f(s, c, k1);
        for (int i = 0; i < 4; ++i) tmp[i] = s[i] + 0.5 * dt * k1[i];
        f(tmp, c, k2);
        for (int i = 0; i < 4; ++i) tmp[i] = s[i] + 0.5 * dt * k2[i];
        f(tmp, c, k3);
        for (int i = 0; i < 4; ++i) tmp[i] = s[i] + dt * k3[i];
        f(tmp, c, k4);
        for (int i = 0; i < 4; ++i) out[i] = s[i] + (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
    };
    step(x, u, xn);
    const double eps = 1e-6;
    for (int j = 0; j < 4; ++j) {
        double xp[4], xm[4], fp[4], fm[4];
        for (int i = 0; i < 4; ++i) xp[i] = xm[i] = x[i];
        xp[j] += eps; xm[j] -= eps;
        step(xp, u, fp); step(xm, u, fm);
        for (int i = 0; i < 4; ++i) A[i][j] = (fp[i] - fm[i]) / (2.0 * eps);
    }
    for (int j = 0; j < 2; ++j) {
        double up[2] = {u[0], u[1]}, um[2] = {u[0], u[1]}, fp[4], fm[4];
        up[j] += eps; um[j] -= eps;
        step(x, up, fp); step(x, um, fm);
        for (int i = 0; i < 4; ++i) B[i][j] = (fp[i] - fm[i]) / (2.0 * eps);
    }
}

// =============================================================================
// Test 1: Exact Quadratic Equivalence (LTI + Nonlinear thread path + Anisotropic E)
// =============================================================================
template <typename Model, typename Cost>
static bool run_quad_equiv_case(const char* label, bool anisotropic) {
    constexpr int N = 25;
    constexpr int NXB = 6;
    const QuadResFD::Params cp;

    // Reference solver: pure quadratic MPC (NoNonlinearCost)
    cuda_mpc::MPCSolver<Model> s_ref(N);
    // Nonlinear-cost solver: zero quadratic cost, same quadratic objective via NonlinearLeastSquaresCost
    cuda_mpc::MPCSolver<Model, cuda_mpc::BoxConstraint<Model>, false, Cost> s_nl(N);
    s_nl.set_cost_params(cp);

    cuda_mpc::SolverOptions o; o.exit_tol = o.rel_tol = 0.0f;
    o.sqp_iterations = 4;
    o.admm_iterations = 3000;
    o.dt = 0.08f;
    o.exit_tol = 1e-6f;
    o.rel_tol = 0.0f;
    s_ref.set_options(o);
    s_nl.set_options(o);

    std::vector<float> Q_ref(cp.w, cp.w + NXB);
    std::vector<float> Q_zero(NXB, 0.0f);
    std::vector<float> xmin(NXB, -10.0f), xmax(NXB, 10.0f);
    xmin[4] = xmin[5] = -2.0f; xmax[4] = xmax[5] = 2.0f;
    std::vector<float> rx = {15.0f, 15.0f, 15.0f, 15.0f}, ru = {15.0f, 15.0f}, Wdu = {0.0f, 0.0f}, E;
    if (anisotropic) {
        rx = {12.0f, 25.0f, 8.0f, 18.0f};
        ru = {14.0f, 22.0f};
        E  = {1.4f, 0.7f, 1.1f, 1.6f, 0.8f, 1.25f};
    }

    s_ref.set_cost_and_bounds(Q_ref,  Q_ref,  xmin, xmax, rx, ru, Wdu, o.dt, {}, {}, E);
    s_nl.set_cost_and_bounds(Q_zero, Q_zero, xmin, xmax, rx, ru, Wdu, o.dt, {}, {}, E);
    s_ref.set_constant_reference(std::vector<float>(cp.ref, cp.ref + NXB));
    s_nl.set_constant_reference(std::vector<float>(NXB, 0.0f));

    const std::vector<float> x0 = {-0.5f, 0.4f, 0.2f, -0.3f}, u0 = {0.0f, 0.0f};
    s_ref.solve(x0, u0);
    s_nl.solve(x0, u0);

    const float* t_ref = s_ref.predicted_trajectory();
    const float* t_nl  = s_nl.predicted_trajectory();
    double max_diff = 0.0;
    for (int i = 0; i < (N + 1) * NXB; ++i)
        max_diff = std::max(max_diff, std::fabs((double)t_ref[i] - (double)t_nl[i]));

    const bool ok = max_diff < 5e-4;
    printf("[1. quad-equiv %-22s] max |traj_nl - traj_quad| = %.2e  %s\n",
           label, max_diff, ok ? "ok" : "FAIL");
    return ok;
}

// =============================================================================
// Test 2: Exact First-Order KKT Stationarity on True Nonlinear Cost (2-Link Arm)
// =============================================================================
template <typename Cost>
static bool run_kkt_stationarity_case(const char* label, const typename Cost::Params& cp,
                                      bool use_scalar_orient, int sqp_iters = 25) {
    constexpr int N = 25;
    constexpr int NXB = 6;
    const float dt = 0.08f;

    cuda_mpc::MPCSolver<TwoLinkArm, cuda_mpc::BoxConstraint<TwoLinkArm>, false, Cost> solver(N);
    solver.set_cost_params(cp);

    cuda_mpc::SolverOptions o; o.exit_tol = o.rel_tol = 0.0f;
    o.sqp_iterations = sqp_iters;
    o.admm_iterations = 2500;
    o.dt = dt;
    o.exit_tol = 1e-6f;
    o.rel_tol = 0.0f;
    o.rho = 15.0f;
    solver.set_options(o);

    // Small quadratic regularization on velocities and inputs (unconstrained interior optimum)
    const std::vector<float> Q = {0.0f, 0.0f, 0.5f, 0.5f, 0.4f, 0.4f};
    const std::vector<float> xmin(NXB, -100.0f), xmax(NXB, 100.0f);
    const std::vector<float> rx(4, 15.0f), ru(2, 15.0f), Wdu(2, 0.0f);
    const std::vector<float> E = {1.2f, 0.85f, 1.0f, 1.3f, 0.9f, 1.1f};
    solver.set_cost_and_bounds(Q, Q, xmin, xmax, rx, ru, Wdu, dt, {}, {}, E);
    solver.set_constant_reference(std::vector<float>(NXB, 0.0f));

    const std::vector<float> x0 = {0.1f, 0.3f, 0.0f, 0.0f}, u0 = {0.0f, 0.0f};
    solver.solve(x0, u0);
    const float* X = solver.predicted_trajectory();

    // Verify exact KKT stationarity in double precision via backward costate recursion:
    // Stage k (1..N) has state x_k = X[k*6 + 0..3] and input u_{k-1} = X[k*6 + 4..5].
    // Dynamics: x_{k+1} = f_rk4(x_k, u_k), k = 0..N-1.
    // Total objective: sum_{k=1}^N [ 0.5 * w_k^T diag(Q) w_k + L_nl(w_k) ]
    // Stationarity:
    //   lambda_N = grad_{x_N} J_N
    //   lambda_k = grad_{x_k} J_k + A_k^T lambda_{k+1}   (k = N-1..1)
    //   grad_{u_{k-1}} J_k + B_{k-1}^T lambda_k = 0      (k = 1..N)
    auto grad_stage = [&](int k, double gx[4], double gu[2]) {
        const double q1  = X[k * NXB + 0], q2 = X[k * NXB + 1];
        const double dq1 = X[k * NXB + 2], dq2 = X[k * NXB + 3];
        const double u0v = X[k * NXB + 4], u1v = X[k * NXB + 5];
        gx[0] = 0.0; gx[1] = 0.0;
        gx[2] = Q[2] * dq1; gx[3] = Q[3] * dq2;
        gu[0] = Q[4] * u0v; gu[1] = Q[5] * u1v;

        // FK nonlinear least-squares gradient
        const double l1 = 1.0, l2 = 0.8, gx_t = 1.1, gy_t = 0.9, wx = 20.0, wy = 20.0;
        const double s1 = std::sin(q1), c1 = std::cos(q1);
        const double s12 = std::sin(q1 + q2), c12 = std::cos(q1 + q2);
        const double rx_v = l1 * c1 + l2 * c12 - gx_t;
        const double ry_v = l1 * s1 + l2 * s12 - gy_t;
        gx[0] += wx * rx_v * (-l1 * s1 - l2 * s12) + wy * ry_v * (l1 * c1 + l2 * c12);
        gx[1] += wx * rx_v * (-l2 * s12)           + wy * ry_v * (l2 * c12);

        if (use_scalar_orient) {
            const double gs = 8.0 * std::sin(q1 + q2 - 1.0);
            gx[0] += gs;
            gx[1] += gs;
        }
    };

    double max_dyn_err = 0.0;
    std::vector<double> A_all(N * 16), B_all(N * 8);
    for (int k = 0; k < N; ++k) {
        double xk[4], uk[2], xn[4], A[4][4], B[4][2];
        for (int i = 0; i < 4; ++i) xk[i] = X[k * NXB + i];
        for (int i = 0; i < 2; ++i) uk[i] = X[(k + 1) * NXB + 4 + i];
        rk4_arm_step_and_jac(xk, uk, dt, xn, A, B);
        for (int i = 0; i < 4; ++i) {
            max_dyn_err = std::max(max_dyn_err, std::fabs(xn[i] - (double)X[(k + 1) * NXB + i]));
            for (int j = 0; j < 4; ++j) A_all[k * 16 + i * 4 + j] = A[i][j];
            for (int j = 0; j < 2; ++j) B_all[k * 8 + i * 2 + j] = B[i][j];
        }
    }

    double lam[4] = {0, 0, 0, 0};
    double max_kkt_u = 0.0;
    for (int k = N; k >= 1; --k) {
        double gx[4], gu[2];
        grad_stage(k, gx, gu);
        if (k == N) {
            for (int i = 0; i < 4; ++i) lam[i] = gx[i];
        } else {
            double lam_next[4] = {0, 0, 0, 0};
            for (int j = 0; j < 4; ++j) {
                double s = gx[j];
                for (int i = 0; i < 4; ++i) s += A_all[k * 16 + i * 4 + j] * lam[i];
                lam_next[j] = s;
            }
            for (int i = 0; i < 4; ++i) lam[i] = lam_next[i];
        }
        // Check dL/du_{k-1} = gu + B_{k-1}^T lam == 0
        for (int j = 0; j < 2; ++j) {
            double dLdu = gu[j];
            for (int i = 0; i < 4; ++i) dLdu += B_all[(k - 1) * 8 + i * 2 + j] * lam[i];
            max_kkt_u = std::max(max_kkt_u, std::fabs(dLdu));
        }
    }

    // End-effector distance at terminal node (also exercises Cost::eval on host)
    const double q1N = X[N * NXB + 0], q2N = X[N * NXB + 1];
    const float c_term = Cost::eval(X + N * NXB, cp);
    const double ee_err = std::hypot(1.0 * std::cos(q1N) + 0.8 * std::cos(q1N + q2N) - 1.1,
                                     1.0 * std::sin(q1N) + 0.8 * std::sin(q1N + q2N) - 0.9);
    const bool ok = std::isfinite(c_term) && (c_term >= 0.0f) && (max_dyn_err < 1e-3) && (max_kkt_u < 5e-3) && (ee_err < 0.25);
    printf("[2. KKT %-26s] dyn_err=%.2e | ||dL/du||_inf=%.2e | ee_err=%.3f  %s\n",
           label, max_dyn_err, max_kkt_u, ee_err, ok ? "ok" : "FAIL");
    return ok;
}

// =============================================================================
// Test 3: Runtime set_cost_params (zero recapture) + Per-node mask + stage params
// =============================================================================
static bool test_runtime_and_mask() {
    constexpr int N = 25;
    using FKCost = cuda_mpc::NonlinearLeastSquaresCost<TwoLinkArm, FKResidualAnalytic>;
    using OrCost = cuda_mpc::ScalarNonlinearCost<TwoLinkArm, OrientationScalarHess>;
    using Comp   = cuda_mpc::CompositeCost<TwoLinkArm, FKCost, OrCost>;

    cuda_mpc::MPCSolver<TwoLinkArm, cuda_mpc::BoxConstraint<TwoLinkArm>, false, Comp> solver(N);
    static_assert(Comp::NUM_TERMS == 2, "composite cost term count");

    typename Comp::Params cp;
    cp.template get<0>() = FKResidualAnalytic::Params{1.3f, 0.5f, 1.0f, 0.8f, 30.0f, 30.0f};
    cp.template get<1>() = OrientationScalarHess::Params{2.0f, 0.8f, 1.0f};
    solver.set_cost_params(cp);

    // Mask: FK running on all nodes 1..N, Orientation ONLY on terminal node N
    std::vector<unsigned> mask(N + 1, 1u);
    mask[N] = 3u;
    solver.set_stage_cost_mask(mask);

    cuda_mpc::SolverOptions o; o.exit_tol = o.rel_tol = 0.0f;
    o.sqp_iterations = 10; o.admm_iterations = 1000; o.dt = 0.08f; o.rho = 15.0f;
    solver.set_options(o);
    solver.set_cost({{0.0f, 0.0f, 0.3f, 0.3f}, {0.1f, 0.1f}});
    solver.set_constant_reference({0.0f, 0.0f, 0.0f, 0.0f});

    const std::vector<float> x0 = {0.2f, 0.4f, 0.0f, 0.0f}, u0 = {0.0f, 0.0f};
    solver.solve(x0, u0);
    auto ee_of = [&](const float* traj, int k) {
        const float q1 = traj[k * 6 + 0], q12 = q1 + traj[k * 6 + 1];
        return std::pair<float, float>{cosf(q1) + 0.8f * cosf(q12), sinf(q1) + 0.8f * sinf(q12)};
    };
    auto p1 = ee_of(solver.predicted_trajectory(), N);
    const double e1 = std::hypot(p1.first - 1.3f, p1.second - 0.5f);

    // Update target at runtime (zero CUDA Graph recapture!)
    cp.template get<0>().gx = 0.5f;
    cp.template get<0>().gy = 1.3f;
    solver.set_cost_params(cp);
    solver.solve(x0, u0);
    auto p2 = ee_of(solver.predicted_trajectory(), N);
    const double e2 = std::hypot(p2.first - 0.5f, p2.second - 1.3f);

    // Per-node moving target via set_stage_cost_params
    std::vector<typename Comp::Params> per_node(N + 1, cp);
    for (int k = 1; k <= N; ++k) {
        const float a = (float)k / (float)N;
        per_node[k].template get<0>().gx = (1.0f - a) * 1.2f + a * 0.4f;
        per_node[k].template get<0>().gy = (1.0f - a) * 0.4f + a * 1.2f;
    }
    solver.set_stage_cost_params(per_node);
    solver.solve(x0, u0);
    auto p3 = ee_of(solver.predicted_trajectory(), N);
    const double e3 = std::hypot(p3.first - 0.4f, p3.second - 1.2f);

    const bool ok = (e1 < 0.15) && (e2 < 0.15) && (e3 < 0.15);
    printf("[3. runtime+mask+stage          ] e1=%.3f | e2=%.3f | e3=%.3f  %s\n",
           e1, e2, e3, ok ? "ok" : "FAIL");
    return ok;
}

// =============================================================================
// Test 4: LTI Model + True Nonlinear Cost (nonlinear_cost_lti_kernel)
// =============================================================================
static bool test_lti_nonlinear_cost() {
    constexpr int N = 30;
    using OrbitCost = cuda_mpc::NonlinearLeastSquaresCost<PointMassLTI, OrbitResidual>;
    cuda_mpc::MPCSolver<PointMassLTI, cuda_mpc::BoxConstraint<PointMassLTI>, false, OrbitCost> solver(N);
    solver.set_cost_params(OrbitResidual::Params{1.5f, 30.0f, 5.0f, 1.5f});

    cuda_mpc::SolverOptions o; o.exit_tol = o.rel_tol = 0.0f;
    o.sqp_iterations = 10; o.admm_iterations = 1200; o.dt = 0.08f; o.rho = 15.0f;
    solver.set_options(o);
    solver.set_cost({{0.0f, 0.0f, 0.3f, 0.3f}, {0.1f, 0.1f}});
    solver.set_constant_reference({0.0f, 0.0f, 0.0f, 0.0f});

    solver.solve({0.2f, 0.5f, 0.0f, 0.0f}, {0.0f, 0.0f});
    const float* X = solver.predicted_trajectory();
    const float px = X[N * 6 + 0], py = X[N * 6 + 1];
    const double rad_err = std::fabs(std::hypot(px, py) - 1.5);
    const double x_err   = std::fabs(px - 1.5);
    const bool ok = (rad_err < 0.1) && (x_err < 0.15);
    printf("[4. LTI + nonlinear cost        ] px=%.3f py=%.3f | rad_err=%.3f x_err=%.3f  %s\n",
           px, py, rad_err, x_err, ok ? "ok" : "FAIL");
    return ok;
}

// =============================================================================
// Test 5: Auto-Lifted OBCA (LIFT = true) + Nonlinear Cost (rebind_cost)
// =============================================================================
static bool test_obca_lifted_nonlinear_cost() {
    constexpr int N = 35;
    using ObsCons = cuda_mpc::OBCAConstraint<Car2D, 1, 0, 1, 2>;
    using CarCost = cuda_mpc::NonlinearLeastSquaresCost<Car2D, CarPoseResidual>;
    cuda_mpc::MPCSolver<Car2D, ObsCons, false, CarCost> solver(N);
    static_assert(decltype(solver)::NUM_HIDDEN > 0, "OBCA must auto-lift hidden duals");

    ObsCons::Params op{};
    op.ego_g[0] = 0.3f; op.ego_g[1] = 0.3f; op.ego_g[2] = 0.2f; op.ego_g[3] = 0.2f;
    op.obs_min[0] = 1.6f; op.obs_min[1] = -0.35f;
    op.obs_max[0] = 2.4f; op.obs_max[1] =  0.45f;
    op.obs_theta[0] = 0.0f;
    op.d_min = 0.1f;
    solver.set_constraint_params(op);
    solver.set_cost_params(CarPoseResidual::Params{4.0f, 0.0f, 0.0f, 3.0f, 1.0f});

    cuda_mpc::SolverOptions o; o.exit_tol = o.rel_tol = 0.0f;
    o.sqp_iterations = 8; o.admm_iterations = 1500; o.dt = 0.1f; o.rho = 300.0f;
    solver.set_options(o);
    solver.set_cost({{0.0f, 0.0f, 0.0f, 0.2f}, {0.2f, 0.2f}});
    solver.set_constant_reference({0.0f, 0.0f, 0.0f, 0.0f});

    // Seed slightly off-center to break symmetry around obstacle
    std::vector<float> init((N + 1) * 6, 0.0f);
    for (int k = 0; k <= N; ++k) {
        const float a = (float)k / N;
        init[k * 6 + 0] = 4.0f * a;
        init[k * 6 + 1] = 1.2f * sinf(3.1415926f * a);
        init[k * 6 + 3] = 1.2f;
    }
    solver.set_initial_trajectory(init);
    solver.solve({0.0f, 0.0f, 0.0f, 0.5f}, {0.0f, 0.0f});
    const float* X = solver.predicted_trajectory();
    double min_clear = 1e9;
    for (int k = 1; k <= N; ++k) {
        const float px = X[k * 6 + 0], py = X[k * 6 + 1];
        const double dx = std::max(0.0, std::fabs(px - 2.0) - 0.4);
        const double dy = std::max(0.0, std::fabs(py - 0.05) - 0.4);
        min_clear = std::min(min_clear, std::hypot(dx, dy));
    }
    const double goal_err = std::hypot(X[N * 6 + 0] - 4.0, X[N * 6 + 1] - 0.0);
    const bool ok = (min_clear > 0.15) && (goal_err < 0.35);
    printf("[5. OBCA LIFT + nonlinear cost  ] min_clear=%.3f | goal_err=%.3f  %s\n",
           min_clear, goal_err, ok ? "ok" : "FAIL");
    return ok;
}

// =============================================================================
// Test 6: Multi-Branch (K = 4) + Bimodal Nonlinear Cost (score_branches_kernel)
// =============================================================================
static bool test_multi_branch_nonlinear_cost() {
    constexpr int N = 25, K = 4;
    using WellCost = cuda_mpc::ScalarNonlinearCost<Cart1D, DoubleWellCost>;
    cuda_mpc::MultiBranchMPCSolver<Cart1D, cuda_mpc::BoxConstraint<Cart1D>, WellCost> solver(N, K);
    solver.set_cost_params(DoubleWellCost::Params{8.0f});

    cuda_mpc::SolverOptions o; o.exit_tol = o.rel_tol = 0.0f;
    o.sqp_iterations = 12; o.admm_iterations = 1000; o.dt = 0.08f; o.rho = 10.0f;
    solver.set_options(o);
    // Zero quadratic cost: branch selection MUST rely on true nonlinear cost!
    solver.set_cost({{0.0f, 0.05f}, {0.0f}});
    solver.set_constant_reference({0.0f, 0.0f});

    // Seed branch 0 toward local min (-2), branch 1 toward global min (+2), others intermediate
    const float targets[K] = {-2.0f, 2.0f, -1.5f, 1.5f};
    for (int b = 0; b < K; ++b) {
        std::vector<float> seed((N + 1) * 3, 0.0f);
        for (int k = 1; k <= N; ++k) seed[k * 3 + 0] = targets[b] * ((float)k / N);
        solver.set_branch_seed_trajectory(b, seed);
    }
    solver.solve({0.0f, 0.0f}, {0.0f});
    const auto st = solver.last_stats();
    const auto ms = solver.branch_metrics();
    const float* X = solver.predicted_trajectory();
    const float xN = X[N * 3 + 0];

    // Branch 1 or 3 (positive well) must have strictly lower cost than branch 0 (negative well), and win!
    const bool ok = (xN > 1.5f) && (ms[1].cost < ms[0].cost - 50.0f) && (st.best_branch == 1 || st.best_branch == 3);
    printf("[6. Multi-Branch + NL cost      ] winner=B%d | xN=%.3f | J(B0)=%.1f J(B1)=%.1f  %s\n",
           st.best_branch, xN, ms[0].cost, ms[1].cost, ok ? "ok" : "FAIL");
    return ok;
}

// =============================================================================
// Test 7: Warp-Cooperative Linearization Path (NX_BAR = 14 > 12) + Nonlinear Cost
// =============================================================================
static bool test_warp_lin_nonlinear_cost() {
    constexpr int N = 20;
    using HDCost = cuda_mpc::NonlinearLeastSquaresCost<HighDimNL, HighDimResidual>;
    cuda_mpc::MPCSolver<HighDimNL, cuda_mpc::BoxConstraint<HighDimNL>, false, HDCost> solver(N);
    solver.set_cost_params(HighDimResidual::Params{1.2f, -0.7f, 0.5f, 15.0f});

    cuda_mpc::SolverOptions o; o.exit_tol = o.rel_tol = 0.0f;
    o.sqp_iterations = 8; o.admm_iterations = 1000; o.dt = 0.08f; o.rho = 15.0f;
    solver.set_options(o);
    std::vector<float> Qx(10, 0.2f), Ru(4, 0.1f);
    Qx[0] = Qx[1] = Qx[2] = Qx[3] = 0.0f;
    solver.set_cost({Qx, Ru});
    solver.set_constant_reference(std::vector<float>(10, 0.0f));

    solver.solve(std::vector<float>(10, 0.0f), std::vector<float>(4, 0.0f));
    const float* X = solver.predicted_trajectory();
    const float* wN = X + N * 14;
    const float r0 = wN[0] + 0.3f * sinf(wN[1]) - 1.2f;
    const float r1 = wN[1] + 0.2f * cosf(wN[2]) + 0.7f;
    const float r2 = wN[2] * wN[2] + wN[3] - 0.5f;
    const double r_norm = std::sqrt(r0 * r0 + r1 * r1 + r2 * r2);
    const bool ok = (solver.last_stats().status != cuda_mpc::SolveStatus::NonFinite) && (r_norm < 0.2);
    printf("[7. warp-lin (NX_BAR=14) NL cost] ||r(w_N)|| = %.3f  %s\n", r_norm, ok ? "ok" : "FAIL");
    return ok;
}

} // namespace

int main() {
    bool ok = true;
    using CostLTI_An = cuda_mpc::NonlinearLeastSquaresCost<PointMassLTI, QuadResAnalytic>;
    using CostLTI_FD = cuda_mpc::NonlinearLeastSquaresCost<PointMassLTI, QuadResFD>;
    using CostNL_An  = cuda_mpc::NonlinearLeastSquaresCost<PointMassNL,  QuadResAnalytic>;
    using CostNL_FD  = cuda_mpc::NonlinearLeastSquaresCost<PointMassNL,  QuadResFD>;

    ok &= run_quad_equiv_case<PointMassLTI, CostLTI_An>("LTI analytic iso",   false);
    ok &= run_quad_equiv_case<PointMassLTI, CostLTI_FD>("LTI FD aniso E",     true);
    ok &= run_quad_equiv_case<PointMassNL,  CostNL_An> ("NL analytic aniso",  true);
    ok &= run_quad_equiv_case<PointMassNL,  CostNL_FD> ("NL FD aniso",        true);

    using FK_An = cuda_mpc::NonlinearLeastSquaresCost<TwoLinkArm, FKResidualAnalytic>;
    using FK_FD = cuda_mpc::NonlinearLeastSquaresCost<TwoLinkArm, FKResidualFD>;
    using CompProx = cuda_mpc::CompositeCost<TwoLinkArm, FK_An, cuda_mpc::ScalarNonlinearCost<TwoLinkArm, OrientationScalar>>;
    using CompHess = cuda_mpc::CompositeCost<TwoLinkArm, FK_An, cuda_mpc::ScalarNonlinearCost<TwoLinkArm, OrientationScalarHess>>;

    ok &= run_kkt_stationarity_case<FK_An>("FK analytic", FKResidualAnalytic::Params{}, false);
    ok &= run_kkt_stationarity_case<FK_FD>("FK finite-diff", FKResidualFD::Params{}, false);
    {
        CompProx::Params cp;
        cp.get<0>() = FKResidualAnalytic::Params{};
        cp.get<1>() = OrientationScalar::Params{8.0f, 1.0f, 2.0f};
        ok &= run_kkt_stationarity_case<CompProx>("FK + Scalar (prox reg)", cp, true, 60);
    }
    {
        CompHess::Params cp;
        cp.get<0>() = FKResidualAnalytic::Params{};
        cp.get<1>() = OrientationScalarHess::Params{8.0f, 1.0f, 1.0f};
        ok &= run_kkt_stationarity_case<CompHess>("FK + Scalar (Hessian)", cp, true);
    }

    ok &= test_runtime_and_mask();
    ok &= test_lti_nonlinear_cost();
    ok &= test_obca_lifted_nonlinear_cost();
    ok &= test_multi_branch_nonlinear_cost();
    ok &= test_warp_lin_nonlinear_cost();

    printf("\nNONLINEAR_COST_TEST %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
