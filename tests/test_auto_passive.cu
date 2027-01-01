// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/Robora-Lab/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
// B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
// arXiv:2608.03051, 2026.
//
// Automatic slack / dual placement (MPCSolver with Constraint::AUX > 0) against the same problem with
// the slacks / duals written into the model by hand. Each pair must agree bit for bit, through several
// closed-loop solves, per-node bounds and per-node constraint parameters:
//   1. rocket with two AffineSecondOrderConeSet<Model, 2> cones (6 hidden slacks)
//   2. bicycle with OBCAConstraint<Model, 2, 0, 1, 2> on a model without duals (16 hidden duals, >= 0)
//   3. LTI 3-agent swarm with MultiAgentCollisionConstraint on a model without duals (9 hidden duals)
//   4. a model that carries its OBCA duals itself plus an automatic cone (mixed)

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include <cuda_mpc/cuda_mpc.cuh>

static int g_fail = 0;
#define CHECK(cond, ...) do { if (!(cond)) { std::printf("FAIL: " __VA_ARGS__); std::printf("\n"); ++g_fail; } } while (0)

// ---------------- models (K = passive inputs written by hand) ----------------
template <int K>
struct Rocket {
    static constexpr int NX = 6, NU_CTRL = 3, NU = 3 + K;
    struct Params { float g = 9.81f, cd = 0.005f; };
    __host__ __device__ static void dynamics(const float* x, const float* u, float* dx, const Params& p) {
        const float s = sqrtf(x[3] * x[3] + x[4] * x[4] + x[5] * x[5] + 1e-8f);
        dx[0] = x[3]; dx[1] = x[4]; dx[2] = x[5];
        dx[3] = u[0] - p.cd * s * x[3]; dx[4] = u[1] - p.cd * s * x[4]; dx[5] = u[2] - p.g - p.cd * s * x[5];
    }
    __host__ __device__ static void jacobian(const float* x, const float*, float* Jx, float* Ju, const Params& p) {
        for (int i = 0; i < NX * NX; ++i) Jx[i] = 0.0f;
        for (int i = 0; i < NX * NU_CTRL; ++i) Ju[i] = 0.0f;
        Jx[0 * NX + 3] = 1.0f; Jx[1 * NX + 4] = 1.0f; Jx[2 * NX + 5] = 1.0f;
        const float v[3] = {x[3], x[4], x[5]};
        const float s = sqrtf(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + 1e-8f);
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) Jx[(3 + r) * NX + (3 + c)] = -p.cd * (((r == c) ? s : 0.0f) + v[r] * v[c] / s);
            Ju[(3 + r) * NU_CTRL + r] = 1.0f;
        }
    }
};

template <int K>
struct Bicycle {
    static constexpr int NX = 4, NU_CTRL = 2, NU = 2 + K;
    struct Params { float L = 2.5f; };
    __host__ __device__ static void dynamics(const float* x, const float* u, float* dx, const Params& p) {
        dx[0] = x[3] * cosf(x[2]); dx[1] = x[3] * sinf(x[2]); dx[2] = x[3] * tanf(u[1]) / p.L; dx[3] = u[0];
    }
    __host__ __device__ static void jacobian(const float* x, const float* u, float* Jx, float* Ju, const Params& p) {
        for (int i = 0; i < NX * NX; ++i) Jx[i] = 0.0f;
        for (int i = 0; i < NX * NU_CTRL; ++i) Ju[i] = 0.0f;
        Jx[0 * NX + 2] = -x[3] * sinf(x[2]); Jx[0 * NX + 3] = cosf(x[2]);
        Jx[1 * NX + 2] =  x[3] * cosf(x[2]); Jx[1 * NX + 3] = sinf(x[2]);
        Jx[2 * NX + 3] = tanf(u[1]) / p.L;
        const float cd = cosf(u[1]);
        Ju[2 * NU_CTRL + 1] = x[3] / (p.L * cd * cd); Ju[3 * NU_CTRL + 0] = 1.0f;
    }
};

template <int N_AG, int K>
struct Swarm {
    static constexpr int NX = 4 * N_AG, NU_CTRL = 2 * N_AG, NU = 2 * N_AG + K;
    static constexpr bool IS_LTI = true;
    using Params = cuda_mpc::EmptyParams;
    __host__ __device__ static void dynamics(const float* x, const float* u, float* dx, const Params&) {
        for (int a = 0; a < N_AG; ++a) {
            dx[4 * a] = x[4 * a + 2]; dx[4 * a + 1] = x[4 * a + 3]; dx[4 * a + 2] = u[2 * a]; dx[4 * a + 3] = u[2 * a + 1];
        }
    }
    __host__ __device__ static void jacobian(const float*, const float*, float* Jx, float* Ju, const Params&) {
        for (int i = 0; i < NX * NX; ++i) Jx[i] = 0.0f;
        for (int i = 0; i < NX * NU; ++i) Ju[i] = 0.0f;
        for (int a = 0; a < N_AG; ++a) {
            Jx[(4 * a) * NX + 4 * a + 2] = 1.0f; Jx[(4 * a + 1) * NX + 4 * a + 3] = 1.0f;
            Ju[(4 * a + 2) * NU + 2 * a] = 1.0f; Ju[(4 * a + 3) * NU + 2 * a + 1] = 1.0f;
        }
    }
};

// ---------------- helpers ----------------
template <typename S>
static std::vector<float> full_traj(S& s, int width) {
    const float* p = nullptr;
    if constexpr (S::NUM_HIDDEN > 0) p = s.predicted_trajectory_full(); else p = s.predicted_trajectory();
    return std::vector<float>(p, p + (size_t)(s.horizon() + 1) * width);
}

static float max_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return 1e30f;
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) m = std::fmax(m, std::fabs(a[i] - b[i]));
    return m;
}

// Run `steps` closed-loop solves on both solvers with the same plant step; compare full trajectories
template <typename SM, typename SA, typename Step>
static float compare_loop(SM& man, SA& aut, std::vector<float> x, std::vector<float> u_man, std::vector<float> u_aut,
                          int steps, int width, Step step, bool* identical) {
    float worst = 0.0f;
    *identical = true;
    for (int k = 0; k < steps; ++k) {
        auto um = man.solve(x, u_man);
        auto ua = aut.solve(x, u_aut);
        const auto tm = full_traj(man, width), ta = full_traj(aut, width);
        if (tm != ta) *identical = false;
        worst = std::fmax(worst, max_diff(tm, ta));
        for (int i = 0; i < (int)um.size(); ++i) { u_man[i] = um[i]; u_aut[i] = ua[i]; }
        x = step(x, um);
    }
    man.reset(); aut.reset();
    return worst;
}

// ---------------- 1. rocket cones ----------------
static void test_rocket_cones() {
    using RM = Rocket<6>;
    using RA = Rocket<0>;
    using ConsM = cuda_mpc::CompositeConstraint<RM, cuda_mpc::BoxSet<RM>,
        cuda_mpc::AffineSecondOrderConeSet<RM, 9, 10, 11>, cuda_mpc::AffineSecondOrderConeSet<RM, 12, 13, 14>,
        cuda_mpc::L2BallSet<RM, 6, 7, 8>>;
    using ConsA = cuda_mpc::CompositeConstraint<RA, cuda_mpc::BoxSet<RA>,
        cuda_mpc::AffineSecondOrderConeSet<RA, 2>, cuda_mpc::AffineSecondOrderConeSet<RA, 2>,
        cuda_mpc::L2BallSet<RA, 6, 7, 8>>;
    using SA = cuda_mpc::MPCSolver<RA, ConsA>;
    static_assert(SA::NUM_HIDDEN == 6 && SA::NX_BAR == 9 && SA::FULL_NX_BAR == 15, "rocket lift sizes");
    static_assert(cuda_mpc::MPCSolver<RM, ConsM>::NUM_HIDDEN == 0, "hand-placed slacks: nothing to place");
    static_assert(std::is_same<SA::LiftedConstraint, cuda_mpc::CompositeConstraint<SA::LiftedModel,
        cuda_mpc::BoxSet<SA::LiftedModel, cuda_mpc::EmptyParams>, // the bounds stay on the host
        cuda_mpc::detail::AffineSOCImpl<SA::LiftedModel, 9, 9, 10, 11>,
        cuda_mpc::detail::AffineSOCImpl<SA::LiftedModel, 9, 12, 13, 14>,
        cuda_mpc::L2BallSet<SA::LiftedModel, 6, 7, 8>>>::value, "slack indices placed in list order");

    const int N = 40;
    cuda_mpc::MPCSolver<RM, ConsM> man(N);
    SA aut(N);
    const float tgs = std::tan(55.0f * 3.14159265f / 180.0f), ttl = std::tan(25.0f * 3.14159265f / 180.0f);
    auto fill = [&](auto& cp, float gs) {
        cp.template get<1>().set_A_row(0, {1, 0, 0}, 0.0f);
        cp.template get<1>().set_A_row(1, {0, 1, 0}, 0.0f);
        cp.template get<1>().set_c({0, 0, gs}, 0.0f);
        cp.template get<2>().set_A_row(0, {0, 0, 0, 0, 0, 0, 1, 0, 0}, 0.0f);
        cp.template get<2>().set_A_row(1, {0, 0, 0, 0, 0, 0, 0, 1, 0}, 0.0f);
        cp.template get<2>().set_c({0, 0, 0, 0, 0, 0, 0, 0, ttl}, 0.0f);
        cp.template get<3>().radius = 16.0f;
    };
    ConsM::Params pm{}; ConsA::Params pa{};
    fill(pm, tgs); fill(pa, tgs);
    cuda_mpc::SolverOptions o; o.exit_tol = o.rel_tol = 0.0f; o.sqp_iterations = 2; o.admm_iterations = 150; o.dt = 0.1f; o.exit_tol = 1e-4f; o.rel_tol = 1e-4f;
    man.set_options(o); aut.set_options(o);
    const std::vector<float> Q{10, 10, 10, 1, 1, 1, 0.2f, 0.2f, 0.2f}, QT{200, 200, 200, 50, 50, 50, 0.2f, 0.2f, 0.2f};
    const std::vector<float> lo{-200, -200, 0, -30, -30, -30, -20, -20, 3}, hi{200, 200, 200, 30, 30, 30, 20, 20, 16};
    const std::vector<float> rx{40, 40, 40, 25, 25, 25};
    man.set_cost_and_bounds(Q, QT, lo, hi, rx, std::vector<float>(9, 25.0f), {0, 0, 0}, 0.1f);
    aut.set_cost_and_bounds(Q, QT, lo, hi, rx, {25, 25, 25}, {0, 0, 0}, 0.1f);
    man.set_constraint_params(pm); aut.set_constraint_params(pa);
    man.set_constant_reference({0, 0, 0, 0, 0, 0, 0, 0, 9.81f}); aut.set_constant_reference({0, 0, 0, 0, 0, 0, 0, 0, 9.81f});
    auto step = [](std::vector<float> x, const std::vector<float>& u) {
        for (int i = 0; i < 3; ++i) x[i] += 0.1f * x[3 + i];
        x[3] += 0.1f * u[0]; x[4] += 0.1f * u[1]; x[5] += 0.1f * (u[2] - 9.81f);
        return x;
    };
    const std::vector<float> x0{35, -25, 60, -4, 3, -8};
    bool same;
    float d = compare_loop(man, aut, x0, {0, 0, 9.81f}, {0, 0, 9.81f}, 6, 15, step, &same);
    CHECK(same, "rocket cones: automatic slacks differ from hand-placed (%.3e)", d);
    aut.solve(x0, {0, 0, 9.81f});
    const auto t = full_traj(aut, 15);
    float slack_mag = 0.0f;
    for (int k = 1; k <= N; ++k) slack_mag = std::fmax(slack_mag, std::fabs(t[k * 15 + 9]));
    CHECK(slack_mag > 1e-2f, "rocket cones: slacks unused (%.3e)", slack_mag);
    const float* tu = aut.predicted_trajectory(); // model width: the slacks left out
    bool cut = true;
    for (int k = 0; k <= N; ++k) for (int i = 0; i < 9; ++i) cut &= (tu[k * 9 + i] == t[k * 15 + i]);
    CHECK(cut, "rocket cones: predicted_trajectory() is not the first NX_BAR columns of the full one");
    aut.reset();

    // per-node bounds (model width) and per-node params (tighter glideslope late in the horizon)
    std::vector<float> slo((N + 1) * 9), shi((N + 1) * 9), slo_m((N + 1) * 15, -1e7f), shi_m((N + 1) * 15, 1e7f);
    for (int k = 0; k <= N; ++k)
        for (int i = 0; i < 9; ++i) {
            slo[k * 9 + i] = slo_m[k * 15 + i] = lo[i];
            shi[k * 9 + i] = shi_m[k * 15 + i] = (i == 8 && k > N / 2) ? 13.0f : hi[i];
        }
    // hand-placed: stage-vector bounds; automatic: the per-node box parameters (model width)
    static_cast<cuda_mpc::MPCSolverCore<RM, cuda_mpc::detail::device_t<ConsM>>&>(man).set_stage_bounds(slo_m, shi_m);
    std::vector<ConsM::Params> vm(N + 1, pm); std::vector<ConsA::Params> va(N + 1, pa);
    for (int k = N / 2; k <= N; ++k) { fill(vm[k], 0.8f * tgs); fill(va[k], 0.8f * tgs); }
    for (int k = 0; k <= N; ++k)
        for (int i = 0; i < 9; ++i) { va[k].get<0>().lo[i] = slo[k * 9 + i]; va[k].get<0>().hi[i] = shi[k * 9 + i]; }
    man.set_stage_constraint_params(vm); aut.set_stage_constraint_params(va);
    d = compare_loop(man, aut, x0, {0, 0, 9.81f}, {0, 0, 9.81f}, 6, 15, step, &same);
    CHECK(same, "rocket cones, per-node bounds + params: differ (%.3e)", d);
    std::printf("[auto passive] rocket cones:   automatic == hand-placed slacks (bit-identical), 6 hidden slacks\n");
}

// ---------------- 2. OBCA duals ----------------
template <typename Cons, typename Solver>
static void setup_bicycle(Solver& s, bool manual) {
    typename Cons::Params cp{};
    const float omin[4] = {4.0f, -3.0f, 4.0f, 1.2f}, omax[4] = {6.0f, -0.6f, 6.0f, 3.0f};
    for (int i = 0; i < 4; ++i) { cp.obs_min[i] = omin[i]; cp.obs_max[i] = omax[i]; }
    cp.ego_g[0] = 1.5f; cp.ego_g[1] = 0.5f; cp.ego_g[2] = 0.5f; cp.ego_g[3] = 0.5f;
    cp.d_min = 0.2f;
    cuda_mpc::SolverOptions o; o.exit_tol = o.rel_tol = 0.0f; o.sqp_iterations = 2; o.admm_iterations = 200; o.dt = 0.1f;
    s.set_options(o);
    const int W = manual ? 22 : 6;
    std::vector<float> Q(W, 0.0f), QT(W, 0.0f), lo(W, -1e7f), hi(W, 1e7f);
    Q[0] = Q[1] = 3.0f; Q[2] = 1.0f; Q[4] = Q[5] = 0.1f;
    QT[0] = QT[1] = 50.0f; QT[2] = 10.0f; QT[3] = 1.0f;
    lo[4] = -2.0f; hi[4] = 2.0f; lo[5] = -0.6f; hi[5] = 0.6f;
    if (manual) for (int i = 6; i < 22; ++i) lo[i] = 0.0f; // what the solver adds for automatic duals
    s.set_cost_and_bounds(Q, QT, lo, hi, std::vector<float>(4, 500.0f), {500.0f, 500.0f}, {0.0f, 0.0f}, 0.1f);
    s.set_constraint_params(cp);
    s.set_constant_reference({10.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f});
}

static void test_obca() {
    using BM = Bicycle<16>;
    using BA = Bicycle<0>;
    using SA = cuda_mpc::MPCSolver<BA, cuda_mpc::OBCAConstraint<BA, 2, 0, 1, 2>>;
    static_assert(SA::NUM_HIDDEN == 16 && SA::FULL_NX_BAR == 22, "OBCA lift sizes");
    static_assert(cuda_mpc::MPCSolver<BM, cuda_mpc::OBCAConstraint<BM, 2, 0, 1, 2>>::NUM_HIDDEN == 0, "model duals: nothing to place");
    const int N = 40;
    cuda_mpc::MPCSolver<BM, cuda_mpc::OBCAConstraint<BM, 2, 0, 1, 2>> man(N);
    SA aut(N);
    setup_bicycle<cuda_mpc::OBCAConstraint<BM, 2, 0, 1, 2>>(man, true);
    setup_bicycle<cuda_mpc::OBCAConstraint<BA, 2, 0, 1, 2>>(aut, false);
    auto step = [](std::vector<float> x, const std::vector<float>& u) {
        x[0] += 0.1f * x[3] * std::cos(x[2]); x[1] += 0.1f * x[3] * std::sin(x[2]);
        x[2] += 0.1f * x[3] * std::tan(u[1]) / 2.5f; x[3] += 0.1f * u[0];
        return x;
    };
    bool same;
    const float d = compare_loop(man, aut, {0.0f, 0.2f, 0.0f, 1.0f}, {0, 0}, {0, 0}, 6, 22, step, &same);
    CHECK(same, "OBCA: automatic duals differ from hand-placed (%.3e)", d);
    aut.solve({0.0f, 0.2f, 0.0f, 1.0f}, {0, 0});
    const auto t = full_traj(aut, 22);
    float dmin = 1e9f, dmax = 0.0f;
    for (int k = 1; k <= N; ++k) for (int i = 6; i < 22; ++i) { dmin = std::fmin(dmin, t[k * 22 + i]); dmax = std::fmax(dmax, t[k * 22 + i]); }
    CHECK(dmin >= -1e-2f && dmax > 1e-3f, "OBCA: hidden duals not >= 0 (to ADMM accuracy) or unused (min %.3e, max %.3e)", dmin, dmax);
    std::printf("[auto passive] OBCA:           automatic == hand-placed duals (bit-identical), 16 hidden duals >= 0\n");
}

// ---------------- 3. swarm duals (LTI) ----------------
static void test_swarm() {
    constexpr int NA = 3, NP = 3;
    using WM = Swarm<NA, 3 * NP>;
    using WA = Swarm<NA, 0>;
    using CM = cuda_mpc::MultiAgentCollisionConstraint<WM, NA, 3>;
    using CA = cuda_mpc::MultiAgentCollisionConstraint<WA, NA, 3>;
    using SA = cuda_mpc::MPCSolver<WA, CA>;
    static_assert(SA::NUM_HIDDEN == 9, "swarm lift size");
    const int N = 30;
    cuda_mpc::MPCSolver<WM, CM> man(N);
    SA aut(N);
    cuda_mpc::SolverOptions o; o.exit_tol = o.rel_tol = 0.0f; o.sqp_iterations = 1; o.admm_iterations = 200; o.dt = 0.1f;
    o.carry_passive_inputs = true; // what the solver does for hidden LTI duals
    man.set_options(o); aut.set_options(o);
    const int WMW = 12 + 6 + 9, WAW = 18;
    std::vector<float> Q(WMW, 0.0f), lo(WMW, -1e7f), hi(WMW, 1e7f);
    for (int a = 0; a < NA; ++a) { Q[4 * a] = Q[4 * a + 1] = 2.0f; Q[4 * a + 2] = Q[4 * a + 3] = 0.5f; Q[12 + 2 * a] = Q[12 + 2 * a + 1] = 0.1f;
                                   lo[12 + 2 * a] = lo[12 + 2 * a + 1] = -3.0f; hi[12 + 2 * a] = hi[12 + 2 * a + 1] = 3.0f; }
    for (int c = 0; c < NP; ++c) { lo[18 + 3 * c + 2] = 0.0f; hi[18 + 3 * c + 2] = 1.0f; }
    const std::vector<float> rx(12, 200.0f);
    man.set_cost_and_bounds(Q, Q, lo, hi, rx, std::vector<float>(WMW - 12, 200.0f), {}, 0.1f);
    std::vector<float> Qa(Q.begin(), Q.begin() + WAW), loa(lo.begin(), lo.begin() + WAW), hia(hi.begin(), hi.begin() + WAW);
    aut.set_cost_and_bounds(Qa, Qa, loa, hia, rx, std::vector<float>(6, 200.0f), {}, 0.1f);
    CM::Params pm{}; pm.radius = 0.3f; pm.epsilon = 0.1f;
    CA::Params pa{}; pa.radius = 0.3f; pa.epsilon = 0.1f;
    man.set_constraint_params(pm); aut.set_constraint_params(pa);
    // agents swap places through the middle
    std::vector<float> ref(WAW, 0.0f);
    ref[0] = 2.0f; ref[4] = -2.0f; ref[8] = 0.0f; ref[9] = -2.0f;
    man.set_constant_reference(ref); aut.set_constant_reference(ref);
    std::vector<float> x0{-2, 0.05f, 0, 0, 2, -0.05f, 0, 0, 0, 2, 0, 0};
    auto step = [](std::vector<float> x, const std::vector<float>& u) {
        for (int a = 0; a < 3; ++a) {
            x[4 * a] += 0.1f * x[4 * a + 2] + 0.005f * u[2 * a]; x[4 * a + 1] += 0.1f * x[4 * a + 3] + 0.005f * u[2 * a + 1];
            x[4 * a + 2] += 0.1f * u[2 * a]; x[4 * a + 3] += 0.1f * u[2 * a + 1];
        }
        return x;
    };
    bool same;
    const float d = compare_loop(man, aut, x0, std::vector<float>(6, 0.0f), std::vector<float>(6, 0.0f), 6, WMW, step, &same);
    CHECK(same, "swarm: automatic duals differ from hand-placed (%.3e)", d);
    std::printf("[auto passive] swarm (LTI):    automatic == hand-placed duals (bit-identical), 9 hidden duals\n");
}

// ---------------- 4. model duals + automatic cone ----------------
static void test_mixed() {
    using BM = Bicycle<16 + 3>;   // OBCA duals and the cone slacks, all by hand
    using BD = Bicycle<16>;       // OBCA duals by hand, cone slacks automatic
    using CM = cuda_mpc::CompositeConstraint<BM, cuda_mpc::OBCAConstraint<BM, 2, 0, 1, 2, 6>, cuda_mpc::AffineSecondOrderConeSet<BM, 22, 23, 24>>;
    using CD = cuda_mpc::CompositeConstraint<BD, cuda_mpc::OBCAConstraint<BD, 2, 0, 1, 2>, cuda_mpc::AffineSecondOrderConeSet<BD, 2>>;
    using SD = cuda_mpc::MPCSolver<BD, CD>;
    static_assert(SD::NUM_HIDDEN == 3 && SD::FULL_NX_BAR == 25, "mixed lift sizes");
    const int N = 40;
    cuda_mpc::MPCSolver<BM, CM> man(N);
    SD mix(N);
    // speed cone ||(v, steer * 2)|| <= 0.5 x + 2 (a soft speed limit that grows along x)
    auto fill = [](auto& cp) {
        const float omin[4] = {4.0f, -3.0f, 4.0f, 1.2f}, omax[4] = {6.0f, -0.6f, 6.0f, 3.0f};
        auto& ob = cp.template get<0>();
        for (int i = 0; i < 4; ++i) { ob.obs_min[i] = omin[i]; ob.obs_max[i] = omax[i]; }
        ob.ego_g[0] = 1.5f; ob.ego_g[1] = 0.5f; ob.ego_g[2] = 0.5f; ob.ego_g[3] = 0.5f; ob.d_min = 0.2f;
        cp.template get<1>().set_A_row(0, {0, 0, 0, 1}, 0.0f);
        cp.template get<1>().set_A_row(1, {0, 0, 0, 0, 0, 2}, 0.0f);
        cp.template get<1>().set_c({0.5f}, 2.0f);
    };
    CM::Params pm{}; CD::Params pd{};
    fill(pm); fill(pd);
    cuda_mpc::SolverOptions o; o.exit_tol = o.rel_tol = 0.0f; o.sqp_iterations = 2; o.admm_iterations = 200; o.dt = 0.1f;
    man.set_options(o); mix.set_options(o);
    std::vector<float> Q(25, 0.0f), QT(25, 0.0f), lo(25, -1e7f), hi(25, 1e7f);
    Q[0] = Q[1] = 3.0f; Q[2] = 1.0f; Q[4] = Q[5] = 0.1f;
    QT[0] = QT[1] = 50.0f; QT[2] = 10.0f; QT[3] = 1.0f;
    lo[4] = -2.0f; hi[4] = 2.0f; lo[5] = -0.6f; hi[5] = 0.6f;
    for (int i = 6; i < 22; ++i) lo[i] = 0.0f;
    man.set_cost_and_bounds(Q, QT, lo, hi, std::vector<float>(4, 500.0f), {500.0f, 500.0f}, {0.0f, 0.0f}, 0.1f);
    mix.set_cost_and_bounds(std::vector<float>(Q.begin(), Q.begin() + 22), std::vector<float>(QT.begin(), QT.begin() + 22),
                            std::vector<float>(lo.begin(), lo.begin() + 22), std::vector<float>(hi.begin(), hi.begin() + 22),
                            std::vector<float>(4, 500.0f), {500.0f, 500.0f}, {0.0f, 0.0f}, 0.1f);
    man.set_constraint_params(pm); mix.set_constraint_params(pd);
    man.set_constant_reference({10.0f}); mix.set_constant_reference({10.0f});
    auto step = [](std::vector<float> x, const std::vector<float>& u) {
        x[0] += 0.1f * x[3] * std::cos(x[2]); x[1] += 0.1f * x[3] * std::sin(x[2]);
        x[2] += 0.1f * x[3] * std::tan(u[1]) / 2.5f; x[3] += 0.1f * u[0];
        return x;
    };
    bool same;
    const float d = compare_loop(man, mix, {0.0f, 0.2f, 0.0f, 1.0f}, {0, 0}, {0, 0}, 6, 25, step, &same);
    CHECK(same, "mixed: model duals + automatic cone differ from all by hand (%.3e)", d);
    std::printf("[auto passive] mixed:          model OBCA duals + automatic cone == all by hand (bit-identical)\n");
}

int main() {
    test_rocket_cones();
    test_obca();
    test_swarm();
    test_mixed();
    if (g_fail) { std::printf("%d CHECK(S) FAILED\n", g_fail); return 1; }
    std::printf("AUTO PASSIVE PLACEMENT TEST PASSED!\n");
    return 0;
}
