// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/Robora-Lab/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
// B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
// arXiv:2608.03051, 2026.
//
// Tests: the state/input API (set_cost, the box's bounds as its parameters, set_reference with x_ref / u_ref, the per-node
// setters with separate state and input arrays, rho and scaling in SolverOptions) gives results
// bit-identical to the stage-vector calls it packs into, for the plain solver and for one with
// automatic slacks; set_options and set_cost work in either order; wrong sizes throw.

#include <cmath>
#include <cstdio>
#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#include <cuda_mpc/cuda_mpc.cuh>

static int g_fail = 0;
#define CHECK(cond, ...) do { if (!(cond)) { std::printf("FAIL: " __VA_ARGS__); std::printf("\n"); ++g_fail; } } while (0)

struct Bicycle {
    static constexpr int NX = 4, NU = 2;
    struct Params { float L = 2.5f; };
    __host__ __device__ static void dynamics(const float* x, const float* u, float* dx, const Params& p) {
        dx[0] = x[3] * cosf(x[2]); dx[1] = x[3] * sinf(x[2]); dx[2] = x[3] * tanf(u[1]) / p.L; dx[3] = u[0];
    }
    __host__ __device__ static void jacobian(const float* x, const float* u, float* Jx, float* Ju, const Params& p) {
        cuda_mpc::finite_diff_jacobian<Bicycle>(x, u, Jx, Ju, p);
    }
};

// Preconditioned model: its scaling depends on dt, so the cost must be applied with SolverOptions::dt
struct Pendulum {
    static constexpr int NX = 2, NU = 1;
    static constexpr bool USE_PRECONDITIONING = true;
    struct Params { float g = 9.81f, l = 1.0f, b = 0.1f; };
    __host__ __device__ static void dynamics(const float* x, const float* u, float* dx, const Params& p) {
        dx[0] = x[1]; dx[1] = -p.g / p.l * sinf(x[0]) - p.b * x[1] + u[0];
    }
    __host__ __device__ static void jacobian(const float* x, const float* u, float* Jx, float* Ju, const Params& p) {
        cuda_mpc::finite_diff_jacobian<Pendulum>(x, u, Jx, Ju, p);
    }
};

struct Rocket {
    static constexpr int NX = 6, NU = 3;
    struct Params { float g = 9.81f; };
    __host__ __device__ static void dynamics(const float* x, const float* u, float* dx, const Params& p) {
        dx[0] = x[3]; dx[1] = x[4]; dx[2] = x[5]; dx[3] = u[0]; dx[4] = u[1]; dx[5] = u[2] - p.g;
    }
    __host__ __device__ static void jacobian(const float* x, const float* u, float* Jx, float* Ju, const Params& p) {
        cuda_mpc::finite_diff_jacobian<Rocket>(x, u, Jx, Ju, p);
    }
};

template <typename S>
static std::vector<float> traj(S& s) {
    const float* p = s.predicted_trajectory();
    return std::vector<float>(p, p + (size_t)(s.horizon() + 1) * S::NX_BAR);
}

// The rocket's box: altitude pz >= 0, 3 <= Tz <= 16
static void rocket_box(cuda_mpc::BoxParams<6, 3>& b) {
    b.set_x_min({-1e7f, -1e7f, 0, -1e7f, -1e7f, -1e7f}); b.set_u_min({-1e7f, -1e7f, 3}); b.set_u_max({1e7f, 1e7f, 16});
}

// Closed loop on both solvers with the same plant; true if every predicted trajectory is identical
template <typename S, typename T, typename Step>
static bool same_loop(S& a, T& b, std::vector<float> x, std::vector<float> u, int steps, Step step) {
    bool same = true;
    std::vector<float> ub = u;
    for (int k = 0; k < steps; ++k) {
        const auto ua = a.solve(x, u);
        const auto ubn = b.solve(x, ub);
        same &= (traj(a) == traj(b)) && (ua == ubn);
        u = ua; ub = ubn;
        x = step(x, ua);
    }
    a.reset(); b.reset();
    return same;
}

template <typename F>
static bool throws(F f) {
    try { f(); } catch (const std::invalid_argument&) { return true; }
    return false;
}

static void test_bicycle() {
    const int N = 30;
    using S = cuda_mpc::MPCSolver<Bicycle>;
    S old_api(N), new_api(N);
    cuda_mpc::SolverOptions o; o.exit_tol = o.rel_tol = 0.0f; o.sqp_iterations = 3; o.admm_iterations = 150; o.dt = 0.1f;

    old_api.set_options(o);
    old_api.set_cost_and_bounds({3, 3, 1, 0.1f, 0.5f, 2}, {50, 50, 10, 1, 0.5f, 2},
                                {-1e7f, -1e7f, -1e7f, -1, -2, -0.6f}, {1e7f, 1e7f, 1e7f, 5, 2, 0.6f},
                                {400, 400, 400, 200}, {300, 300}, {0.5f, 1.0f}, 0.1f);
    old_api.set_constant_reference({10, 2, 0, 1, 0, 0});

    // new API: cost before options (re-applied with the new dt / rho), separate x / u arrays
    cuda_mpc::Cost c;
    c.Q = {3, 3, 1, 0.1f}; c.R = {0.5f, 2}; c.Q_terminal = {50, 50, 10, 1}; c.Wdu = {0.5f, 1.0f};
    cuda_mpc::BoxConstraint<Bicycle>::Params b;
    b.set_x_min({-1e7f, -1e7f, -1e7f, -1}); b.set_x_max({1e7f, 1e7f, 1e7f, 5});
    b.set_u_min({-2, -0.6f}); b.set_u_max({2, 0.6f});
    new_api.set_cost(c);
    new_api.set_constraint_params(b);
    cuda_mpc::SolverOptions on = o; on.rho_x = {400, 400, 400, 200}; on.rho_u = {300, 300};
    new_api.set_options(on);
    new_api.set_reference({10, 2, 0, 1});

    auto step = [](std::vector<float> x, const std::vector<float>& u) {
        Bicycle::Params p; float dx[4]; Bicycle::dynamics(x.data(), u.data(), dx, p);
        for (int i = 0; i < 4; ++i) x[i] += 0.1f * dx[i];
        return x;
    };
    const std::vector<float> x0{0, 0, 0.2f, 1};
    CHECK(same_loop(old_api, new_api, x0, {0, 0}, 8, step), "bicycle: set_cost / box parameters differ from set_cost_and_bounds");

    // per-node forms: state/input arrays vs stage-vector rows
    std::vector<float> lo((N + 1) * 6), hi((N + 1) * 6), q((N + 1) * 6), ref((N + 1) * 6);
    std::vector<float> xlo((N + 1) * 4), xhi((N + 1) * 4), ulo((N + 1) * 2), uhi((N + 1) * 2);
    std::vector<float> qx((N + 1) * 4), qu((N + 1) * 2), rx((N + 1) * 4), ru((N + 1) * 2);
    std::vector<S::ConstraintParams> pb((size_t)N + 1);
    for (int k = 0; k <= N; ++k) {
        const float s = (k > N / 2) ? 0.5f : 1.0f;
        const float zl[6] = {-1e7f, -1e7f, -1e7f, -1, -2 * s, -0.6f}, zh[6] = {1e7f, 1e7f, 1e7f, 5, 2 * s, 0.6f};
        const float zq[6] = {3, 3 * s, 1, 0.1f, 0.5f, 2}, zr[6] = {10, 2 + 0.05f * k, 0, 1, 0, 0};
        for (int i = 0; i < 6; ++i) { lo[k * 6 + i] = zl[i]; hi[k * 6 + i] = zh[i]; q[k * 6 + i] = zq[i]; ref[k * 6 + i] = zr[i]; }
        for (int i = 0; i < 6; ++i) { pb[k].lo[i] = zl[i]; pb[k].hi[i] = zh[i]; }
        for (int i = 0; i < 4; ++i) { xlo[k * 4 + i] = zl[i]; xhi[k * 4 + i] = zh[i]; qx[k * 4 + i] = zq[i]; rx[k * 4 + i] = zr[i]; }
        for (int i = 0; i < 2; ++i) { ulo[k * 2 + i] = zl[4 + i]; uhi[k * 2 + i] = zh[4 + i]; qu[k * 2 + i] = zq[4 + i]; ru[k * 2 + i] = zr[4 + i]; }
    }
    // per-node box parameters == the stage-vector per-node bounds they are turned into
    static_cast<cuda_mpc::MPCSolverCore<Bicycle, cuda_mpc::detail::device_t<cuda_mpc::BoxConstraint<Bicycle>>>&>(old_api).set_stage_bounds(lo, hi);
    new_api.set_stage_constraint_params(pb);
    old_api.set_stage_cost(q);              new_api.set_stage_cost(qx, qu);
    old_api.set_reference_trajectory(ref);  new_api.set_reference_trajectory(rx, ru);
    CHECK(same_loop(old_api, new_api, x0, {0, 0}, 6, step), "bicycle: per-node state/input setters differ from stage-vector rows");

    // per-node cost without R uses set_cost's R; reference without u_ref uses u_ref = 0
    for (int k = 0; k <= N; ++k) { q[k * 6 + 4] = 0.5f; q[k * 6 + 5] = 2; }
    old_api.set_stage_cost(q);              new_api.set_stage_cost(qx);
    old_api.set_reference_trajectory(ref);  new_api.set_reference_trajectory(rx);
    CHECK(same_loop(old_api, new_api, x0, {0, 0}, 4, step), "bicycle: per-node cost / reference defaults differ");

    // wrong sizes throw
    CHECK(throws([&] { cuda_mpc::Cost bad; bad.Q = {1, 1, 1}; new_api.set_cost(bad); }), "Cost::Q of 3 values did not throw");
    CHECK(throws([&] { S::ConstraintParams bad; bad.set_u_min({1}); }), "BoxParams::set_u_min of 1 value did not throw");
    CHECK(throws([&] { S::ConstraintParams bad; bad.set_x_max({1, 2, 3, 4, 5}); }), "BoxParams::set_x_max of 5 values did not throw");
    CHECK(throws([&] { new_api.set_reference({1, 2, 3}); }), "x_ref of 3 values did not throw");
    CHECK(throws([&] { cuda_mpc::SolverOptions bad = o; bad.rho_u = {1, 2, 3}; new_api.set_options(bad); }),
          "SolverOptions::rho_u of 3 values did not throw");
    std::printf("[clean api] bicycle: set_cost / box parameters / x_ref + u_ref / per-node forms == stage-vector calls (bit-identical)\n");
}

static void test_pendulum_dt_order() {
    const int N = 40;
    using S = cuda_mpc::MPCSolver<Pendulum>;
    S old_api(N), new_api(N), new_late(N);
    cuda_mpc::SolverOptions o; o.exit_tol = o.rel_tol = 0.0f; o.sqp_iterations = 2; o.admm_iterations = 100; o.dt = 0.02f; o.rho = 300.0f;

    old_api.set_options(o);
    old_api.set_cost_and_bounds({10, 1, 0.1f}, {100, 10, 0.1f}, {-1e7f, -1e7f, -3}, {1e7f, 1e7f, 3},
                                {300, 300}, {300}, {0}, 0.02f);
    old_api.set_constant_reference({3.14159265f, 0});

    cuda_mpc::Cost c; c.Q = {10, 1}; c.R = {0.1f}; c.Q_terminal = {100, 10};
    S::ConstraintParams b; b.set_u_min({-3}); b.set_u_max({3});
    new_api.set_options(o);            // options first
    new_api.set_cost(c); new_api.set_constraint_params(b);
    new_api.set_reference({3.14159265f, 0});
    new_late.set_cost(c); new_late.set_constraint_params(b); // cost first: built with the default dt, re-applied below
    new_late.set_reference({3.14159265f, 0});
    new_late.set_options(o);

    auto step = [](std::vector<float> x, const std::vector<float>& u) {
        Pendulum::Params p; float dx[2]; Pendulum::dynamics(x.data(), u.data(), dx, p);
        x[0] += 0.02f * dx[0]; x[1] += 0.02f * dx[1];
        return x;
    };
    CHECK(same_loop(old_api, new_api, {0.3f, 0}, {0}, 6, step), "pendulum: set_cost differs from set_cost_and_bounds(nominal_dt = dt)");
    CHECK(same_loop(new_api, new_late, {0.3f, 0}, {0}, 6, step), "pendulum: set_cost before set_options differs from after");
    S wrong_dt(N); // control: the default dt gives a different scaling, so the re-apply above is what matters
    wrong_dt.set_options(o);
    wrong_dt.set_cost_and_bounds({10, 1, 0.1f}, {100, 10, 0.1f}, {-1e7f, -1e7f, -3}, {1e7f, 1e7f, 3}, {300, 300}, {300}, {0}, 0.05f);
    wrong_dt.set_constant_reference({3.14159265f, 0});
    CHECK(!same_loop(old_api, wrong_dt, {0.3f, 0}, {0}, 6, step), "pendulum: scaling does not depend on dt (order test is vacuous)");

    // a later set_cost_and_bounds takes over: set_options no longer re-applies set_cost
    S legacy_dt(N);
    legacy_dt.set_cost(c);
    legacy_dt.set_cost_and_bounds({10, 1, 0.1f}, {100, 10, 0.1f}, {-1e7f, -1e7f, -3}, {1e7f, 1e7f, 3}, {300, 300}, {300}, {0}, 0.02f);
    legacy_dt.set_constant_reference({3.14159265f, 0});
    legacy_dt.set_options(o);
    CHECK(same_loop(old_api, legacy_dt, {0.3f, 0}, {0}, 4, step), "pendulum: set_options re-applied a replaced set_cost");
    std::printf("[clean api] pendulum (preconditioned): cost uses SolverOptions::dt, in either call order (bit-identical)\n");
}

static void test_rocket_auto_slacks() {
    const int N = 30;
    using Cons = cuda_mpc::CompositeConstraint<Rocket, cuda_mpc::BoxSet<Rocket>,
                                               cuda_mpc::AffineSecondOrderConeSet<Rocket, 2>,
                                               cuda_mpc::L2BallSet<Rocket, 6, 7, 8>>;
    using S = cuda_mpc::MPCSolver<Rocket, Cons>;
    static_assert(S::NUM_HIDDEN == 3, "one automatic cone: 3 slacks");
    S old_api(N), new_api(N);
    Cons::Params cp{};
    cp.get<1>().set_A_row(0, {1, 0, 0}, 0.0f);
    cp.get<1>().set_A_row(1, {0, 1, 0}, 0.0f);
    cp.get<1>().set_c({0, 0, 1.4f}, 0.0f);
    cp.get<2>().radius = 16.0f;
    cuda_mpc::SolverOptions o; o.exit_tol = o.rel_tol = 0.0f; o.sqp_iterations = 2; o.admm_iterations = 150; o.dt = 0.1f; o.rho = 40.0f;

    old_api.set_options(o);
    old_api.set_cost_and_bounds({10, 10, 10, 1, 1, 1, 0.2f, 0.2f, 0.2f}, {200, 200, 200, 50, 50, 50, 0.2f, 0.2f, 0.2f},
                                {-1e7f, -1e7f, 0, -1e7f, -1e7f, -1e7f, -1e7f, -1e7f, 3}, {1e7f, 1e7f, 1e7f, 1e7f, 1e7f, 1e7f, 1e7f, 1e7f, 16},
                                std::vector<float>(6, 40.0f), std::vector<float>(3, 40.0f), {1, 1, 1}, 0.1f);
    old_api.set_constraint_params(cp);
    old_api.set_constant_reference({0, 0, 0, 0, 0, 0, 0, 0, 9.81f});

    cuda_mpc::Cost c; c.Q = {10, 10, 10, 1, 1, 1}; c.R = {0.2f, 0.2f, 0.2f}; c.Q_terminal = {200, 200, 200, 50, 50, 50}; c.Wdu = {1, 1, 1};
    Cons::Params cpb = cp; rocket_box(cpb.get<0>());
    new_api.set_cost(c);
    new_api.set_options(o);
    new_api.set_constraint_params(cpb);
    new_api.set_reference({0, 0, 0, 0, 0, 0}, {0, 0, 9.81f});

    auto step = [](std::vector<float> x, const std::vector<float>& u) {
        for (int i = 0; i < 3; ++i) x[i] += 0.1f * x[3 + i];
        x[3] += 0.1f * u[0]; x[4] += 0.1f * u[1]; x[5] += 0.1f * (u[2] - 9.81f);
        return x;
    };
    const std::vector<float> x0{30, -20, 50, -4, 3, -8};
    CHECK(same_loop(old_api, new_api, x0, {0, 0, 9.81f}, 6, step), "rocket (automatic slacks): new API differs from stage-vector calls");

    std::vector<float> hi((N + 1) * 9), uhi((N + 1) * 3), lo((N + 1) * 9), xlo((N + 1) * 6), ulo((N + 1) * 3);
    for (int k = 0; k <= N; ++k) {
        const float z_lo[9] = {-1e7f, -1e7f, 0, -1e7f, -1e7f, -1e7f, -1e7f, -1e7f, 3};
        for (int i = 0; i < 9; ++i) { lo[k * 9 + i] = z_lo[i]; hi[k * 9 + i] = (i == 8) ? (k > N / 2 ? 13.0f : 16.0f) : 1e7f; }
        for (int i = 0; i < 6; ++i) xlo[k * 6 + i] = z_lo[i];
        for (int i = 0; i < 3; ++i) { ulo[k * 3 + i] = z_lo[6 + i]; uhi[k * 3 + i] = hi[k * 9 + 6 + i]; }
    }
    // per-node box parameters (the lifted solver has no public stage-vector bounds): the same box at
    // every node runs exactly like the shared one; a lower thrust cap on the second half of the
    // horizon holds there, changes the result, and clear_stage_constraint_params returns to the shared box
    (void)lo; (void)xlo; (void)ulo; (void)uhi;
    std::vector<Cons::Params> same((size_t)N + 1, cpb), capped = same;
    for (int k = N / 2 + 1; k <= N; ++k) capped[k].get<0>().hi[8] = 13.0f;
    S ref(N); ref.set_cost(c); ref.set_options(o); ref.set_constraint_params(cpb); ref.set_reference({0, 0, 0, 0, 0, 0}, {0, 0, 9.81f});
    new_api.set_stage_constraint_params(same);
    CHECK(same_loop(ref, new_api, x0, {0, 0, 9.81f}, 6, step), "rocket (automatic slacks): the same per-node box differs from the shared one");
    new_api.set_stage_constraint_params(capped);
    {
        new_api.solve(x0, {0, 0, 9.81f});
        const auto plan = new_api.trajectory();
        float worst = 0.0f;
        for (int k = N / 2 + 1; k <= N; ++k) worst = std::max(worst, plan(k, 8) - 13.0f);
        CHECK(worst < 0.05f, "rocket (automatic slacks): per-node thrust cap 13 exceeded by %g", worst);
        ref.solve(x0, {0, 0, 9.81f});
        CHECK(traj(ref) != traj(new_api), "rocket (automatic slacks): per-node thrust cap has no effect");
        ref.reset(); new_api.reset();
    }
    new_api.clear_stage_constraint_params();
    CHECK(same_loop(ref, new_api, x0, {0, 0, 9.81f}, 6, step), "rocket (automatic slacks): clear_stage_constraint_params did not restore the shared box");
    std::printf("[clean api] rocket with automatic slacks: new API == stage-vector calls (bit-identical)\n");
}

// Constraint names: get<T>() / bit<T>() by type or by name (a struct derived from the constraint)
// pick the same entries as get<i>(), a named constraint runs exactly like the plain one (also with
// automatic slacks), and the
// trajectory view / allocation-free solve give the same values as the pointer / vector forms
struct Glide : cuda_mpc::AffineSecondOrderConeSet<Rocket, 2> {};
struct Tilt  : cuda_mpc::AffineSecondOrderConeSet<Rocket, 2> {};
static bool full_eq(const float* p, const std::vector<float>& v) { return std::equal(v.begin(), v.end(), p); }
static void test_names_and_views() {
    using Ball  = cuda_mpc::L2BallSet<Rocket, 6, 7, 8>;
    using Plain = cuda_mpc::CompositeConstraint<Rocket, cuda_mpc::BoxSet<Rocket>,
                                                cuda_mpc::AffineSecondOrderConeSet<Rocket, 2>,
                                                cuda_mpc::AffineSecondOrderConeSet<Rocket, 2>, Ball>;
    using Named  = cuda_mpc::CompositeConstraint<Rocket, cuda_mpc::BoxSet<Rocket>,
                                                 Glide, Tilt, Ball>;
    static_assert(Named::index_of<Glide>() == 1 && Named::index_of<Tilt>() == 2 && Named::index_of<Ball>() == 3,
                  "index_of by name / type");
    static_assert(Named::bit<Tilt>() == (1u << 2) && Named::bit<cuda_mpc::BoxSet<Rocket>>() == 1u, "bit by name / type");
    static_assert(cuda_mpc::MPCSolver<Rocket, Named>::NUM_HIDDEN == 6, "named constraints keep automatic slacks");

    Plain::Params pp{}; Named::Params pt{};
    auto glide = [](auto& c) { c.set_A_row(0, {1, 0, 0}, 0.0f); c.set_A_row(1, {0, 1, 0}, 0.0f); c.set_c({0, 0, 1.4f}, 0.0f); };
    auto tilt  = [](auto& c) {
        c.set_A_row(0, {0, 0, 0, 0, 0, 0, 1, 0, 0}, 0.0f); c.set_A_row(1, {0, 0, 0, 0, 0, 0, 0, 1, 0}, 0.0f);
        c.set_c({0, 0, 0, 0, 0, 0, 0, 0, 0.47f}, 0.0f);
    };
    glide(pp.get<1>()); tilt(pp.get<2>()); pp.get<3>().radius = 16.0f;
    glide(pt.get<Glide>()); tilt(pt.get<Tilt>()); pt.get<Ball>().radius = 16.0f;
    static_assert(sizeof(pp) == sizeof(pt), "same parameter layout");
    CHECK(std::memcmp(&pp, &pt, sizeof(pp)) == 0, "get<Name>() / get<Type>() filled other entries than get<i>()");
    const Named::Params& cpt = pt;
    CHECK(&cpt.get<Tilt>() == &pt.get<2>(), "const get<Name>() is not entry 2");

    const int N = 30;
    cuda_mpc::MPCSolver<Rocket, Plain> a(N);
    cuda_mpc::MPCSolver<Rocket, Named> b(N);
    cuda_mpc::SolverOptions o; o.exit_tol = o.rel_tol = 0.0f; o.sqp_iterations = 2; o.admm_iterations = 150; o.dt = 0.1f; o.rho = 40.0f;
    cuda_mpc::Cost c; c.Q = {10, 10, 10, 1, 1, 1}; c.R = {0.2f, 0.2f, 0.2f}; c.Q_terminal = {200, 200, 200, 50, 50, 50};
    rocket_box(pp.get<0>()); rocket_box(pt.get<0>());
    auto setup = [&](auto& s, const auto& p) {
        s.set_options(o); s.set_cost(c); s.set_constraint_params(p);
        s.set_reference({0, 0, 0, 0, 0, 0}, {0, 0, 9.81f});
    };
    cuda_mpc::MPCSolver<Rocket, Plain> c3(N);
    setup(a, pp); setup(b, pt); setup(c3, pp);
    std::vector<float> x{30, -20, 50, -4, 3, -8}, ua{0, 0, 9.81f}, ub = ua, uc = ua, u_out;
    bool same = true, views = true, no_alloc = true;
    const float* out_ptr = nullptr;
    for (int k = 0; k < 6; ++k) {
        ua = a.solve(x, ua);
        b.solve(x, ub, u_out);                    // allocation-free form
        if (k == 0) out_ptr = u_out.data(); else no_alloc &= (u_out.data() == out_ptr);
        ub = u_out;
        c3.solve(x, uc, uc);                      // u_out aliasing u_prev
        same &= (ua == ub) && (ua == uc);
        const cuda_mpc::TrajectoryView va = a.trajectory();
        const float* pa = va;                     // still usable as a pointer
        const std::vector<float> ta = va.to_vector();
        const auto vb = b.trajectory();
        same &= (ta == vb.to_vector());
        views &= va.rows() == N + 1 && va.cols() == 9 && pa == va.data() && full_eq(a.predicted_trajectory(), ta);
        for (int n = 0; n <= N; ++n) {
            views &= va.row(n) == pa + n * 9 && va.state(n) == pa + n * 9 && va.input(n) == pa + n * 9 + 6;
            for (int i = 0; i < 9; ++i) views &= va(n, i) == pa[n * 9 + i];
        }
        const auto full = b.trajectory_full();
        views &= full.cols() == 15 && full(3, 8) == ta[3 * 9 + 8];
        for (int i = 0; i < 3; ++i) x[i] += 0.1f * x[3 + i];
        x[3] += 0.1f * ua[0]; x[4] += 0.1f * ua[1]; x[5] += 0.1f * (ua[2] - 9.81f);
    }
    CHECK(same, "named constraints / solve(x, u, u_out) differ from plain constraints / solve(x, u)");
    CHECK(views, "TrajectoryView rows / cols / row / state / input / operator() disagree with the pointer");
    CHECK(no_alloc, "solve(x, u, u_out) reallocated u_out");
    std::printf("[clean api] constraint names (get<Name>, bit<Name>), trajectory view and solve(x, u, u_out): consistent, bit-identical\n");
}

// warm_start, initial_guess and preconditioning options
static void test_solver_options() {
    const int N = 30;
    using S = cuda_mpc::MPCSolver<Pendulum>;
    cuda_mpc::SolverOptions o; o.exit_tol = o.rel_tol = 0.0f; o.sqp_iterations = 2; o.admm_iterations = 60; o.dt = 0.02f; o.rho = 300.0f;
    cuda_mpc::Cost c; c.Q = {10, 1}; c.R = {0.1f}; c.Q_terminal = {100, 10};
    S::ConstraintParams b; b.set_u_min({-3}); b.set_u_max({3});
    auto setup = [&](S& s, const cuda_mpc::SolverOptions& opts) {
        s.set_options(opts); s.set_cost(c); s.set_constraint_params(b); s.set_reference({3.14159265f, 0});
    };
    auto step = [](std::vector<float> x, const std::vector<float>& u) {
        Pendulum::Params p; float dx[2]; Pendulum::dynamics(x.data(), u.data(), dx, p);
        x[0] += 0.02f * dx[0]; x[1] += 0.02f * dx[1];
        return x;
    };
    const std::vector<float> x0 = {0.3f, 0};

    // Preconditioning: Auto is the model's Dynamics preconditioner; Off is a scaling of ones
    {
        auto od = o; od.preconditioning = cuda_mpc::Preconditioning::Dynamics;
        auto off = o; off.preconditioning = cuda_mpc::Preconditioning::Off;
        auto ones = o; ones.scaling = {1, 1, 1};
        S a(N), d(N), f(N), e(N);
        setup(a, o); setup(d, od); setup(f, off); setup(e, ones);
        CHECK(same_loop(a, d, x0, {0}, 5, step), "preconditioning Auto differs from Dynamics on a USE_PRECONDITIONING model");
        CHECK(same_loop(f, e, x0, {0}, 5, step), "preconditioning Off differs from a scaling of ones");
        CHECK(!same_loop(a, f, x0, {0}, 5, step), "preconditioning Off is the same as Dynamics (test is vacuous)");
        // the preconditioning point equals the legacy x_nom / u_nom
        auto at = od; at.precond_x = {0.5f, 0.1f}; at.precond_u = {0.2f};
        S p(N), legacy(N);
        setup(p, at);
        legacy.set_options(o);
        legacy.set_cost_and_bounds({10, 1, 0.1f}, {100, 10, 0.1f}, {-1e7f, -1e7f, -3}, {1e7f, 1e7f, 3},
                                   {300, 300}, {300}, {0}, 0.02f, {0.5f, 0.1f}, {0.2f});
        legacy.set_reference({3.14159265f, 0});
        CHECK(same_loop(p, legacy, x0, {0}, 5, step), "precond_x / precond_u differ from set_cost_and_bounds' x_nom / u_nom");
        // changing it at runtime, after solves, matches a solver set up that way and reset
        S run(N); setup(run, o);
        run.solve(x0, {0}); run.solve(x0, {0});
        run.set_options(off); run.reset();
        CHECK(same_loop(run, f, x0, {0}, 5, step), "preconditioning switched at runtime differs from a fresh solver");
        CHECK(throws([&] { auto bad = o; bad.precond_u = {1, 2}; S s(N); s.set_options(bad); }), "precond_u of 2 values did not throw");
        CHECK(throws([&] { auto bad = o; bad.scaling = {1, 0, 1}; S s(N); s.set_options(bad); }), "a zero scaling did not throw");
    }

    // WarmStart::Off: every solve is a solve after reset()
    {
        auto cold = o; cold.warm_start = cuda_mpc::WarmStart::Off;
        S a(N), r(N); setup(a, cold); setup(r, o);
        bool same = true; std::vector<float> x = x0, u = {0};
        for (int k = 0; k < 5; ++k) {
            r.reset();
            const auto ua = a.solve(x, u), ur = r.solve(x, u);
            same &= (ua == ur) && (traj(a) == traj(r));
            x = step(x, ua); u = ua;
        }
        CHECK(same, "warm_start Off differs from reset() before every solve");
        // a given plan is still used
        std::vector<float> plan((size_t)(N + 1) * 3, 0.0f);
        for (int k = 0; k <= N; ++k) { plan[k * 3] = 0.3f + 0.05f * k; plan[k * 3 + 2] = 0.5f; }
        S g(N), w(N); setup(g, cold); setup(w, o);
        g.set_initial_trajectory(plan); w.set_initial_trajectory(plan);
        const auto ug = g.solve(x0, {0}), uw = w.solve(x0, {0});
        CHECK(ug == uw && traj(g) == traj(w), "warm_start Off ignored set_initial_trajectory");
    }

    // WarmStart::Plan: the shifted plan with a zero ADMM state
    {
        auto plan = o; plan.warm_start = cuda_mpc::WarmStart::Plan;
        S a(N), f(N), off(N);
        auto cold = o; cold.warm_start = cuda_mpc::WarmStart::Off;
        setup(a, plan); setup(f, o); setup(off, cold);
        CHECK(!same_loop(a, f, x0, {0}, 5, step), "warm_start Plan is the same as Full (test is vacuous)");
        CHECK(!same_loop(a, off, x0, {0}, 5, step), "warm_start Plan is the same as Off (test is vacuous)");
        // first solve: nothing to carry over yet, all three agree
        const auto ua = a.solve(x0, {0}), uf = f.solve(x0, {0}), uo = off.solve(x0, {0});
        CHECK(ua == uf && uf == uo, "warm_start modes differ on the first solve");
    }

    // InitialGuess::HoldState: x and u_prev at every node, as an explicit plan of them
    {
        auto hold = o; hold.initial_guess = cuda_mpc::InitialGuess::HoldState;
        S h(N), e(N); setup(h, hold); setup(e, o);
        std::vector<float> plan((size_t)(N + 1) * 3);
        for (int k = 0; k <= N; ++k) { plan[k * 3] = x0[0]; plan[k * 3 + 1] = x0[1]; plan[k * 3 + 2] = 0.4f; }
        e.set_initial_trajectory(plan);
        const auto uh = h.solve(x0, {0.4f}), ue = e.solve(x0, {0.4f});
        CHECK(uh == ue && traj(h) == traj(e), "initial_guess HoldState differs from a plan holding x and u_prev");
    }
    std::printf("[clean api] options: warm_start Full/Plan/Off, initial_guess, preconditioning Auto/Dynamics/Off, precond point\n");
}

// Model / constraint parameters changed between solves update the captured graph in place; the
// results must be bit-identical to re-capturing the graph (the previous behavior)
struct RocketG {
    static constexpr int NX = 6, NU = 3;
    struct Params { float g = 9.81f, drag = 0.0f; };
    __host__ __device__ static void dynamics(const float* x, const float* u, float* dx, const Params& p) {
        dx[0] = x[3]; dx[1] = x[4]; dx[2] = x[5];
        dx[3] = u[0] - p.drag * x[3]; dx[4] = u[1] - p.drag * x[4]; dx[5] = u[2] - p.g - p.drag * x[5];
    }
    __host__ __device__ static void jacobian(const float* x, const float* u, float* Jx, float* Ju, const Params& p) {
        cuda_mpc::finite_diff_jacobian<RocketG>(x, u, Jx, Ju, p);
    }
};
struct DoubleIntegrator {
    static constexpr int NX = 2, NU = 1;
    static constexpr bool IS_LTI = true;
    struct Params { float damping = 0.0f; };
    __host__ __device__ static void dynamics(const float* x, const float* u, float* dx, const Params& p) {
        dx[0] = x[1]; dx[1] = u[0] - p.damping * x[1];
    }
    __host__ __device__ static void jacobian(const float* x, const float* u, float* Jx, float* Ju, const Params& p) {
        cuda_mpc::finite_diff_jacobian<DoubleIntegrator>(x, u, Jx, Ju, p);
    }
};
struct LiveZone : cuda_mpc::L2BallSet<RocketG, 0, 1, 2> {};
struct LiveTilt : cuda_mpc::AffineSecondOrderConeSet<RocketG, 2> {};

// Same closed loop on a and b; before every solve update(k, solver) changes parameters, and b also
// drops its graph so it is captured again with them
template <typename S, typename Update>
static bool live_matches_recapture(S& a, S& b, cuda_mpc::SolverOptions o, std::vector<float> x, std::vector<float> u,
                                   int steps, Update update) {
    bool same = true;
    std::vector<float> ua, ub;
    auto recapture = [&](S& s) { auto o2 = o; o2.admm_iterations += 1; s.set_options(o2); s.set_options(o); };
    for (int k = 0; k < steps; ++k) {
        update(k, a); update(k, b); recapture(b);
        a.solve(x, u, ua); b.solve(x, u, ub);
        same &= (ua == ub) && (traj(a) == traj(b));
        for (int i = 0; i < (int)x.size() && i < (int)ua.size(); ++i) x[i] += 0.01f * ua[i];
        u = ua;
    }
    return same;
}

// A solver captured with old parameters, updated and reset, solves like a new solver set up with the
// new parameters (setup(s) configures, set_new(s) applies the new parameters)
template <typename S, typename Setup, typename SetNew>
static bool update_applies(int N, std::vector<float> x, std::vector<float> u, Setup setup, SetNew set_new) {
    S a(N), b(N);
    setup(a); setup(b);
    std::vector<float> ua, ub;
    a.solve(x, u, ua); // captured with the old parameters
    set_new(a); a.reset();
    set_new(b);
    a.solve(x, u, ua); b.solve(x, u, ub);
    return ua == ub && traj(a) == traj(b);
}

static void test_live_params() {
    const int N = 30;
    {   // nonlinear, thread linearization: model parameters
        using S = cuda_mpc::MPCSolver<Pendulum>;
        cuda_mpc::SolverOptions o; o.exit_tol = o.rel_tol = 0.0f; o.dt = 0.02f; o.rho = 300.0f; o.admm_iterations = 60;
        cuda_mpc::Cost c; c.Q = {10, 1}; c.R = {0.1f};
        S a(N), b(N);
        for (S* s : {&a, &b}) { s->set_options(o); s->set_cost(c); s->set_reference({3.14159265f, 0}); }
        CHECK(live_matches_recapture(a, b, o, {0.3f, 0}, {0}, 8, [](int k, S& s) {
                  Pendulum::Params p; p.l = 1.0f + 0.1f * k; p.b = 0.05f * k; s.set_model_params(p); }),
              "pendulum: live set_model_params differs from re-capturing the graph");
        CHECK((update_applies<S>(N, {0.3f, 0}, {0}, [&](S& s) { s.set_options(o); s.set_cost(c); s.set_reference({3.14159265f, 0}); },
                                 [](S& s) { Pendulum::Params p; p.l = 1.7f; p.b = 0.4f; s.set_model_params(p); })),
              "pendulum: set_model_params after capture is not applied");
    }
    {   // nonlinear, warp linearization, automatic slacks (lifting data kernel): both kinds, and masked
        using Cons = cuda_mpc::CompositeConstraint<RocketG, cuda_mpc::BoxSet<RocketG>, LiveZone, LiveTilt>;
        using S = cuda_mpc::MPCSolver<RocketG, Cons>;
        cuda_mpc::SolverOptions o; o.exit_tol = o.rel_tol = 0.0f; o.dt = 0.1f; o.rho = 150.0f; o.admm_iterations = 80;
        cuda_mpc::Cost c; c.Q = {2, 2, 4, 4, 4, 6}; c.R = {0.5f, 0.5f, 0.5f};
        auto thrust_box = [](Cons::Params& cp) { cp.get<0>().set_u_min({-1e4f, -1e4f, 3}); cp.get<0>().set_u_max({1e4f, 1e4f, 16}); };
        Cons::Params cp0{}; thrust_box(cp0);
        for (int masked = 0; masked < 2; ++masked) {
            S a(N), b(N);
            for (S* s : {&a, &b}) {
                s->set_options(o); s->set_cost(c); s->set_constraint_params(cp0); s->set_reference({0, 0, 0, 0, 0, 0}, {0, 0, 9.81f});
                if (masked) {
                    std::vector<unsigned> m((size_t)N + 1, ~0u);
                    for (int k = 0; k < 5; ++k) m[k] &= ~Cons::bit<LiveZone>();
                    s->set_stage_constraint_mask(m);
                }
            }
            auto update = [&thrust_box](int k, S& s) {
                Cons::Params cp{}; thrust_box(cp);
                cp.get<LiveZone>().radius = 100.0f - 2.0f * k; cp.get<LiveZone>().center[0] = -1.0f * k;
                cp.get<LiveTilt>().set_A_row(0, {0, 0, 0, 0, 0, 0, 1, 0, 0}, 0.0f);
                cp.get<LiveTilt>().set_A_row(1, {0, 0, 0, 0, 0, 0, 0, 1, 0}, 0.0f);
                cp.get<LiveTilt>().set_c({0, 0, 0, 0, 0, 0, 0, 0, 0.4f + 0.02f * k}, 0.0f);
                s.set_constraint_params(cp);
                RocketG::Params p; p.g = 9.81f + 0.05f * k; p.drag = 0.01f * k; s.set_model_params(p);
            };
            CHECK(live_matches_recapture(a, b, o, {-35, 25, 60, 8, -5, -10}, {0, 0, 9.81f}, 8, update),
                  "rocket%s: live set_constraint_params / set_model_params differ from re-capturing the graph",
                  masked ? " (masked)" : "");
        }
        auto setup = [&](S& s) { s.set_options(o); s.set_cost(c); s.set_constraint_params(cp0); s.set_reference({0, 0, 0, 0, 0, 0}, {0, 0, 9.81f}); };
        CHECK((update_applies<S>(N, {-35, 25, 60, 8, -5, -10}, {0, 0, 9.81f}, setup, [](S& s) {
                  Cons::Params cp{}; cp.get<LiveZone>().radius = 30.0f;
                  cp.get<LiveTilt>().set_A_row(0, {0, 0, 0, 0, 0, 0, 1, 0, 0}, 0.0f);
                  cp.get<LiveTilt>().set_A_row(1, {0, 0, 0, 0, 0, 0, 0, 1, 0}, 0.0f);
                  cp.get<LiveTilt>().set_c({0, 0, 0, 0, 0, 0, 0, 0, 0.3f}, 0.0f);
                  s.set_constraint_params(cp);
                  RocketG::Params p; p.g = 11.0f; p.drag = 0.2f; s.set_model_params(p); })),
              "rocket: set_constraint_params / set_model_params after capture are not applied");
    }
    {   // LTI: model parameters go through the host precompute
        using S = cuda_mpc::MPCSolver<DoubleIntegrator>;
        cuda_mpc::SolverOptions o; o.exit_tol = o.rel_tol = 0.0f; o.dt = 0.05f; o.rho = 50.0f; o.admm_iterations = 60;
        cuda_mpc::Cost c; c.Q = {10, 1}; c.R = {0.1f};
        S a(N), b(N);
        for (S* s : {&a, &b}) { s->set_options(o); s->set_cost(c); s->set_reference({1, 0}); }
        CHECK(live_matches_recapture(a, b, o, {0, 0}, {0}, 8, [](int k, S& s) {
                  DoubleIntegrator::Params p; p.damping = 0.1f * k; s.set_model_params(p); }),
              "LTI: live set_model_params differs from re-capturing the graph");
        CHECK((update_applies<S>(N, {0, 0}, {0}, [&](S& s) { s.set_options(o); s.set_cost(c); s.set_reference({1, 0}); },
                                 [](S& s) { DoubleIntegrator::Params p; p.damping = 2.0f; s.set_model_params(p); })),
              "LTI: set_model_params after capture is not applied");
    }
    std::printf("[clean api] live model / constraint parameters (thread, warp, masked, lifted, LTI) == re-capture (bit-identical)\n");
}

// Solve status: Converged when the ADMM tolerance is met, IterationLimit otherwise (and always
// without a tolerance); NaN / Inf gives NonFinite, returns u_prev and resets, so the next solve
// equals a fresh solver's first solve.
template <typename S, typename Setup>
static bool recovers(int N, std::vector<float> x_bad, std::vector<float> x, std::vector<float> u, Setup setup) {
    S s(N), fresh(N);
    setup(s); setup(fresh);
    bool ok = true;
    for (int k = 0; k < 3; ++k) { auto un = s.solve(x, u); ok &= s.last_stats().status != cuda_mpc::SolveStatus::NonFinite; u = un; }
    std::vector<float> u_out = u;
    s.solve(x_bad, u_out, u_out); // in place: u_out must stay u_prev
    ok &= s.last_stats().status == cuda_mpc::SolveStatus::NonFinite && u_out == u;
    const auto ua = s.solve(x, u);
    const auto ub = fresh.solve(x, u);
    ok &= ua == ub && traj(s) == traj(fresh) && s.last_stats().status != cuda_mpc::SolveStatus::NonFinite;
    return ok;
}

static void test_solve_status() {
    const int N = 30;
    using S = cuda_mpc::MPCSolver<Pendulum>;
    cuda_mpc::Cost c; c.Q = {10, 1}; c.R = {0.1f}; c.Q_terminal = {100, 10};
    S::ConstraintParams b; b.set_u_min({-3}); b.set_u_max({3});
    cuda_mpc::SolverOptions o; o.exit_tol = o.rel_tol = 0.0f; o.sqp_iterations = 2; o.admm_iterations = 400; o.dt = 0.02f; o.rho = 300.0f;
    auto setup_with = [&](const cuda_mpc::SolverOptions& opts) {
        return [&c, &b, opts](S& s) { s.set_options(opts); s.set_cost(c); s.set_constraint_params(b); s.set_reference({3.14159265f, 0}); };
    };
    const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();

    auto tol = o; tol.exit_tol = 0.1f; tol.rel_tol = 0.1f;
    {
        S s(N); setup_with(tol)(s);
        s.solve({0.3f, 0}, {0});
        const auto& st = s.last_stats();
        CHECK(st.status == cuda_mpc::SolveStatus::Converged && st.iters_sqp1 < o.admm_iterations,
              "pendulum with a tolerance did not report Converged (iters %d)", st.iters_sqp1);
        CHECK(st.primal_residual == st.prim_sqp1 && st.dual_residual == st.dual_sqp1, "primal / dual residual are not the last SQP iteration's");
    }
    {
        S s(N); setup_with(o)(s);
        s.solve({0.3f, 0}, {0});
        CHECK(s.last_stats().status == cuda_mpc::SolveStatus::IterationLimit, "no tolerance did not report IterationLimit");
        auto few = tol; few.admm_iterations = 3; s.set_options(few);
        s.solve({0.3f, 0}, {0});
        CHECK(s.last_stats().status == cuda_mpc::SolveStatus::IterationLimit, "3 ADMM iterations reported Converged");
    }
    CHECK(recovers<S>(N, {nan, 0}, {0.3f, 0}, {0}, setup_with(tol)), "pendulum: NaN state not recovered (tolerance)");
    CHECK(recovers<S>(N, {0.3f, inf}, {0.3f, 0}, {0}, setup_with(o)), "pendulum: Inf state not recovered");
    auto hold = tol; hold.initial_guess = cuda_mpc::InitialGuess::HoldState;
    CHECK(recovers<S>(N, {nan, 0}, {0.3f, 0}, {0}, setup_with(hold)), "pendulum: NaN state not recovered (HoldState)");

    // Lifted solver with an automatic-slack cone and a ball (constraint copies and pairs are reset too)
    using Cons = cuda_mpc::CompositeConstraint<Rocket, cuda_mpc::BoxSet<Rocket>,
                                               cuda_mpc::AffineSecondOrderConeSet<Rocket, 2>,
                                               cuda_mpc::L2BallSet<Rocket, 6, 7, 8>>;
    using R = cuda_mpc::MPCSolver<Rocket, Cons>;
    auto rsetup = [](R& s) {
        Cons::Params cp{};
        cp.get<1>().set_A_row(0, {1, 0, 0}, 0.0f);
        cp.get<1>().set_A_row(1, {0, 1, 0}, 0.0f);
        cp.get<1>().set_c({0, 0, 1.4f}, 0.0f);
        cp.get<2>().radius = 16.0f;
        rocket_box(cp.get<0>());
        cuda_mpc::SolverOptions ro; ro.exit_tol = ro.rel_tol = 0.0f; ro.sqp_iterations = 2; ro.admm_iterations = 150; ro.dt = 0.1f; ro.rho = 40.0f;
        cuda_mpc::Cost rc; rc.Q = {10, 10, 10, 1, 1, 1}; rc.R = {0.2f, 0.2f, 0.2f}; rc.Q_terminal = {200, 200, 200, 50, 50, 50};
        s.set_options(ro); s.set_cost(rc); s.set_constraint_params(cp);
        s.set_reference({0, 0, 0, 0, 0, 0}, {0, 0, 9.81f});
    };
    CHECK(recovers<R>(N, {30, -20, nan, -4, 3, -8}, {30, -20, 50, -4, 3, -8}, {0, 0, 9.81f}, rsetup),
          "rocket (lifted, cone + ball): NaN state not recovered");
    std::printf("[clean api] solve status: Converged / IterationLimit; NaN or Inf -> NonFinite, u_prev held, next solve == fresh solver\n");
}

// A box listed with OBCA (which enforces the box itself) is merged into OBCA's box: no copy of its
// own, the same run as OBCA alone with those bounds, not switchable off per node; per-node box values work
static void test_merged_box() {
    using Obs = cuda_mpc::OBCAConstraint<Bicycle, 1, 0, 1, 2>;
    using Lim = cuda_mpc::BoxSet<Bicycle>;
    using Cons = cuda_mpc::CompositeConstraint<Bicycle, Lim, Obs>;
    // the kernels run OBCA alone; a box elsewhere runs as the parameter-free box (its bounds are host-only)
    static_assert(std::is_same<cuda_mpc::detail::device_t<Cons>, Obs>::value, "a box next to OBCA is merged into it");
    static_assert(Cons::MERGED_BOX_BITS == 1u, "the box (entry 0) is the merged one");
    using Ball  = cuda_mpc::L2BallSet<Bicycle, 0, 1>;
    using Plain = cuda_mpc::CompositeConstraint<Bicycle, Lim, Ball>;
    static_assert(std::is_same<cuda_mpc::detail::device_t<Plain>,
                               cuda_mpc::CompositeConstraint<Bicycle, cuda_mpc::BoxSet<Bicycle, cuda_mpc::EmptyParams>, Ball>>::value &&
                  Plain::MERGED_BOX_BITS == 0u, "without OBCA the box keeps its copy");
    static_assert(std::is_same<cuda_mpc::detail::device_t<cuda_mpc::BoxConstraint<Bicycle>>,
                               cuda_mpc::BoxConstraint<Bicycle, cuda_mpc::EmptyParams>>::value, "the default box runs with no parameters");

    const int N = 30;
    cuda_mpc::SolverOptions o; o.exit_tol = o.rel_tol = 0.0f; o.sqp_iterations = 3; o.admm_iterations = 150; o.dt = 0.1f;
    Obs::Params obs;
    obs.obs_min[0] = 4.0f; obs.obs_min[1] = -3.0f; obs.obs_max[0] = 6.0f; obs.obs_max[1] = 0.8f;
    obs.ego_g[0] = 1.0f; obs.ego_g[1] = 1.0f; obs.ego_g[2] = 0.5f; obs.ego_g[3] = 0.5f; obs.d_min = 0.2f;

    cuda_mpc::MPCSolver<Bicycle, Obs> alone(N);  // OBCA alone, bounds by the stage-vector call
    alone.set_options(o);
    alone.set_cost_and_bounds({3, 3, 1, 0.1f, 0.5f, 2}, {50, 50, 10, 1, 0.5f, 2},
                              {-1e7f, -1e7f, -1e7f, -1, -2, -0.6f}, {1e7f, 1e7f, 1e7f, 5, 2, 0.6f},
                              {400, 400, 400, 200}, {300, 300}, {0.5f, 1.0f}, 0.1f);
    alone.set_constraint_params(obs);
    alone.set_constant_reference({10, 2, 0, 1, 0, 0});

    using S = cuda_mpc::MPCSolver<Bicycle, Cons>;
    S merged(N);
    Cons::Params cp;
    cp.get<Obs>() = obs;
    cp.get<Lim>().set_x_min({-1e7f, -1e7f, -1e7f, -1}); cp.get<Lim>().set_x_max({1e7f, 1e7f, 1e7f, 5});
    cp.get<Lim>().set_u_min({-2, -0.6f}); cp.get<Lim>().set_u_max({2, 0.6f});
    cuda_mpc::Cost c; c.Q = {3, 3, 1, 0.1f}; c.R = {0.5f, 2}; c.Q_terminal = {50, 50, 10, 1}; c.Wdu = {0.5f, 1.0f};
    cuda_mpc::SolverOptions on = o; on.rho_x = {400, 400, 400, 200}; on.rho_u = {300, 300};
    merged.set_options(on); merged.set_cost(c); merged.set_constraint_params(cp); merged.set_reference({10, 2, 0, 1});

    auto step = [](std::vector<float> x, const std::vector<float>& u) {
        Bicycle::Params p; float dx[4]; Bicycle::dynamics(x.data(), u.data(), dx, p);
        for (int i = 0; i < 4; ++i) x[i] += 0.1f * dx[i];
        return x;
    };
    const std::vector<float> x0{0, 0, 0.2f, 1};
    CHECK(same_loop(alone, merged, x0, {0, 0}, 6, step), "Box + OBCA differs from OBCA alone with the same bounds");

    std::vector<unsigned> m((size_t)N + 1, ~0u);
    m[3] &= ~Cons::bit<Lim>();
    CHECK(throws([&] { merged.set_stage_constraint_mask(m); }), "switching the merged box off per node did not throw");
    static_assert(cuda_mpc::detail::device_form<Cons>::mask(0x2u) == 0x1u && cuda_mpc::detail::device_form<Cons>::mask(0x1u) == 0u,
                  "the merged box's bit is dropped, OBCA's moves to bit 0");

    // per-node box: a tighter steering limit on the first nodes holds there
    std::vector<Cons::Params> per((size_t)N + 1, cp);
    for (int k = 1; k <= 10; ++k) { per[k].get<Lim>().lo[5] = -0.2f; per[k].get<Lim>().hi[5] = 0.2f; }
    merged.set_stage_constraint_params(per);
    merged.solve(x0, {0, 0});
    const auto plan = merged.trajectory();
    float worst = 0.0f;
    for (int k = 1; k <= 10; ++k) worst = std::max(worst, std::fabs(plan(k, 5)) - 0.2f);
    CHECK(worst < 0.02f, "Box + OBCA: per-node steering limit 0.2 exceeded by %g", worst);
    merged.reset();
    merged.clear_stage_constraint_params();
    CHECK(same_loop(alone, merged, x0, {0, 0}, 4, step), "Box + OBCA: clear_stage_constraint_params did not restore the shared box");
    std::printf("[clean api] box with OBCA: merged into OBCA's box (no extra copy) == OBCA alone; per-node box values hold\n");
}

// solve without u_prev uses the input the last solve returned, and set_branch_seed_trajectory / set_branch_reference
// take states and inputs, constant or per node: bit-identical to the long forms, with and without hidden slacks
template <typename Model, typename Cons>
static void test_short_forms(const char* name, const cuda_mpc::Cost& c, const typename Cons::Params& cp, std::vector<float> x0) {
    using S = cuda_mpc::MPCSolver<Model, Cons, true>;
    constexpr int NX = Model::NX, NU = Model::NU, W = NX + NU;
    const int N = 20;
    S a(N, 2), b(N, 2);
    cuda_mpc::SolverOptions o; o.sqp_iterations = 2; o.admm_iterations = 100; o.dt = 0.1f; o.rho = 40.0f;
    for (S* s : {&a, &b}) { s->set_options(o); s->set_cost(c); s->set_constraint_params(cp); s->set_reference(std::vector<float>(NX, 0.0f)); }
    auto run = [&](S& s, bool give_u) {
        s.reset();
        std::vector<float> x = x0, u(NU, 0.0f), plans;
        for (int k = 0; k < 4; ++k) {
            u = give_u ? s.solve(x, u) : s.solve(x);
            for (int i = 0; i < NU; ++i) x[NX - NU + i] += 0.02f * u[i];
            const float* p = s.all_branch_trajectories();
            plans.insert(plans.end(), p, p + 2 * (N + 1) * W);
        }
        return plans;
    };
    const auto base = run(a, true);
    CHECK(base == run(b, false), "%s: solve(x) differs from solve(x, last input)", name);

    std::vector<float> xs, us, rows, xr(NX, 0.0f), ur(NU, 0.5f);
    xr[0] = 1.0f;
    for (int k = 0; k <= N; ++k) {
        std::vector<float> x(NX, 0.1f * k), u(NU, 0.05f * k);
        xs.insert(xs.end(), x.begin(), x.end()); us.insert(us.end(), u.begin(), u.end());
        rows.insert(rows.end(), x.begin(), x.end()); rows.insert(rows.end(), u.begin(), u.end());
    }
    a.set_branch_config(1, {cuda_mpc::BranchSeed::SeedTrajectory, 1.0f}); b.set_branch_config(1, {cuda_mpc::BranchSeed::SeedTrajectory, 1.0f});
    a.set_branch_seed_trajectory(1, rows); b.set_branch_seed_trajectory(1, xs, us);
    const auto seeded = run(a, true);
    CHECK(seeded == run(b, true) && seeded != base, "%s: set_branch_seed_trajectory(x, u)", name);
    a.set_branch_reference_trajectory(1, rows); b.set_branch_reference(1, xs, us);
    const auto led = run(a, true);
    CHECK(led == run(b, true) && led != seeded, "%s: set_branch_reference per node", name);
    std::vector<float> row = xr, constant;
    row.insert(row.end(), ur.begin(), ur.end());
    for (int k = 0; k <= N; ++k) constant.insert(constant.end(), row.begin(), row.end());
    a.set_branch_reference_trajectory(1, constant); b.set_branch_reference(1, xr, ur);
    const auto point = run(a, true);
    CHECK(point == run(b, true) && point != led, "%s: constant set_branch_reference", name);
    b.set_branch_reference(1, row);
    CHECK(point == run(b, true), "%s: set_branch_reference of a stage vector", name);
    CHECK(throws([&] { b.set_branch_reference(1, {1, 2, 3}); }) && throws([&] { b.set_branch_reference(1, xr, std::vector<float>(NU + 1)); }) &&
          throws([&] { b.set_branch_reference(1, row, ur); }) && throws([&] { b.set_branch_seed_trajectory(1, xs, {1}); }),
          "%s: wrong sizes accepted", name);
    std::printf("[clean api] %s: short forms == long forms (bit-identical)\n", name);
}

int main() {
    {
        cuda_mpc::BoxConstraint<Bicycle>::Params b; b.set_u_min({-2, -0.6f}); b.set_u_max({2, 0.6f});
        test_short_forms<Bicycle, cuda_mpc::BoxConstraint<Bicycle>>("bicycle", {{3, 3, 1, 0.1f}, {0.5f, 2}, {}, {1, 1}}, b, {2, 1, 0, 1});
        using Cons = cuda_mpc::CompositeConstraint<Rocket, cuda_mpc::BoxSet<Rocket>, Glide>;
        Cons::Params cp{};
        rocket_box(cp.get<0>());
        cp.get<Glide>().set_A_row(0, {1, 0, 0}, 0.0f); cp.get<Glide>().set_A_row(1, {0, 1, 0}, 0.0f); cp.get<Glide>().set_c({0, 0, 1.4f}, 0.0f);
        test_short_forms<Rocket, Cons>("rocket (automatic slacks)", {{10, 10, 10, 1, 1, 1}, {0.2f, 0.2f, 0.2f}, {}, {1, 1, 1}}, cp, {30, -20, 50, -4, 3, -8});
    }
    test_bicycle();
    test_merged_box();
    test_pendulum_dt_order();
    test_rocket_auto_slacks();
    test_names_and_views();
    test_solver_options();
    test_live_params();
    test_solve_status();
    if (g_fail) { std::printf("%d CHECK(S) FAILED\n", g_fail); return 1; }
    std::printf("CLEAN_API_TEST PASS\n");
    return 0;
}
