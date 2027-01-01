// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/Robora-Lab/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
// B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
// arXiv:2608.03051, 2026.
//
// Tests: solve_device and solve_batch_device, which read and write the caller's GPU memory, are bit-identical to solve and
// solve_batch: with and without hidden slacks, extra optimization variables and scaling, for linear and nonlinear models, one
// and several branches, in any mix with solves on the CPU side, and after a state that is not finite.

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include <cuda_mpc/cuda_mpc.cuh>

static int g_fail = 0;
#define CHECK(cond, ...) do { if (!(cond)) { std::printf("FAIL: " __VA_ARGS__); std::printf("\n"); ++g_fail; } } while (0)

template <typename M>
struct FiniteDiff {
    template <typename P>
    __host__ __device__ static void jacobian(const float* x, const float* u, float* Jx, float* Ju, const P& p) {
        cuda_mpc::finite_diff_jacobian<M>(x, u, Jx, Ju, p);
    }
};

struct Pendulum : FiniteDiff<Pendulum> {
    static constexpr int NX = 2, NU = 1;
    static constexpr bool USE_PRECONDITIONING = true;
    struct Params { float g = 9.81f; };
    __host__ __device__ static void dynamics(const float* x, const float* u, float* dx, const Params& p) {
        dx[0] = x[1]; dx[1] = -p.g * sinf(x[0]) + u[0];
    }
};

template <bool LTI>
struct Rocket : FiniteDiff<Rocket<LTI>> {
    static constexpr int NX = 6, NU = 3;
    static constexpr bool IS_LTI = LTI;
    struct Params { float g = 9.81f; };
    __host__ __device__ static void dynamics(const float* x, const float* u, float* dx, const Params& p) {
        dx[0] = x[3]; dx[1] = x[4]; dx[2] = x[5]; dx[3] = u[0]; dx[4] = u[1]; dx[5] = u[2] - p.g;
    }
};

struct Cart : FiniteDiff<Cart> { // glob[0]: a time scale, aux[0]: free
    static constexpr int NX = 2, NU_CTRL = 1, N_GLOBAL = 1, N_AUX = 1, NU = 3;
    struct Params {};
    __host__ __device__ static void dynamics(const float* x, const float* u, float* dx, const Params&) {
        dx[0] = u[1] * x[1]; dx[1] = u[1] * u[0];
    }
};

// A buffer in GPU memory
struct Gpu {
    float* p = nullptr;
    size_t n;
    explicit Gpu(size_t n_) : n(n_) { cudaMalloc(&p, n * sizeof(float)); }
    ~Gpu() { cudaFree(p); }
    Gpu(const Gpu&) = delete;
    void set(const std::vector<float>& v) {
        cudaMemcpy(p, v.data(), n * sizeof(float), cudaMemcpyHostToDevice);
        cudaStreamSynchronize(nullptr); // a small copy can return before it has arrived, and other streams do not wait for it
    }
    std::vector<float> get() const { std::vector<float> v(n); cudaMemcpy(v.data(), p, n * sizeof(float), cudaMemcpyDeviceToHost); return v; }
};

static bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}
static bool same_stats(const cuda_mpc::SolveStats& a, const cuda_mpc::SolveStats& b) {
    return a.status == b.status && a.iters_total == b.iters_total && a.best_branch == b.best_branch && a.sqp_iters_used == b.sqp_iters_used
        && (a.residual == b.residual || a.status == cuda_mpc::SolveStatus::NonFinite);
}

// The same states solved by a (CPU side) and b (GPU memory). setup(s) prepares each.
template <typename S, typename Setup>
static void compare(const char* name, int N, int K, bool batch, std::vector<float> x0, Setup setup) {
    constexpr int NX = S::NX, NC = S::NU_CTRL, STEPS = 9, BAD = 5;
    const int n = batch ? K : 1;
    S a(N, K), b(N, K);
    setup(a); setup(b);
    cudaStream_t stream; cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);

    std::vector<std::vector<float>> xs, us;
    std::vector<cuda_mpc::SolveStats> st;
    std::vector<float> u((size_t)n * NC, 0.0f);
    std::vector<std::vector<float>> plans;
    auto plan = [&](S& s) { const float* p = s.all_branch_trajectories(); return std::vector<float>(p, p + (size_t)K * (N + 1) * S::NX_BAR); };
    for (int k = 0; k < STEPS; ++k) {
        std::vector<float> x;
        for (int b_ = 0; b_ < n; ++b_) for (int i = 0; i < NX; ++i) x.push_back(x0[i] * (1.0f - 0.05f * k) + 0.1f * b_);
        if (k == BAD) x[(size_t)(n - 1) * NX] = std::numeric_limits<float>::quiet_NaN(); // one problem that cannot be solved
        xs.push_back(x);
        std::vector<cuda_mpc::SolveStats> s;
        u = batch ? a.solve_batch(x, u, &s) : a.solve(x, u);
        us.push_back(u);
        st.push_back(batch ? s[n - 1] : a.last_stats());
        plans.push_back(plan(a));
    }
    CHECK(st[BAD].status == cuda_mpc::SolveStatus::NonFinite && st[BAD + 1].status != cuda_mpc::SolveStatus::NonFinite, "%s: NaN state", name);

    // mode 0: never waits; 1: waits every time; 2: every other solve on the CPU side; 3: u_prev = null (not for batches)
    for (int mode = 0; mode < (batch ? 3 : 4); ++mode) {
        b.reset(); setup(b);
        std::vector<std::vector<float>> got((size_t)STEPS);
        std::vector<Gpu*> dx;
        Gpu du((size_t)n * NC), log((size_t)STEPS * n * NC);
        du.set(std::vector<float>((size_t)n * NC, 0.0f));
        for (auto& x : xs) { dx.push_back(new Gpu(x.size())); dx.back()->set(x); }
        for (int k = 0; k < STEPS; ++k) {
            if (mode == 2 && k % 2) {
                cudaStreamSynchronize(stream);
                const auto r = batch ? b.solve_batch(xs[k], du.get()) : b.solve(xs[k], du.get());
                du.set(r);
            } else if (batch) {
                b.solve_batch_device(dx[k]->p, du.p, du.p, stream);
            } else {
                b.solve_device(dx[k]->p, mode == 3 ? nullptr : du.p, du.p, stream); // the result overwrites u_prev
            }
            cudaMemcpyAsync(log.p + (size_t)k * n * NC, du.p, (size_t)n * NC * sizeof(float), cudaMemcpyDeviceToDevice, stream);
            if (mode == 1) {
                const auto s = b.wait();
                CHECK((int)s.size() == n && same_stats(s[n - 1], st[k]), "%s: statistics at step %d", name, k);
                CHECK(same_bits(plan(b), plans[k]) || k == BAD, "%s: plan at step %d", name, k);
            }
        }
        cudaStreamSynchronize(stream);
        const auto all = log.get();
        for (int k = 0; k < STEPS; ++k) {
            CHECK(same_bits(std::vector<float>(all.begin() + (size_t)k * n * NC, all.begin() + (size_t)(k + 1) * n * NC), us[k]),
                  "%s: mode %d, result at step %d differs", name, mode, k);
        }
        CHECK(same_bits(plan(b), plans.back()), "%s: mode %d, last plan", name, mode);
        for (Gpu* g : dx) delete g;
    }
    bool thrown = false;
    try { b.solve_device(nullptr, nullptr, nullptr); } catch (const std::invalid_argument&) { thrown = true; }
    CHECK(thrown, "%s: null pointers accepted", name);
    cudaStreamDestroy(stream);
    std::printf("[device solve] %s: GPU memory == CPU memory (bit-identical)\n", name);
}

static cuda_mpc::SolverOptions options(cuda_mpc::InitialGuess guess) {
    cuda_mpc::SolverOptions o;
    o.dt = 0.05f; o.sqp_iterations = 2; o.admm_iterations = 120; o.rho = 30.0f; o.sqp_tol = 1e-3f; o.initial_guess = guess;
    return o;
}

template <typename S>
static void setup_pendulum(S& s, cuda_mpc::InitialGuess guess) {
    s.set_options(options(guess));
    s.set_cost({{10, 1}, {0.1f}, {}, {0.01f}});
    typename S::ConstraintParams b; b.set_u_min({-8}); b.set_u_max({8});
    s.set_constraint_params(b);
    s.set_reference({1, 0});
}

template <typename S>
static void setup_rocket(S& s) {
    s.set_options(options(cuda_mpc::InitialGuess::HoldState));
    s.set_cost({{10, 10, 10, 1, 1, 1}, {0.2f, 0.2f, 0.2f}, {}, {}});
    typename S::ConstraintParams cp{};
    cp.template get<0>().set_u_min({-9, -9, 3}); cp.template get<0>().set_u_max({9, 9, 16});
    cp.template get<1>().set_A_row(0, {1, 0, 0}, 0.0f); cp.template get<1>().set_A_row(1, {0, 1, 0}, 0.0f); cp.template get<1>().set_c({0, 0, 1.4f}, 0.0f);
    s.set_constraint_params(cp);
    s.set_reference({0, 0, 0, 0, 0, 0}, {0, 0, 9.81f});
}

template <typename S>
static void setup_cart(S& s) {
    auto o = options(cuda_mpc::InitialGuess::HoldState); o.warm_start = cuda_mpc::WarmStart::Plan;
    s.set_options(o);
    cuda_mpc::Cost c; c.Q = {10, 1}; c.R = {0.1f}; c.Q_global = {1}; c.Q_aux = {1};
    s.set_cost(c);
    typename S::ConstraintParams b; b.set_u_min({-2}); b.set_u_max({2}); b.set_global_min({0.5f}); b.set_global_max({2});
    s.set_constraint_params(b);
    s.set_reference({1, 0}, {0}, {1}, {0.2f});
}

int main() {
    using namespace cuda_mpc;
    using Guess = InitialGuess;
    using P1 = MPCSolver<Pendulum>;
    using PK = MultiBranchMPCSolver<Pendulum>;
    compare<P1>("pendulum, first plan zero", 25, 1, false, {2.5f, 0}, [](P1& s) { setup_pendulum(s, Guess::Zero); });
    compare<P1>("pendulum, first plan hold_state", 25, 1, false, {2.5f, 0}, [](P1& s) { setup_pendulum(s, Guess::HoldState); });
    compare<P1>("pendulum, given first plan", 25, 1, false, {2.5f, 0}, [](P1& s) {
        setup_pendulum(s, Guess::Zero);
        std::vector<float> plan(26 * 3); for (int k = 0; k <= 25; ++k) plan[k * 3] = 2.5f - 0.05f * k;
        s.set_initial_trajectory(plan);
    });
    compare<PK>("pendulum, 3 branches", 25, 3, false, {2.5f, 0}, [](PK& s) {
        setup_pendulum(s, Guess::Zero);
        std::vector<float> plan(26 * 2); for (int k = 0; k <= 25; ++k) plan[k * 2] = 2.5f + 0.1f * k;
        s.set_branch_seed_trajectory(1, plan); s.set_branch_config(2, {BranchSeed::HoldState, 1.0f});
    });
    compare<PK>("pendulum, 4 problems", 25, 4, true, {2.0f, 0}, [](PK& s) { setup_pendulum(s, Guess::HoldState); });

    using RN = MPCSolver<Rocket<false>, CompositeConstraint<Rocket<false>, BoxSet<Rocket<false>>, AffineSecondOrderConeSet<Rocket<false>, 2>>>;
    using RL = MPCSolver<Rocket<true>,  CompositeConstraint<Rocket<true>,  BoxSet<Rocket<true>>,  AffineSecondOrderConeSet<Rocket<true>, 2>>>;
    using RB = MPCSolver<Rocket<true>,  CompositeConstraint<Rocket<true>,  BoxSet<Rocket<true>>,  AffineSecondOrderConeSet<Rocket<true>, 2>>, true>;
    const std::vector<float> x0{5, -4, 20, -1, 1, -3};
    compare<RN>("rocket, hidden slacks", 30, 1, false, x0, [](RN& s) { setup_rocket(s); });
    compare<RL>("linear rocket, hidden slacks", 30, 1, false, x0, [](RL& s) { setup_rocket(s); });
    compare<RB>("linear rocket, 3 problems", 30, 3, true, x0, [](RB& s) { setup_rocket(s); });

    using C1 = MPCSolver<Cart>;
    using CK = MultiBranchMPCSolver<Cart>;
    compare<C1>("cart, global and auxiliary variables", 30, 1, false, {0.2f, 0}, [](C1& s) { setup_cart(s); });
    compare<CK>("cart, 3 branches", 30, 3, false, {0.2f, 0}, [](CK& s) { setup_cart(s); });

    std::printf(g_fail ? "DEVICE_SOLVE_TEST FAIL (%d)\n" : "DEVICE_SOLVE_TEST PASS\n", g_fail);
    return g_fail ? 1 : 0;
}
