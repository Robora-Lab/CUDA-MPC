// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/Robora-Lab/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
// B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
// arXiv:2608.03051, 2026.
//
// Tests: references, starting plans and results in the caller's GPU memory (set_reference_device, set_branch_references_device,
// set_branch_seeds_device, plan_device, branch_plans_device) are bit-identical to the functions that take CPU memory: for one
// and several branches, batches, hidden slacks, in any mix with them, and after the scaling has changed.

#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

#include <cuda_mpc/cuda_mpc.cuh>

static int g_fail = 0;
#define CHECK(cond, ...) do { if (!(cond)) { std::printf("FAIL: " __VA_ARGS__); std::printf("\n"); ++g_fail; } } while (0)

template <int D, typename Self>
struct PointMass { // positions and velocities in D dimensions
    static constexpr int NX = 2 * D, NU = D;
    struct Params {};
    __host__ __device__ static void dynamics(const float* x, const float* u, float* dx, const Params&) {
        for (int i = 0; i < D; ++i) { dx[i] = x[D + i]; dx[D + i] = u[i] - 0.1f * x[D + i] * x[D + i]; }
    }
    __host__ __device__ static void jacobian(const float* x, const float* u, float* Jx, float* Ju, const Params& p) {
        cuda_mpc::finite_diff_jacobian<Self>(x, u, Jx, Ju, p);
    }
};
struct Mass1 : PointMass<1, Mass1> {};
struct Mass3 : PointMass<3, Mass3> {};

struct Car {
    static constexpr int NX = 4, NU = 2;
    struct Params {};
    __host__ __device__ static void dynamics(const float* x, const float* u, float* dx, const Params&) {
        dx[0] = x[3] * cosf(x[2]); dx[1] = x[3] * sinf(x[2]); dx[2] = x[3] * tanf(u[1]) / 2.5f; dx[3] = u[0];
    }
    __host__ __device__ static void jacobian(const float* x, const float* u, float* Jx, float* Ju, const Params& p) {
        cuda_mpc::finite_diff_jacobian<Car>(x, u, Jx, Ju, p);
    }
};

struct Gpu {
    float* p = nullptr;
    size_t n;
    explicit Gpu(size_t n_) : n(n_) { cudaMalloc(&p, n * sizeof(float)); }
    ~Gpu() { cudaFree(p); }
    Gpu(const Gpu&) = delete;
    std::vector<float> get() const { std::vector<float> v(n); cudaMemcpy(v.data(), p, n * sizeof(float), cudaMemcpyDeviceToHost); return v; }
};

// stream first runs something slow, then fills dst: a function that does not keep the order reads old values
struct Delayed {
    std::vector<float> v;
    void copy_to(float* dst, cudaStream_t stream) {
        static Gpu big(size_t(1) << 25);
        for (int i = 0; i < 4; ++i) cudaMemsetAsync(big.p, i, big.n * sizeof(float), stream);
        cudaMemcpyAsync(dst, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice, stream);
    }
};

static bool same(const std::vector<float>& a, const std::vector<float>& b, float tol = 0.0f) {
    if (a.size() != b.size()) return false;
    if (tol == 0.0f) return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
    for (size_t i = 0; i < a.size(); ++i) if (!(std::fabs(a[i] - b[i]) <= tol)) return false;
    return true;
}

static cuda_mpc::SolverOptions options() {
    cuda_mpc::SolverOptions o;
    o.dt = 0.05f; o.sqp_iterations = 2; o.admm_iterations = 100; o.rho = 20.0f;
    return o;
}

template <typename S>
void set_scaling(S& s, float scale) {
    auto o = options();
    o.scaling.assign(S::NX_BAR, scale);
    s.set_options(o);
}

template <typename S, typename Setup>
static void compare(const char* name, int N, int K, bool batch, std::vector<float> x0, Setup setup, float tol = 0.0f) {
    constexpr int NX = S::NX, NC = S::NU_CTRL, W = S::NX_BAR;
    const int n = batch ? K : 1, rows = N + 1;
    S a(N, K), b(N, K);
    setup(a); setup(b);
    cudaStream_t stream; cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    Gpu d_ref(rows * W), d_refs(K * rows * W), d_plans(K * rows * W), d_plan(rows * W), d_all(K * rows * W), d_x(n * NX), d_u(n * NC);

    // K trajectories, or one. Each step has others
    auto rows_of = [&](int k, int count, float size) {
        std::vector<float> v((size_t)count * rows * W);
        for (size_t i = 0; i < v.size(); ++i) v[i] = size * std::sin(0.37f * (float)i / W + 1.7f * (i % W) + k);
        return v;
    };
    auto part = [&](const std::vector<float>& v, int c) { return std::vector<float>(v.begin() + (size_t)c * rows * W, v.begin() + (size_t)(c + 1) * rows * W); };
    std::vector<float> u((size_t)n * NC, 0.0f);
    for (int k = 0; k < 14; ++k) {
        Delayed ref{rows_of(k, 1, 0.5f)}, refs{rows_of(k + 50, K, 0.4f)}, plans{rows_of(k + 90, K, 0.3f)};
        const bool set_ref = k % 2 == 0, set_refs = k % 3 == 1, set_plans = k % 4 == 2;
        if (set_ref) {
            a.set_reference_trajectory(ref.v);
            ref.copy_to(d_ref.p, stream);
            b.set_reference_device(d_ref.p, stream);
            cudaMemsetAsync(d_ref.p, 0xFF, d_ref.n * sizeof(float), stream); // free for other work
        }
        if (set_refs) {
            for (int c = 0; c < K; ++c) a.set_branch_reference_trajectory(c, part(refs.v, c));
            refs.copy_to(d_refs.p, stream);
            b.set_branch_references_device(d_refs.p, stream);
            cudaMemsetAsync(d_refs.p, 0xFF, d_refs.n * sizeof(float), stream);
        }
        if (set_plans) {
            for (int c = 0; c < K; ++c) a.set_branch_seed_trajectory(c, part(plans.v, c));
            plans.copy_to(d_plans.p, stream);
            b.set_branch_seeds_device(d_plans.p, stream);
            cudaMemsetAsync(d_plans.p, 0xFF, d_plans.n * sizeof(float), stream);
        }
        if (k == 5)  { setup(a); setup(b); a.set_reference_trajectory(ref.v); b.set_reference_trajectory(ref.v); } // the cost again
        if (k == 8)  { a.clear_branch_references(); b.clear_branch_references(); }
        if (k == 9)  { a.set_branch_reference_trajectory(K - 1, ref.v); b.set_branch_reference_trajectory(K - 1, ref.v); }
        if (k == 11 || k == 12) { // another scaling, which is a power of two, so that scaling twice is exact
            for (S* s : {&a, &b}) {
                set_scaling(*s, k == 11 ? 2.0f : 0.5f);
            }
        }
        std::vector<float> x;
        for (int c = 0; c < n; ++c) for (int i = 0; i < NX; ++i) x.push_back(x0[i] * (1.0f - 0.04f * k) + 0.05f * c);
        const std::vector<float> u_prev = u;
        u = batch ? a.solve_batch(x, u) : a.solve(x, u);
        std::vector<float> got;
        if (k % 5 == 4) {
            got = batch ? b.solve_batch(x, u_prev) : b.solve(x, u_prev);
            if (!batch) b.plan_device(d_plan.p, stream);
            b.branch_plans_device(d_all.p, stream);
            cudaStreamSynchronize(stream);
        } else {
            cudaMemcpyAsync(d_x.p, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_u.p, u_prev.data(), u_prev.size() * sizeof(float), cudaMemcpyHostToDevice, stream);
            if (batch) b.solve_batch_device(d_x.p, d_u.p, d_u.p, stream);
            else       b.solve_device(d_x.p, d_u.p, d_u.p, stream);
            if (!batch) b.plan_device(d_plan.p, stream);
            b.branch_plans_device(d_all.p, stream);
            cudaStreamSynchronize(stream);
            got = d_u.get();
        }
        CHECK(same(got, u, tol), "%s: result at step %d", name, k);
        const float* p = a.all_branch_trajectories();
        CHECK(same(d_all.get(), std::vector<float>(p, p + (size_t)K * rows * W), tol), "%s: all plans at step %d", name, k);
        if (!batch) {
            const float* q = a.predicted_trajectory();
            CHECK(same(d_plan.get(), std::vector<float>(q, q + (size_t)rows * W), tol), "%s: plan at step %d", name, k);
        }
    }
    bool thrown = false;
    try { b.plan_device(nullptr); } catch (const std::invalid_argument&) { thrown = true; }
    CHECK(thrown, "%s: null pointer accepted", name);
    cudaStreamDestroy(stream);
    std::printf("[device rows] %s: GPU memory == CPU memory%s\n", name, tol == 0.0f ? " (bit-identical)" : "");
}

template <typename S>
static void setup_mass(S& s) {
    s.set_options(options());
    s.set_cost({std::vector<float>(S::NX, 5.0f), std::vector<float>(S::NU_CTRL, 0.2f), {}, {}});
}

int main() {
    using namespace cuda_mpc;
    using M1 = MPCSolver<Mass1>;
    using MK = MultiBranchMPCSolver<Mass1>;
    compare<M1>("one problem", 20, 1, false, {1, 0}, [](M1& s) { setup_mass(s); });
    compare<MK>("3 branches", 20, 3, false, {1, 0}, [](MK& s) { setup_mass(s); });
    compare<MK>("3 branches, one from its own plan every time", 20, 3, false, {1, 0}, [](MK& s) {
        setup_mass(s); s.set_branch_config(1, {BranchSeed::SeedTrajectory, 1.0f});
    });
    compare<MK>("4 problems", 20, 4, true, {1, 0}, [](MK& s) { setup_mass(s); });

    using Cone = CompositeConstraint<Mass3, BoxSet<Mass3>, AffineSecondOrderConeSet<Mass3, 2>>; // 3 hidden slacks
    auto setup_cone = [](auto& s) {
        setup_mass(s);
        typename Cone::Params cp{};
        cp.template get<0>().set_u_min({-9, -9, -9}); cp.template get<0>().set_u_max({9, 9, 9});
        cp.template get<1>().set_A_row(0, {1, 0, 0}, 0.0f); cp.template get<1>().set_A_row(1, {0, 1, 0}, 0.0f);
        cp.template get<1>().set_c({0, 0, 0}, 4.0f);
        s.set_constraint_params(cp);
    };
    using H1 = MPCSolver<Mass3, Cone>;
    using HK = MultiBranchMPCSolver<Mass3, Cone>;
    compare<H1>("hidden slacks", 15, 1, false, {1, 2, 0, 0, 0, 1}, [&](H1& s) { setup_cone(s); });
    compare<HK>("hidden slacks, 3 problems", 15, 3, true, {1, 2, 0, 0, 0, 1}, [&](HK& s) { setup_cone(s); });

    { // the duals of collision avoidance are computed on the CPU: no silent start without them
        using Park = CompositeConstraint<Car, BoxSet<Car>, OBCAConstraint<Car, 1, 0, 1, 2>>;
        MultiBranchMPCSolver<Car, Park> s(10, 2);
        Gpu d(2 * 11 * 6);
        bool thrown = false;
        try { s.set_branch_seeds_device(d.p); } catch (const std::invalid_argument&) { thrown = true; }
        CHECK(thrown, "plans without duals accepted");
    }

    std::printf(g_fail ? "DEVICE_ROWS_TEST FAIL (%d)\n" : "DEVICE_ROWS_TEST PASS\n", g_fail);
    return g_fail ? 1 : 0;
}
