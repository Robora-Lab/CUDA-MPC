// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/Robora-Lab/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
// B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
// arXiv:2608.03051, 2026.
//
// Training of a TinyMLP on the GPU, fast enough for every control step:
//
//   cuda_mpc::NetworkTrainer<Net> trainer(numbers, 2e-3f, 0.98f);   // first weights, learning rate, running average
//   trainer.train(d_x, d_y, steps, batch, d_numbers, stream);       // one step of Adam for each of the batches
//   solver.update_weights(weights, d_numbers, stream);              // the solver plans with the result
//
// A step is two kernels. In the first, every block takes SAMPLES samples through the network and back, as products of small
// matrices in shared memory, and writes the gradient of its samples. The second adds these up and takes the step. There are no
// atomics, so the result does not depend on the order in which blocks run.

#pragma once

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "neural.cuh"

namespace cuda_mpc {

template <typename Net>
struct TrainingLayout {
    static constexpr int IN = Net::IN, H = Net::HIDDEN, L = Net::LAYERS, OUT = Net::OUT, P = Net::NUM_WEIGHTS;
    static constexpr int THREADS = 128;

    // Rows of the matrices in shared memory, one column per sample: inputs, values of the hidden layers, and what the loss
    // changes by with the inputs of their activations. The last rows are the outputs.
    static constexpr int VALUES = IN, CHANGES = IN + L * H, OUTPUTS = IN + 2 * L * H, ROWS = OUTPUTS + OUT;
    static constexpr bool fits(int samples) { return ROWS * samples * (int)sizeof(float) <= 47 * 1024; }
    static constexpr int SAMPLES = fits(32) ? 32 : fits(16) ? 16 : 8;
    static_assert(fits(SAMPLES), "NetworkTrainer: the network is too large");
    static constexpr int QUADS = SAMPLES / 4;

    // Where the matrix of layer l (L: the output layer) begins in the order of PyTorch, and its size
    static constexpr int inputs(int l)  { return l == 0 ? IN : H; }
    static constexpr int outputs(int l) { return l == L ? OUT : H; }
    static constexpr int matrix(int l)  { return l == 0 ? 0 : (IN + 1) * H + (l - 1) * (H + 1) * H; }
    static constexpr int bias(int l)    { return matrix(l) + outputs(l) * inputs(l); }

    // The weights that the kernels read: every matrix in groups of four columns, then the transposed one, then b
    static constexpr int pad4(int n)     { return (n + 3) & ~3; }
    static constexpr int size(int l)     { return outputs(l) * pad4(inputs(l)) + inputs(l) * pad4(outputs(l)) + pad4(outputs(l)); }
    static constexpr int read(int l)     { return l == 0 ? 0 : size(0) + (l - 1) * size(L > 1 ? 1 : 0); }
    static constexpr int read_t(int l)   { return read(l) + outputs(l) * pad4(inputs(l)); }
    static constexpr int read_b(int l)   { return read_t(l) + inputs(l) * pad4(outputs(l)); }
    static constexpr int STORED = read(L) + size(L);
};

namespace detail {

template <typename Net>
struct TrainingBlock {
    using T = TrainingLayout<Net>;
    using Rows = float4 (*)[T::QUADS];

    // C = A B for R x K times K x SAMPLES. A is stored row by row, padded to groups of four. Each thread computes four samples of
    // four rows at a time, so that everything it loads is used four times, and passes them to put(row, quad, sum).
    template <int R, int K, typename Put>
    __device__ __forceinline__ static void product(const float* A, Rows B, int tid, Put&& put) {
        constexpr int GROUPS = (K + 3) / 4, AT_ONCE = R < 4 ? R : 4;
        const int q = tid % T::QUADS;
        for (int r = tid / T::QUADS * AT_ONCE; r < R; r += T::THREADS / T::QUADS * AT_ONCE) {
            const float4* row = reinterpret_cast<const float4*>(A) + r * GROUPS;
            float4 sum[AT_ONCE];
            #pragma unroll
            for (int n = 0; n < AT_ONCE; ++n) sum[n] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int g = 0; g < GROUPS; ++g) {
                float4 a[AT_ONCE];
                #pragma unroll
                for (int n = 0; n < AT_ONCE; ++n) a[n] = (r + n < R) ? row[n * GROUPS + g] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                #pragma unroll
                for (int k = 0; k < (K < 4 ? K : 4); ++k) {
                    if (K % 4 && 4 * g + k >= K) break;
                    const float4 b = B[4 * g + k][q];
                    #pragma unroll
                    for (int n = 0; n < AT_ONCE; ++n) add(sum[n], k == 0 ? a[n].x : k == 1 ? a[n].y : k == 2 ? a[n].z : a[n].w, b);
                }
            }
            #pragma unroll
            for (int n = 0; n < AT_ONCE; ++n) if (r + n < R) put(r + n, q, sum[n]);
        }
    }

    __device__ __forceinline__ static void add(float4& sum, float a, const float4& b) {
        sum.x += a * b.x; sum.y += a * b.y; sum.z += a * b.z; sum.w += a * b.w;
    }

    // Through layer l and all that follow, and back
    template <int l>
    __device__ __forceinline__ static void layers(const float* weights, const float* y, float scale, Rows m, float* gradient, int tid) {
        constexpr int R = T::outputs(l), K = T::inputs(l);
        Rows in = m + (l == 0 ? 0 : T::VALUES + (l - 1) * T::H);
        Rows change = m + (l == T::L ? T::OUTPUTS : T::CHANGES + l * T::H);
        const float* b = weights + T::read_b(l);

        if constexpr (l == T::L) {
            product<R, K>(weights + T::read(l), in, tid, [&](int r, int q, float4 z) {
                const float* want = y + 4 * q * R + r;
                change[r][q] = make_float4(scale * (z.x + b[r] - want[0]), scale * (z.y + b[r] - want[R]),
                                           scale * (z.z + b[r] - want[2 * R]), scale * (z.w + b[r] - want[3 * R]));
            });
            __syncthreads();
        } else {
            Rows out = m + T::VALUES + l * T::H;
            product<R, K>(weights + T::read(l), in, tid, [&](int r, int q, float4 z) {
                float4 v, d;
                v.x = Net::activate(z.x + b[r], &d.x); v.y = Net::activate(z.y + b[r], &d.y);
                v.z = Net::activate(z.z + b[r], &d.z); v.w = Net::activate(z.w + b[r], &d.w);
                out[r][q] = v;
                change[r][q] = d;
            });
            __syncthreads();
            layers<l + 1>(weights, y, scale, m, gradient, tid);

            constexpr int NEXT = T::outputs(l + 1);
            Rows after = m + (l + 1 == T::L ? T::OUTPUTS : T::CHANGES + (l + 1) * T::H);
            product<R, NEXT>(weights + T::read_t(l + 1), after, tid, [&](int r, int q, float4 s) {
                const float4 d = change[r][q];
                change[r][q] = make_float4(d.x * s.x, d.y * s.y, d.z * s.z, d.w * s.w);
            });
            __syncthreads();
        }

        // The gradient: each thread has two rows of the change in registers and goes through several inputs
        constexpr int AT_ONCE = R < 2 ? R : 2, PAIRS = (R + AT_ONCE - 1) / AT_ONCE, PER_THREAD = (PAIRS * K + T::THREADS - 1) / T::THREADS;
        int held = -1;
        float4 c[AT_ONCE][T::QUADS];
        for (int i = tid * PER_THREAD; i < (tid + 1) * PER_THREAD && i < PAIRS * K; ++i) {
            const int r = i / K * AT_ONCE, k = i % K;
            if (r != held) {
                #pragma unroll
                for (int n = 0; n < AT_ONCE; ++n) for (int q = 0; q < T::QUADS; ++q) c[n][q] = change[r + n < R ? r + n : r][q];
            }
            held = r;
            float sum[AT_ONCE] = {};
            #pragma unroll
            for (int q = 0; q < T::QUADS; ++q) {
                const float4 v = in[k][q];
                #pragma unroll
                for (int n = 0; n < AT_ONCE; ++n) sum[n] += c[n][q].x * v.x + c[n][q].y * v.y + c[n][q].z * v.z + c[n][q].w * v.w;
            }
            #pragma unroll
            for (int n = 0; n < AT_ONCE; ++n) if (r + n < R) gradient[T::matrix(l) + (r + n) * K + k] = sum[n];
        }
        for (int r = tid; r < R; r += T::THREADS) {
            float sum = 0.0f;
            for (int q = 0; q < T::QUADS; ++q) { const float4 v = change[r][q]; sum += v.x + v.y + v.z + v.w; }
            gradient[T::bias(l) + r] = sum;
        }
    }
};

template <typename Net>
__global__ void gradient_kernel(const float* __restrict__ weights, const float* __restrict__ x, const float* __restrict__ y,
                                float scale, float* __restrict__ gradients) {
    using T = TrainingLayout<Net>;
    __shared__ float4 m[T::ROWS][T::QUADS];
    const int tid = threadIdx.x, first = blockIdx.x * T::SAMPLES;
    for (int i = tid; i < T::IN * T::SAMPLES; i += T::THREADS) {
        reinterpret_cast<float*>(m[i % T::IN])[i / T::IN] = x[first * T::IN + i];
    }
    __syncthreads();
    TrainingBlock<Net>::template layers<0>(weights, y + first * T::OUT, scale, m, gradients + blockIdx.x * T::P, tid);
}

// Adam, as in PyTorch. state: for every weight its value, the two averages of Adam and the running average of the value
template <typename Net>
__global__ void adam_kernel(const float* __restrict__ gradients, int blocks, float rate, float correction, float average,
                            float4* __restrict__ state, float* __restrict__ weights, float* __restrict__ result) {
    using T = TrainingLayout<Net>;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T::P) return;
    float g = 0.0f;
    for (int b = 0; b < blocks; ++b) g += gradients[b * T::P + i];

    float4 s = state[i];
    s.y += 0.1f * (g - s.y);
    s.z += 0.001f * (g * g - s.z);
    s.x -= rate * s.y / (sqrtf(s.z) * correction + 1e-8f);
    s.w += (1.0f - average) * (s.x - s.w);
    state[i] = s;
    if (result) result[i] = s.w;

    // where the first kernel reads it
    int l = 0;
    while (l < T::L && i >= T::matrix(l + 1)) ++l;
    const int k = i - T::matrix(l), K = T::inputs(l), R = T::outputs(l);
    if (k < R * K) {
        weights[T::read(l) + k / K * T::pad4(K) + k % K] = s.x;
        weights[T::read_t(l) + k % K * T::pad4(R) + k / K] = s.x;
    } else {
        weights[T::read_b(l) + k - R * K] = s.x;
    }
}

} // namespace detail

// Trains a Net (TinyMLP) with Adam on the mean squared error.
template <typename Net>
class NetworkTrainer {
public:
    using Layout = TrainingLayout<Net>;
    static constexpr int SAMPLES = Layout::SAMPLES;      // batch sizes are multiples of this

    // weights: NUM_WEIGHTS values in the order of PyTorch. average: the result of train() is the running average
    // mean = average * mean + (1 - average) * weights, which is steadier; 0: the weights themselves
    explicit NetworkTrainer(const std::vector<float>& weights, float learning_rate = 1e-3f, float average = 0.0f)
        : rate_(learning_rate), average_(average) {
        if (weights.size() != (size_t)Net::NUM_WEIGHTS) {
            throw std::invalid_argument("NetworkTrainer: expected " + std::to_string(Net::NUM_WEIGHTS) + " weights, got " + std::to_string(weights.size()));
        }
        if (!(average >= 0.0f && average < 1.0f)) throw std::invalid_argument("NetworkTrainer: average must be in [0, 1)");
        std::vector<float> state, read((size_t)Layout::STORED, 0.0f);
        for (float w : weights) state.insert(state.end(), {w, 0.0f, 0.0f, w});
        for (int l = 0; l <= Net::LAYERS; ++l) {
            const int K = Layout::inputs(l), R = Layout::outputs(l);
            for (int r = 0; r < R; ++r) {
                for (int k = 0; k < K; ++k) {
                    const float w = weights[(size_t)(Layout::matrix(l) + r * K + k)];
                    read[(size_t)(Layout::read(l) + r * Layout::pad4(K) + k)] = w;
                    read[(size_t)(Layout::read_t(l) + k * Layout::pad4(R) + r)] = w;
                }
                read[(size_t)(Layout::read_b(l) + r)] = weights[(size_t)(Layout::bias(l) + r)];
            }
        }
        upload(state_, state);
        upload(weights_, read);
    }
    ~NetworkTrainer() { cudaFree(state_); cudaFree(weights_); cudaFree(gradients_); }
    NetworkTrainer(const NetworkTrainer&) = delete;
    NetworkTrainer& operator=(const NetworkTrainer&) = delete;

    // steps steps of Adam, each on its own batch. All arrays are in GPU memory: x (steps, batch, IN), y (steps, batch, OUT) and
    // result, which receives NUM_WEIGHTS values. The work is added to the stream; the call does not wait for it.
    void train(const float* x, const float* y, int steps, int batch, float* result, cudaStream_t stream = nullptr) {
        if (!x || !y || !result) throw std::invalid_argument("NetworkTrainer::train: null pointer");
        if (steps < 1 || batch < 1 || batch % SAMPLES) {
            throw std::invalid_argument("NetworkTrainer::train: needs at least one step and a batch that is a multiple of " + std::to_string(SAMPLES));
        }
        const int blocks = batch / SAMPLES;
        if (blocks > blocks_) {
            cudaFree(gradients_);                    // waits for the work that uses it
            gradients_ = nullptr;
            blocks_ = 0;
            check(cudaMalloc(&gradients_, (size_t)blocks * Net::NUM_WEIGHTS * sizeof(float)));
            blocks_ = blocks;
        }
        for (int k = 0; k < steps; ++k) {
            ++step_;
            const float scale = 2.0f / ((float)batch * Net::OUT);
            const float rate = (float)(rate_ / (1.0 - std::pow(0.9, step_))), correction = (float)(1.0 / std::sqrt(1.0 - std::pow(0.999, step_)));
            detail::gradient_kernel<Net><<<blocks, Layout::THREADS, 0, stream>>>(
                weights_, x + (size_t)k * batch * Net::IN, y + (size_t)k * batch * Net::OUT, scale, gradients_);
            detail::adam_kernel<Net><<<(Net::NUM_WEIGHTS + 127) / 128, 128, 0, stream>>>(
                gradients_, blocks, rate, correction, average_, state_, weights_, k == steps - 1 ? result : nullptr);
        }
        check(cudaGetLastError());
    }

private:
    static void check(cudaError_t e) {
        if (e != cudaSuccess) throw std::runtime_error(std::string("NetworkTrainer: ") + cudaGetErrorString(e));
    }
    template <typename T>
    static void upload(T*& p, const std::vector<float>& v) {
        check(cudaMalloc(&p, v.size() * sizeof(float)));
        check(cudaMemcpy(p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaStreamSynchronize(nullptr));   // train() may run in another stream, which does not wait for the copy
    }

    double rate_;
    float average_;
    long step_ = 0;
    int blocks_ = 0;
    float4* state_ = nullptr;
    float* weights_ = nullptr;
    float* gradients_ = nullptr;
};

} // namespace cuda_mpc
