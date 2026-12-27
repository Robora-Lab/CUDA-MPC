// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/BabakAkbari/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License with Citation Requirement (see LICENSE). Any public work that uses
// this code must cite: B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive
// Control," arXiv:2608.03051, 2026.
//
// Articulated truck with a trailer (a dolly and a semitrailer) (shared by the truck and truck_parking examples)
// State:   x = [x3, y3, theta3, beta3, beta2, v]  (NX = 6): (x3, y3, theta3) is the semitrailer's axle pose,
//          beta3 and beta2 the two articulation angles, v the speed
// Control: u = [accel, steering_angle]            (NU = 2)

#pragma once

#include <cuda_mpc/cuda_mpc.cuh>

struct TruckModel {
    static constexpr int  NX = 6;
    static constexpr int  NU = 2;
    static constexpr bool EXACT_RK4_JACOBIAN = true;

    struct Params {
        float L1 =  1.8f;
        float L2 =  1.2f;
        float L3 =  4.5f;
        float M1 = -0.7f;
    };

    __host__ __device__ static void dynamics(const float* x, const float* u, float* dx, const Params& p) {
        const float th3 = x[2], b3 = x[3], b2 = x[4], v = x[5];
        const float a = u[0], delta = u[1];

        const float c_b3 = cosf(b3), s_b3 = sinf(b3);
        const float c_th3 = cosf(th3), s_th3 = sinf(th3);
        const float c_b2 = cosf(b2), s_b2 = sinf(b2);
        const float t_delta = tanf(delta);
        const float term1 = c_b2 + (p.M1 / p.L1) * s_b2 * t_delta;

        dx[0] = v * c_b3 * c_th3 * term1;
        dx[1] = v * c_b3 * s_th3 * term1;
        dx[2] = (v / p.L3) * s_b3 * term1;
        dx[3] = v * (s_b2 / p.L2 - (p.M1 / p.L1) * c_b2 * t_delta) - (v / p.L3) * s_b3 * term1;
        dx[4] = v * (t_delta / p.L1 - s_b2 / p.L2 + (p.M1 / (p.L1 * p.L2)) * c_b2 * t_delta);
        dx[5] = a;
    }

    __host__ __device__ static void jacobian(const float* x, const float* u, float* Jx, float* Ju, const Params& p) {
        for (int i = 0; i < NX * NX; ++i) Jx[i] = 0.0f;
        for (int i = 0; i < NX * NU; ++i) Ju[i] = 0.0f;

        const float th3 = x[2], b3 = x[3], b2 = x[4], v = x[5];
        const float delta = u[1];

        const float c_b3 = cosf(b3), s_b3 = sinf(b3);
        const float c_th3 = cosf(th3), s_th3 = sinf(th3);
        const float c_b2 = cosf(b2), s_b2 = sinf(b2);
        const float t_delta = tanf(delta);
        const float c2_delta = cosf(delta) * cosf(delta);

        const float M1_L1 = p.M1 / p.L1, inv_L2 = 1.0f / p.L2, inv_L3 = 1.0f / p.L3;
        const float term1 = c_b2 + M1_L1 * s_b2 * t_delta;
        const float term2 = -s_b2 + M1_L1 * c_b2 * t_delta;

        Jx[0 * NX + 2] = -v * c_b3 * s_th3 * term1;
        Jx[0 * NX + 3] = -v * s_b3 * c_th3 * term1;
        Jx[0 * NX + 4] =  v * c_b3 * c_th3 * term2;
        Jx[0 * NX + 5] =      c_b3 * c_th3 * term1;

        Jx[1 * NX + 2] =  v * c_b3 * c_th3 * term1;
        Jx[1 * NX + 3] = -v * s_b3 * s_th3 * term1;
        Jx[1 * NX + 4] =  v * c_b3 * s_th3 * term2;
        Jx[1 * NX + 5] =      c_b3 * s_th3 * term1;

        Jx[2 * NX + 3] =  v * inv_L3 * c_b3 * term1;
        Jx[2 * NX + 4] =  v * inv_L3 * s_b3 * term2;
        Jx[2 * NX + 5] =      inv_L3 * s_b3 * term1;

        Jx[3 * NX + 3] = -v * inv_L3 * c_b3 * term1;
        Jx[3 * NX + 4] =  v * (c_b2 * inv_L2 + M1_L1 * s_b2 * t_delta) - (v * inv_L3 * s_b3 * term2);
        Jx[3 * NX + 5] = (s_b2 * inv_L2 - M1_L1 * c_b2 * t_delta) - inv_L3 * s_b3 * term1;

        Jx[4 * NX + 4] = -v * (c_b2 * inv_L2 + (p.M1 / (p.L1 * p.L2)) * s_b2 * t_delta);
        Jx[4 * NX + 5] = t_delta / p.L1 - s_b2 * inv_L2 + (p.M1 / (p.L1 * p.L2)) * c_b2 * t_delta;

        const float inv_c2 = 1.0f / c2_delta;
        Ju[5 * NU + 0] = 1.0f;
        Ju[0 * NU + 1] = v * c_b3 * c_th3 * (M1_L1 * s_b2 * inv_c2);
        Ju[1 * NU + 1] = v * c_b3 * s_th3 * (M1_L1 * s_b2 * inv_c2);
        Ju[2 * NU + 1] = (v * inv_L3 * s_b3) * (M1_L1 * s_b2 * inv_c2);
        Ju[3 * NU + 1] = -v * (M1_L1 * c_b2 * inv_c2) - (v * inv_L3 * s_b3 * M1_L1 * s_b2 * inv_c2);
        Ju[4 * NU + 1] = v * (inv_c2 / p.L1 + (p.M1 / (p.L1 * p.L2)) * c_b2 * inv_c2);
    }
};
