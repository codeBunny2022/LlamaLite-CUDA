// these are the declarations for layernorm and rms norm kernels + launchers
// both normalisation types share warp_reduce_sum primitive

#pragma once
#include <cuda_runtime.h>

// warp shuffle reduction
// will compute the sum of `val` across all 32 lanes in a warp
// after this call every lane will hold identical total sum
// this is how the butterfly works (D=32 lanes, showing lane 0's value)
// initial lane 0 holds v0
// offset=16 v0 +=v16 (lane 0 XOR with lane 16)
// offset=8 v0 +=v8+v24 (lane 0 xor with lane 8 which already has v8+v24)
// offset=4 v0 +=v4+v12+v20+v28
// offset=2 v0 +=v2+v6+v10+v14+v18+v22+v26+v30
// offset=1 v0 +=all odd lanes -> v0 = sum of all 32 values
// 0xffffffff = warp mask : all 32 lanes participate
// cost: 5 _shfl_xor_sync instructions = 5 clock cycles, zero shared memory

__device__ __forceinline__ float warp_reduce_sum(float val)
{
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
    {
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    return val;
}

// warp_reduce_sum for two values simultaneously
// and instead of calling warp reduce sum twice (10 instructions)
// i will interleave the two reductions in same 5 step butterfly
// this halves the shuffle instructions count for mean+variance cases
// after return both sum and sum_sq hold their warp wide totals

__device__ __forceinline__ void warp_reduce_sum2(float &sum, float &sum_sq)
{
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
    {
        sum += __shfl_xor_sync(0xffffffff, sum, offset);
        sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, offset);
    }
    // both sum and sumsq now holds warp wide totals in every lane
}

// launcher declarations

// layernorm: y=(x-new)/(sqrt(sigma squared+epsilon)*gamma+beta)
// input/output: [M,D] gamma/beta: [D]
void launch_layernorm(
    const float *d_input, // [M,D] input
    float *d_output,      // [M,D] output
    const float *d_gamma, // [D] learned scale
    const float *d_beta,  // [D] learned bias
    int M, int D,         // M are rows(tokens), D is hidden dim
    float eps,            // typically 1e-5 for BERT, 1e-6 Llama
    cudaStream_t stream = 0);

// RMSNorm: y= x/ sqrt(mean(x squared)+ epsilon) * gamma (no mean substraction, no beta)
// input/output: [M,D] gamma: [D]
void launch_rmsnorm(
    const float *d_input, // [M,D] input
    float *d_output,      // [M,D] output
    const float *d_gamma, // [D] learned scale
    int M, int D,         // M are rows(tokens), D is hidden dim
    float eps,            // typically 1e-5 for BERT, 1e-6 Llama
    cudaStream_t stream = 0);

// in place variants
void launch_layernorm_inplace(
    float *d_inout,       // [M,D] input
    const float *d_gamma, // [D] learned scale
    const float *d_beta,  // [D] learned bias
    int M, int D,         // M are rows(tokens), D is hidden dim
    float eps,            // typically 1e-5 for BERT, 1e-6 Llama
    cudaStream_t stream = 0);

void launch_rmsnorm_inplace(
    float *d_inout,       // [M,D] input
    const float *d_gamma, // [D] learned scale
    int M, int D,         // M are rows(tokens), D is hidden dim
    float eps,            // typically 1e-5 for BERT, 1e-6 Llama
    cudaStream_t stream = 0);