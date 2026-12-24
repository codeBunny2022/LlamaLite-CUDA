// layernorm and rmsnorm using warp shuffle reduction
// 1 warp (32 threads) per token row
// each thread handles D/32 elements (or loops with stride 32 for any D)
// single pass mean+variance via konig formula
// zero shared memory for the reduction
// and float4 vectorised load/store when D%4==0

#include <cuda_runtime.h>
#include "../include/norm.cuh"
#include "../include/device_tensor.cuh"

// here are defintaion of newly added reg_cache logic in pass 1 and 2 of layernorm kernel
static constexpr int REG_CACHE_MAX_D = 128;                // cache registers when D<=this
static constexpr int MAX_REG_ELEMS = REG_CACHE_MAX_D / 32; // = 4 per thread

// layer norm kernel grid (M,1) that is one block per token row and block(32,1)one warp per block
// the reaon to keep 1 warp per block is
// for D=128 each thread handles 128/32=4 elements
// a warp reduction (5 shuffles) will give us row sum
// using more threads will require inter-warp reduction via shared memory
// this will add __syncthreads() overhead with no benifit when D is small
// and in case of large D ie D=4096 in llama we use multiple warps

// we have two memory access pattern here
// pass 1 (load for stats): thread lane loads x[rows,lane],x[row,lane+32], x[row,lane+64, x[row,lane+96]] -> 4 floats
// pass 2 (normalise): same access pattern, writes to output
// both passes are perfectly coalsced (32 consecutive threads, stride 1)
template <bool USE_REG_CACHE>
// this template param ablove will be true for D <= 128  and false for D >128 (at this the pass 2 hits l1,2)
__global__ void layernorm_kernel(
    const float *__restrict__ input, // [M,D] input
    float *__restrict__ output,      // [M,D] output
    const float *__restrict__ gamma, // [D] learned scale
    const float *__restrict__ beta,  // [D] learned bias
    int M, int D,                    // M are rows(tokens), D is hidden dim
    float eps                        // typically 1e-5 for BERT, 1e-6 Llama
)
{
    // each block = 1 warp = 32 threads handles 1 row
    int row = blockIdx.x;   // which token row[0,M)
    int lane = threadIdx.x; // which lane in warp [0,31]

    if (row >= M)
        return;

    // pointer to the start of this row in input and output
    const float *x_row = input + row * D;
    float *y_row = output + row * D;

    // first we compute local sum and sum_sq
    // for d=128, lane 0 handles cols {0,32,64,96} {stride-32 access}
    // for any d, the loop `col +=32` handles non-power-of-2 d correctly
    // konig formula: Var(x)=E[x squared]-E[x]squared
    // we accumulate sum and sum_sq in ONE pass - no second read of the row
    // float4 path: when D%4==0 and lane*4 < D, load 4 floats at once
    // we use the stride-32 loop for generality (handles any d divisible by 4)

    float local_sum = 0.0f;
    float local_sum_sq = 0.0f;

    // general path: stride-32 loop, handles any D
    // for d=128: 4 iterations (cols 0,32,64,96 for lane 0)
    // for d=768: 24 iteraions (BERT-base)
    // for d=4096: 128 iterations (Llama-3-8B) - see multi-warp note below

    // ----------------------------------------------------------
    // i have made changes in pass 1 and in pass 2 below because pass 1 loaded x_row[col] and pass 2 loads it again so for pass 2 i instead hold the floats in local register array
    // now pass 2 will hit this register rather than load instruction

    float reg_x[MAX_REG_ELEMS];
    if constexpr (USE_REG_CACHE)
    {
#pragma unroll
        for (int i = 0; i < MAX_REG_ELEMS; ++i)
        {
            int col = lane + i * 32;
            float x = (col < D) ? x_row[col] : 0.0f;
            reg_x[i] = x;
            local_sum += x;
            local_sum_sq += x * x;
        }
    }
    else
    {
        for (int col = lane; col < D; col += 32)
        {
            float x = x_row[col];
            local_sum += x;
            local_sum_sq += x * x; // compiler uses ffma: x*x+local_sum_sq
        }
    }

    // warp reduction: sum and sum_sq simultaneously
    // after warp_reduce_sum2, EVERY lane holds the identical totals
    // cost: 10 __shfl_xor_sync instructions()
    // this replaces: write to shared mem -> __syncthreads() -> tree reduction

    warp_reduce_sum2(local_sum, local_sum_sq);
    // all 32 lanes compute identical mean and inv_std (same input after reduce)
    // no broadcast needed as every lane already has an answer
    // inv_std = 1/ sqrt(sigma squared+ epsilon) via rsqrtf -> single mufu.sqrt instruction
    // rsqrtf is approx 4 ulp accurate, which is sufficient for layernorm

    float mean = local_sum / float(D);

    // need some space here :)
    // actually there is a critical bug here the catastrophic cancellation we call it
    // in konig formula in fp32, if mean is really large (approx say 1000) and variance is tiny (approx say 1e-5) both these terms will round to same fp32 value
    // and their difference can be small negative number eg -1e-7f due to rounding
    // then without fmaxf: rsqrt(-1e-7f + 1e-5f) is fine BUT
    //                     rsqrt(-1e-7f + 1e-5f) = rsqrtf(negative) =NAN!
    // fmaxf(0.0f,variance) clamps any negative result to 0 and then rsqrtf(0.0f +eps) = rsqrtf(eps) - a large but finite number
    // the output will be large but not NAN and this will preserve the stability

    float variance = (local_sum_sq / (float)D) - (mean * mean);
    variance = fmaxf(0.0f, variance); // fmaxf to clamp to non-negative value
    float inv_std = rsqrtf(variance + eps);

    // now i normalise scale shift
    // y_j = (x_j - new) * inv_std * gamma_j +beta_j
    // all operations are in registers except load(x,gamma,beta) an store(y)
    // the compiler fuses (x-mean)*inv_std*gamma+beta into 2 fma :t=(x-mean)*inv_std; y=t* gamma+beta
    // memory access:same stride-32 pattern as pass1 -> coalsced reads/writes

    // for (int col = lane; col < D; col += 32)
    // {
    //     float x = x_row[col];
    //     float g = gamma[col];
    //     float b = beta[col];

    //     // fused: y=(x-mean) *inv_std*gamma+beta
    //     // first normalise -> t=(x-mean)*inv_std
    //     // second affine-> y=t*gamma+beta (ffma)
    //     float t = (x - mean) * inv_std;
    //     y_row[col] = __fmaf_rn(t, g, b); // t*g+b is 1 ffma
    // }

    if constexpr (USE_REG_CACHE)
    {
#pragma unroll
        for (int i = 0; i < MAX_REG_ELEMS; ++i)
        {
            int col = lane + i * 32;
            if (col < D)
            {
                float x = reg_x[i];
                float t = (x - mean) * inv_std;
                y_row[col] = __fmsf_rn(t, gamma[col], beta[col]);
            }
        }
    }
    else
    {
        for (int col = lane; col < D; col += 32)
        {
            float x = x_row[col];
            float t = (x - mean) * inv_std;
            y_row[col] = __fmaf_rn(t, gamma[col], beta[col]);
        }
    }
}

// RMS norm kernel
// this one is simpler than layernorm as it has no substraction and no beta also saves 1 reduction value
// ms= mean(x squared)=sum(x squared)/D
// y_j=x_j*rsqrtf(ms+epsilon)* y_j
// it is used in llama 1,2,3, mistral and phi3 too
// overall rms norm has 30 % less operations than layernorm while still matching the quality empharically on llms
// and helps in faster inference as compared tyo layernorm
template <bool USE_REG_CACHE>
__global__ void rmsnorm_kernel(
    const float *__restrict__ input, // [M,D] input
    float *__restrict__ output,      // [M,D] output
    const float *__restrict__ gamma, // [D] learned scale
    int M, int D,                    // M are rows(tokens), D is hidden dim
    float eps                        // typically 1e-5 for BERT, 1e-6 Llama
)
{
    // each block = 1 warp = 32 threads handles 1 row
    int row = blockIdx.x;   // which token row[0,M)
    int lane = threadIdx.x; // which lane in warp [0,31]

    if (row >= M)
        return;

    // pointer to the start of this row in input and output
    const float *x_row = input + row * D;
    float *y_row = output + row * D;

    // pass 1: rmsnorm only needs sum(x^2) this saves 1 accumulator register and 1 addition per element vs layernorm

    float local_sum_sq = 0.0f;
    if constexpr (USE_REG_CACHE)
    {
#pragma unroll
        for (int i = 0; i < MAX_REG_ELEMS; ++i)
        {
            int col = lane + i * 32;
            float x = (col < D) ? x_row[col] : 0.0f;
            reg_x[i] = x;
            local_sum_sq += x * x;
        }
    }
    else
    {
        for (int col = lane; col < D; col += 32)
        {
            float x = x_row[col];
            local_sum_sq += x * x; // compiler uses ffma: x*x+local_sum_sq
        }
    }

    // single warp reduction (just 5 shuffles not 10 like layernorm)

    local_sum_sq = warp_reduce_sum(local_sum_sq);

    // ms=mean square
    // inv_rms = 1/ sqrt(ms+ epsilon)

    float ms = fmaxf(0.0f, local_sum_sq / (float)D); // clamped ms before rsqrtf
    float inv_rms = rsqrtf(ms + eps);

    // pass 2: scale
    // y_j = x_j* inv_rms * y_j
    // no beta, no mean substraction (1 fmul per element) vs (2 fmas in LN)
    if constexpr (USE_REG_CACHE)
    {
#pragma unroll
        for (int i = 0; i < MAX_REG_ELEMS; ++i)
        {
            int col = lane + i * 32;
            if (col < D)
            {
                y_row[col] = reg_x[i] * inv_rms * gamma[col];
            }
        }
    }
    else
    {
        for (int col = lane; col < D; col += 32)
        {
            y_row[col] = x_row[col] * inv_rms * gamma[col]; // t*g+b is 1 ffma
        }
    }
}

// multi-warp layernorm for large D (D=768,1024,4096)
// now if we want to use multiplewarps per row for parallelism
// we need interwarp reduction via shared memory
// this kernel will use warps_per_row warps, each reducing their partial sums into shared memory then warp0 does final reduction
// lets say 1 warp per row for D=128,128/32=4 elements each

template <int WARPS_PER_ROW>
__global__ void layernorm_multiwarp_kernel(
    const float *__restrict__ input, // [M,D] input
    float *__restrict__ output,      // [M,D] output
    const float *__restrict__ gamma, // [D] learned scale
    const float *__restrict__ beta,
    int M, int D, // M are rows(tokens), D is hidden dim
    float eps     // typically 1e-5 for BERT, 1e-6 Llama
)
{
    // shared memory: sum and sum_sq both per warp for interwarp reduction
    // layout: [0..WARPS_PER_ROW-1]= partial sums and [WARPS_PER_ROW...WARPS_PER_ROW*2] = partial sum_sq

    __shared__ float smem[2 * WARPS_PER_ROW];

    int row = blockIdx.x;
    int lane = threadIdx.x % 32;
    int warp_id = threadIdx.x / 32;

    if (row >= M)
        return;

    // pointer to the start of this row in input and output
    const float *x_row = input + row * D;
    float *y_row = output + row * D;

    // pass 1: each warp acumulates its partial sum and sum_sq
    // warp_id handles columns: warp_id,warp_id +WARPS_PER_ROW*32 , ie thred(warp_id *32+lane) handles cols

    float local_sum = 0.0f;
    float local_sum_sq = 0.0f;

    for (int col = warp_id * 32 + lane; col < D; col += WARPS_PER_ROW * 32)
    {
        float x = x_row[col];
        local_sum_sq += x;
        local_sum_sq += x * x; // compiler uses ffma: x*x+local_sum_sq
    }

    // intra warp reduction (each warp reduces its own 32 lanes)

    warp_reduce_sum2(local_sum, local_sum_sq);

    if (lane == 0)
    {
        smem[warp_id] = local_sum;
        smem[warp_id + WARPS_PER_ROW] = local_sum_sq;
    }

    // all warps mush finish writing before warp0 reads
    __syncthreads();

    // now inter warp reduction where warp0 sums the warps_per_row partial results
    // only warp0 participate by loading partial sums from shared memory and perform a final warp shuffle reduction over WARPS_PER_ROW values since WARPS_PER_ROW <= 8, this fits in a single warp (32 lanes)

    float total_sum = 0.0f;
    float total_sum_sq = 0.0f;

    if (warp_id == 0)
    {
        // lane i reads partial result from warp i (if i<warps_per_row)
        if (lane < WARPS_PER_ROW)
        {
            total_sum = smem[lane];
            total_sum_sq = smem[lane + WARPS_PER_ROW];
        }
        // reduce across the WARPS_PER_ROW active lanes
        // (inactive lanes contribute 0.0f, which is identity for sum)
        warp_reduce_sum2(total_sum, total_sum_sq);
        // now lanes 0 of warps 0 hold the true totals
        // broadcast to all lanes of warp0 via shared memory
        if (lane == 0)
        {
            smem[0] = total_sum;
            smem[1] = total_sum_sq;
        }
    }

    // all warps read the final totals from shared memory
    __syncthreads();
    total_sum = smem[0];
    total_sum_sq = smem[1];

    // compute statistics
    float mean = total_sum / (float)D;
    float variance = (total_sum_sq / (float)D) - (mean * mean);
    variance = fmaxf(0.0f, variance); // clamped variance here before rsqrtf
    float inv_std = rsqrtf(variance + eps);

    // normalize
    for (int col = warp_id * 32 + lane; col < D; col += WARPS_PER_ROW * 32)
    {
        float x = x_row[col];
        float t = (x - mean) * inv_std;
        y_row[col] = __fmaf_rn(t, gamma[col], beta[col]);
    }
}

__global__ void layernorm_inplace_kernel(
    float *__restrict__ inout,
    const float *__restrict__ gamma,
    const float *__restrict__ beta,
    int M, int D,
    float eps)
{
    // here i will reuse layernorm_kernel logic with both input and output being inout
    // cuda allows aliased pointers in global functions
    int row = blockIdx.x;   // which token row[0,M)
    int lane = threadIdx.x; // which lane in warp [0,31]

    if (row >= M)
        return;

    // pointer to the start of this row in input and output
    float *x_row = inout + row * D;

    float local_sum = 0.0f;
    float local_sum_sq = 0.0f;

    for (int col = lane; col < D; col += 32)
    {
        float x = x_row[col];
        local_sum += x;
        local_sum_sq += x * x; // compiler uses ffma: x*x+local_sum_sq
    }

    warp_reduce_sum2(local_sum, local_sum_sq);

    float mean = local_sum / float(D);
    float variance = (local_sum_sq / (float)D) - (mean * mean);
    variance = fmaxf(0.0f, variance);
    float inv_std = rsqrtf(variance + eps);

    for (int col = lane; col < D; col += 32)
    {
        float x = x_row[col];
        float t = (x - mean) * inv_std;
        x_row[col] = __fmaf_rn(t, gamma[col], beta[col]); // t*g+b is 1 ffma
    }
}

__global__ void rmsnorm_inplace_kernel(
    float *__restrict__ inout,
    const float *__restrict__ gamma,
    int M, int D,
    float eps)
{
    int row = blockIdx.x;   // which token row[0,M)
    int lane = threadIdx.x; // which lane in warp [0,31]

    if (row >= M)
        return;

    float *x_row = inout + row * D;

    float local_sum_sq = 0.0f;

    for (int col = lane; col < D; col += 32)
    {
        float x = x_row[col];
        local_sum_sq += x * x; // compiler uses ffma: x*x+local_sum_sq
    }

    local_sum_sq = warp_reduce_sum(local_sum_sq);

    float inv_rms = rsqrtf(local_sum_sq / (float)D + eps);

    for (int col = lane; col < D; col += 32)
    {

        x_row[col] = x_row[col] * inv_rms * gamma[col]; // t*g+b is 1 ffma
    }
}

// launchers to dispatch to correct kernels based on D
// helpers choose warps_per_row based on D
// goal: each warp handles atlest 4 elements (D/(WARPS_PER_ROW*32)>=4)

static int choose_warps(int D)
{
    if (D <= 128)
        return 1;
    else if (D <= 512)
        return 2;
    else if (D <= 2048)
        return 4;
    else
        return 8;
}

void launch_layernorm(
    const float *d_input, // [M,D] input
    float *d_output,      // [M,D] output
    const float *d_gamma, // [D] learned scale
    const float *d_beta,  // [D] learned bias
    int M, int D,         // M are rows(tokens), D is hidden dim
    float eps,            // typically 1e-5 for BERT, 1e-6 Llama
    cudaStream_t stream = 0)
{
    int warps = choose_warps(D);
    dim3 block(warps * 32, 1);
    dim3 grid(M, 1);

    if (warps == 1)
    {
        if (D <= REG_CACHE_MAX_D)
        {
            layernorm_kernel<true><<<grid, block, 0, stream>>>(
                d_input, d_output, d_gamma, d_beta, M, D, eps);
        }
        else
        {
            layernorm_kernel<false><<<grid, block, 0, stream>>>(
                d_input, d_output, d_gamma, d_beta, M, D, eps);
        }
    }
    else
    {
        switch (warps)
        {
        case 2:
            layernorm_multiwarp_kernel<2><<<grid, block, 0, stream>>>(
                d_input, d_output, d_gamma, d_beta, M, D, eps);
            break;
        case 4:
            layernorm_multiwarp_kernel<4><<<grid, block, 0, stream>>>(
                d_input, d_output, d_gamma, d_beta, M, D, eps);
            break;
        case 8:
            layernorm_multiwarp_kernel<8><<<grid, block, 0, stream>>>(
                d_input, d_output, d_gamma, d_beta, M, D, eps);
            break;
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_rmsnorm(
    const float *d_input, // [M,D] input
    float *d_output,      // [M,D] output
    const float *d_gamma, // [D] learned scale
    int M, int D,         // M are rows(tokens), D is hidden dim
    float eps,            // typically 1e-5 for BERT, 1e-6 Llama
    cudaStream_t stream = 0)
{
    dim3 block(32, 1);
    dim3 grid(M, 1);

    // same here dispatch on D for register cache
    if (D <= REG_CACHE_MAX_D)
    {
        rmsnorm_kernel<true><<<grid, block, 0, stream>>>(
            d_input, d_output, d_gamma, M, D, eps);
    }
    else
    {
        rmsnorm_kernel<false><<<grid, block, 0, stream>>>(
            d_input, d_output, d_gamma, M, D, eps);
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_layernorm_inplace(
    float *d_inout,       // [M,D] input
    const float *d_gamma, // [D] learned scale
    const float *d_beta,  // [D] learned bias
    int M, int D,         // M are rows(tokens), D is hidden dim
    float eps,            // typically 1e-5 for BERT, 1e-6 Llama
    cudaStream_t stream = 0)
{
    dim3 block(32, 1);
    dim3 grid(M, 1);
    layernorm_inplace_kernel<<<grid, block, 0, stream>>>(
        d_inout, d_gamma, d_beta, M, D, eps);
    CUDA_CHECK(cudaGetLastError());
}

void launch_rmsnorm_inplace(
    float *d_inout,       // [M,D] input
    const float *d_gamma, // [D] learned scale
    int M, int D,         // M are rows(tokens), D is hidden dim
    float eps,            // typically 1e-5 for BERT, 1e-6 Llama
    cudaStream_t stream = 0)
{
    dim3 block(32, 1);
    dim3 grid(M, 1);
    launch_rmsnorm_inplace<<<grid, block, 0, stream>>>(
        d_inout, d_gamma, M, D, eps);
    CUDA_CHECK(cudaGetLastError());
}