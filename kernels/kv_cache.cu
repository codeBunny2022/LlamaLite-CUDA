// two kernels for kv cache operation during autoregressive decode
// 1. append_kv_kernel: write one new token's kv vectors into cache slot seq_pos, called once per layer decode step
// input: new_k[batch,H,d], new_v[batch,H,d]
// effect: k_cache[b,h,seq_pos,:]=new_k[b,h,:] for each b,h

// 2. decode attention kernel, single token attention(M=1) over the full kv cache prefix[0,seq_len)
// query: q[batch,H,d]
// keys: k_cache[batch,H,S_max,d]
// value: v_cache[batch,H,S_max,d]
// output: o[batch,H,d]
// uses flashdecoding-style online softmax entirely in registers
// no shared mem needed here single query vector fits in register file

#include <cuda_runtime.h>
#include <float.h>
#include <stdexcept>
#include <string>
#include "../include/kv_cache.cuh"
#include "../include/device_tensor.cuh"
#include "../include/norm.cuh"

#define DECODE_HEAD_DIM 64

// append_kv_kernel will write new_k and new_v into seq_pos of the KV cache
// grid(batch*H,1) one block per batch head pair
// block(d,1) one thread per head dim column

__global__ void append_kv_kernel(
    const float *__restrict__ new_k,
    const float *__restrict__ new_v,
    float *__restrict__ k_cache,
    float *__restrict__ v_cache,
    int S_max,
    int d,
    int seq_pos)
{
    int bh = blockIdx.x;
    int d_col = threadIdx.x;

    // source
    float k_val = new_k[bh * d + d_col];
    float v_val = new_v[bh * d + d_col];

    // destinationn
    size_t cache_idx = static_cast<size_t>(bh) * (S_max * d) + static_cast<size_t>(seq_pos) * d + d_col;
    k_cache[cache_idx] = k_val;
    v_cache[cache_idx] = v_val;
}

__global__ void decode_attention_kernel(
    const float *__restrict__ q,
    const float *__restrict__ k_cache,
    const float *__restrict__ v_cache,
    float *__restrict__ o,
    int S_max,
    int seq_len,
    int d,
    float scale)
{
    int bh = blockIdx.x;
    int lane = threadIdx.x;

    const float *q_bh = q + static_cast<size_t>(bh) * d;
    const float *k_bh = k_cache + static_cast<size_t>(bh) * S_max * d;
    const float *v_bh = v_cache + static_cast<size_t>(bh) * S_max * d;
    float *o_bh = o + static_cast<size_t>(bh) * d;

    constexpr int ELEMS_PER_THREAD = DECODE_HEAD_DIM / 32;

    float q_reg[ELEMS_PER_THREAD];
#pragma unroll
    for (int e = 0; e < ELEMS_PER_THREAD; ++e)
    {
        int col = lane + e * 32;
        q_reg[e] = (col < d) ? q_bh[col] : 0.0f;
    }

    // now comes online softmax
    // here i have a running max, a running softmax denominator and a running unnormalised output
    float m = -FLT_MAX;
    float l = 0.0f;
    float o_reg[ELEMS_PER_THREAD];
#pragma unroll
    for (int e = 0; e < ELEMS_PER_THREAD; ++e)
        o_reg[e] = 0.0f; // basically one elem per therad and this is initialisation

    // main loop is going to stream over cached key/value positions
    // each position t will require one warp cooperative dot product and one online softmax update
    // memory access pattern for key and value tokens will be k_bh+t*d (stride d apart)

    for (int t = 0; t < seq_len; ++t)
    {
        const float *k_t = k_bh + static_cast<size_t>(t) * d;
        const float *v_t = v_bh + static_cast<size_t>(t) * d;

        // warp cooperative dot product
        // it will cost elemsperthread fmas per lane + 5 __shfl_xor_sync calls

        float partial_dot = 0.0f;
#pragma unroll
        for (int e = 0; e < ELEMS_PER_THREAD; ++e)
        {
            int col = lane + e * 32;
            if (col < d)
            {
                partial_dot += q_reg[e] * k_t[col];
            }
        }

        // all 32 lanes will recieve same s_t after reduction
        float s_t = warp_reduce_sum(partial_dot) * scale;

        // now comes online softmax first i update the running max
        float m_new = fmaxf(m, s_t);
        // correction factor alpha= exp(m_old-m_new)
        // if s_t <= m : m_new= m -> alpha = 1.0 (no rescaling needed)
        // if s_t > m : m_new=s_t -> aplha < 1 (previous term shrink)
        float alpha = __expf(m - m_new);

        // new position unnormalised weight
        float beta = __expf(s_t - m_new);

        // update denominator
        float l_new = l * alpha + beta;

// output update
#pragma unroll

        for (int e = 0; e < ELEMS_PER_THREAD; ++e)
        {
            int col = lane + e * 32;
            if (col < d)
            {
                o_reg[e] = o_reg[e] * alpha + beta * v_t[col];
            }
        }

        // commiting the updated state
        m = m_new;
        l = l_new;
    }
    // final normlize and write output to hbm

#pragma unroll
    for (int e = 0; e < ELEMS_PER_THREAD; ++e)
    {
        int col = lane + e * 32;
        if (col < d)
        {
            o_bh[col] = __fdividef(o_reg[e], l);
        }
    }
}

// host launchers
void launch_append_kv(
    const float *d_new_k,
    const float *d_new_v,
    KVCache &cache,
    int layer,
    cudaStream_t stream)
{
    int batch = cache.batch();
    int H = cache.num_heads();
    int S_max = cache.max_seq_len();
    int d = cache.head_dim();
    int seq_pos = cache.seq_pos();

    // one thread per head dim column and one block per (batch,head) pair
    dim3 block(d, 1);
    dim3 grid(batch * H, 1);

    append_kv_kernel<<<grid, block, 0, stream>>>(
        d_new_k, d_new_v, cache.get_k_layer(layer),
        cache.get_v_layer(layer),
        S_max, d, seq_pos);

    CUDA_CHECK(cudaGetLastError());
}

// basically decode attention is a single new query token attenting over KV cache[0,seq_pos]
// and it must be called after launch_append_kv so it is in cache before attention reads them

void launch_decode_attention(
    const float *d_q,
    KVCache &cache,
    int layer,
    float *d_o,
    cudaStream_t stream)
{
    int batch = cache.batch();
    int H = cache.num_heads();
    int S_max = cache.max_seq_len();
    int d = cache.head_dim();
    int seq_len = cache.seq_pos() + 1; // to include just appended token

    if (d != DECODE_HEAD_DIM)
    {
        throw std::invalid_argument(
            "launch_decode_attention: d=" + std::to_string(d) + "must equal DECODE_HEAD_DIM=" + std::to_string(DECODE_HEAD_DIM) + ". recompile with #define decode_head_dim " + std::to_string(d) + " please :)");
    }
    float scale = 1.0f / sqrtf(static_cast<float>(d));

    // one warp per (batch,head) pair
    dim3 block(32, 1);
    dim3 grid(batch * H, 1);

    decode_attention_kernel<<<grid, block, 0, stream>>>(
        d_q,
        cache.get_k_layer(layer),
        cache.get_v_layer(layer),
        d_o,
        S_max, seq_len, d, scale);
}