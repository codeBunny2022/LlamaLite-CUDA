#include "../include/paged_kv_cache.cuh"
#include <cuda_runtime.h>
#include <float.h>
#include <cassert>

// it will write one new k and v token for each (batch,head) into paged pool
__global__ void paged_append_kv_kernel(
    float *__restrict__ k_pool, // layer slab: [num blocks,H,block_size,d]
    float *__restrict__ v_pool,
    const float *__restrict__ k_new, // [batch,H,d]
    const float *__restrict__ v_new,
    const int *__restrict__ block_tables,
    const int *__restrict__ seq_lens,
    int H, int d, int max_blocks_per_seq)
{
    int b = blockIdx.x;
    int h = blockIdx.y;
    int col = threadIdx.x;

    if (col >= d)
        return;

    // now where in the sequence does this token land
    int seq_pos = seq_lens[b]; // position being written
    int logical_block = seq_pos >> 4;
    int block_offset = seq_pos & (BLOCK_SIZE - 1);

    int phys_block = block_tables[b * max_blocks_per_seq + logical_block];

    assert(phys_block > 0 && "paged append kv: null sentient block 0 assigned, allocate slot for next kernel not called before kernel!");

    // physical index in pool
    size_t phys_idx = static_cast<size_t>(phys_block) * (H * BLOCK_SIZE * d) + static_cast<size_t>(h) * (BLOCK_SIZE * d) + static_cast<size_t>(block_offset) * d + col;

    // source index in k_new/v_new
    size_t src_idx = static_cast<size_t>(b) * (H * d) + static_cast<size_t>(h) * d + col;

    k_pool[phys_idx] = k_new[src_idx];
    v_pool[phys_idx] = v_new[src_idx];
}

// second kernel is paged_decode_attention_kernel
// this will compute MHA decode attention for one new query token over all past K/V;
// here my online softmax steps are 100% identical to static decode kernel

__global__ void paged_decode_attention_kernel(
    float *__restrict__ out,
    const float *__restrict__ q,
    const float *__restrict__ k_pool,
    const float *__restrict__ v_pool,
    const int *__restrict__ block_tables,
    const int *__restrict__ seq_lens,
    int H, int d, int max_blocks_per_seq, float scale)
{
    int bh = blockIdx.x;
    int b = bh / H;
    int h = bh % H;
    int col = threadIdx.x;
    // because step_seq() has not fired yet so i append already wrote token
    int seq_len = seq_lens[b] + 1;
    // now i load query into register
    size_t q_idx = static_cast<size_t>(b) * (H * d) + static_cast<size_t>(h) * d + col;
    float q_reg = (col < d) ? q[q_idx] : 0.f;
    float acc_reg = 0.f; // weighted-v accumulator (registers,not smem)

    // shared mem, only dot product scratch
    extern __shared__ float dot_s[]; //[d]
    // online softmax state (registers)
    float m = -FLT_MAX; // running max
    float l = 0.f;      // running sum of exp(score-m)

    // main loop
    for (int t = 0; t < seq_len; ++t)
    {
        // address translation
        int logical_block = t >> 4;
        int block_offset = t & (BLOCK_SIZE - 1);
        int phys_block = block_tables[b * max_blocks_per_seq + logical_block];

        // pool base for this
        size_t pool_base = static_cast<size_t>(phys_block) * (H * BLOCK_SIZE * d) + static_cast<size_t>(h) * (BLOCK_SIZE * d) + static_cast<size_t>(block_offset) * d;

        const float *k_t = k_pool + pool_base;
        const float *v_t = v_pool + pool_base;

        dot_s[col] = (col < d) ? q_reg * k_t[col] : 0.f;
        __syncthreads();

        // parallel tree reduction
        for (int stride = d >> 1; stride >= 1; stride >>= 1)
        {
            if (col < stride)
            {
                dot_s[col] += dot_s[col + stride];
            }
            __syncthreads();
        }
        float score = dot_s[0] * scale;
        __syncthreads();

        // online softmax update
        float m_new = fmaxf(m, score);
        float exp_score = __expf(score - m_new);
        float rescale = __expf(m - m_new); // shrink old accumulator

        acc_reg = acc_reg * rescale + exp_score * v_t[col];

        l = l * rescale + exp_score;
        m = m_new;
        // no sync thread is needed here as acc_reg and l are per thread registers
    }

    // normalise and write output
    if (col < d)
    {
        size_t out_idx = static_cast<size_t>(b) * (H * d) + static_cast<size_t>(h) * d + col;
        out[out_idx] = acc_reg / l;
    }
}

// host launchers
void launch_paged_append_kv(
    float *k_pool, float *v_pool,
    const float *k_new, const float *v_new,
    const int *d_block_tables,
    const int *d_seq_lens,
    int batch, int H, int d, int max_blocks_per_seq,
    cudaStream_t stream)
{
    dim3 grid(batch, H);
    dim3 block(d);
    paged_append_kv_kernel<<<grid, block, 0, stream>>>(
        k_pool, v_pool, k_new, v_new, d_block_tables, d_seq_lens, H, d, max_blocks_per_seq);
    CUDA_CHECK(cudaGetLastError());
}

void launch_paged_decode_attention(
    float *d_out,
    const float *q,
    const float *k_pool,
    const float *v_pool,
    const int *d_block_tables,
    const int *d_seq_lens,
    int batch, int H, int d, int max_blocks_per_seq, int num_blocks,
    cudaStream_t stream)
{
    float scale = 1.f / sqrtf(static_cast<float>(d));

    int grid_dim = batch * H;
    int block_dim = d;
    size_t smem_bytes = static_cast<size_t>(d) * sizeof(float);

    paged_decode_attention_kernel<<<grid_dim, block_dim, smem_bytes, stream>>>(
        d_out, q, k_pool, v_pool, d_block_tables, d_seq_lens, H, d, max_blocks_per_seq, scale);
    // here i catch any async kernel error immediately
    CUDA_CHECK(cudaGetLastError());
}