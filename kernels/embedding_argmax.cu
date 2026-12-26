// these are two kernels for embedding lookup and vocabulary argmax
// 1. embedding lookup kernel: looks up word + position + token type embeddings and sums them and then apply layernorm and write result in d_hidden[batch,D]
// 2. argmax kernel: find argmax over d logits[batch,vocab] for each batch item, uses warp shuffle reduction to find max in O(log vocab) steps, writes winning token index to d_argmax [batch]

#include <cuda_runtime.h>
#include <float.h>
#include "../include/device_tensor.cuh"
#include "../include/norm.cuh"

// embedding lookup kernel
// hidden[b,d_col]=word_embed[token_id,d_col]+pos_embed[seq_pos,d_col]+token_type_embed[0,d_col]

__global__ void embedding_lookup_kernel(
    const float *__restrict__ word_embed,
    const float *__restrict__ pos_embed,
    const float *__restrict__ token_type_embed,
    float *__restrict__ hidden,
    int token_id,
    int seq_pos,
    int D)
{
    int b = blockIdx.x;
    int d_col = threadIdx.x;
    if (d_col >= D)
        return;
    float w = word_embed[token_id * D + d_col];
    float p = pos_embed[seq_pos * D + d_col];
    float t = token_type_embed[0 * D + d_col];

    hidden[b * D + d_col] = w + p + t;
}

// argmax kernel - greedy token selection
// two level warp shuffle reduction over logits[batch,vocab]
// level1: each thread finds local max over stride-ARGMAX_BLOCK chunk
// level2: warp_reduce_max_idx reduces 32 lanes to 1 per warp
// level3: warp 0 reduces ARGMAX_WARPS per-warp results via shared memory

#define ARGMAX_BLOCK 256
#define ARGMAX_WARPS (ARGMAX_BLOCK / 32)
__device__ __forceinline__ float warp_reduce_max_idx(float val, int &idx)
{
#pragma unroll
    for (int offset = 16; offset > 0; offset >> 1)
    {
        float other_val = __shfl_xor_sync(0xffffffff, val, offset);
        float other_idx = __shfl_xor_sync(0xffffffff, idx, offset);
        if (other_val > val)
        {
            val = other_val;
            idx = other_idx;
        }
    }
    return val;
}

__global__ void argmax_kernel(
    const float *__restrict__ logits,
    int *__restrict__ out_idx,
    int vocab)
{
    __shared__ float smem_val[ARGMAX_WARPS];
    __shared__ int smem_idx[ARGMAX_WARPS];

    int b = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid % 32;
    int warp_id = tid / 32;

    const float *logits_b = logits + b * vocab;

    // level1: thread-local max over stride-ARGMAX_BLOCK vocab chunk
    float local_max = -FLT_MAX;
    int local_idx = 0;
    for (int v = tid; v < vocab; v += ARGMAX_BLOCK)
    {
        float val = logits_b[v];
        if (val > local_max)
        {
            local_max = val;
            local_idx = v;
        }
    }

    // level2 warp reduction
    local_max = warp_reduce_max_idx(local_max, local_idx);

    if (lane == 0)
    {
        smem_val[warp_id] = local_max;
        smem_idx[warp_id] = local_idx;
    }
    __syncthreads();

    // level3 warp 0 reduces across warps
    if (warp_id == 0)
    {
        float val = (lane < ARGMAX_WARPS) ? smem_val[lane] : -FLT_MAX;
        int idx = (lane < ARGMAX_WARPS) ? smem_idx[lane] : 0;
        val = warp_reduce_max_idx(val, idx);
        if (lane == 0)
            out_idx[b] = idx;
    }
}

// launchers
void launch_embedding_lookup(
    const float *d_word_embed,
    const float *d_pos_embed,
    const float *d_token_type_embed,
    float *d_hidden,
    int token_id, int seq_pos,
    int batch, int D,
    cudaStream_t stream)
{
    dim3 block(D, 1);
    dim3 grid(batch, 1);
    embedding_lookup_kernel<<<grid, block, 0, stream>>>(d_word_embed, d_pos_embed, d_token_type_embed, d_hidden, token_id, seq_pos, D);
    CUDA_CHECK(cudaGetLastError());
}

void launch_argmax(
    const float *d_logits,
    int *d_out_idx,
    int batch, int vocab,
    cudaStream_t stream)
{
    dim3 block(ARGMAX_BLOCK, 1);
    dim3 grid(batch, 1);
    argmax_kernel<<<grid, block, 0, stream>>>(d_logits, d_out_idx, vocab);
    CUDA_CHECK(cudaGetLastError());
}