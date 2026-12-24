// algo will gi as follows
// for each query tile (Br rows of Q), i will load Q tile into shared mem for once and it will stay there for entire KV loop
// for each KV tile Bc rows of K and V, load K ,V tiles into shared memory and cooperatively compute scores s_S[Br][Bc]= Qtile @ Ktile^T /sqrt(d)
// then apply online softmax rescaling to running state (m,l,o)in registers and write final normalised outputO[row,d_col]=o/1 to hbm once

// grid will be (batch*H,ceil(S/Br)) - blockidx.x is head and blockidx.y = query tile
// block will be (headdim,1) - threadidx.x = head dim column owned

// as to speak of memory profile, the shared mmeory per block will be
// sQ:[br][headdim] this is query tile (loaded once reused tc times)
// sK:[bc][headdim] this is key tile (reloaded each kv iteration)
// sV:[bc][headdim] this is value tile (this too reloaded each kv iteration)
// sS:[br][bc] this is score tile (cooperatively filled, read by all)

#include <cuda_runtime.h>
#include <float.h>
#include <stdexcept>
#include <string>
#include "../include/device_tensor.cuh"
#include "../include/norm.cuh" // i will need this for warp reduce sum

// the tile size constants
// Br = query tile height (rows of Q processed per block)
// Bc = key/value tile width (these are rows of KV streamed per iteration)
// HEAD_DIM = head_dimension d= D/H

#define Br 16
#define Bc 16
#define HEAD_DIM 64 // used in bert tiny and bert base

// i have a template parameter IS_CAUSAL
// false -> bidirectional attention
// true -> causal/autoregressive attention, query look into past and present not future inside keys
// and resolved at compile time with zero branching overhead
// two separate SASS kernels will be generated one per specialisation

template <bool IS_CAUSAL = false>
__global__ void flash_attention_kernel(
    const float *__restrict__ Q, // [batch,H,S,d] - caller passes base ptr
    const float *__restrict__ K, // [batch,H,S,d]
    const float *__restrict__ V, // [batch,H,S,d]
    float *__restrict__ O,       // [batch,H,S,d]
    int S,                       // sequeance length
    float scale                  // 1/sqrt(d) percomputed by launcher
)
{
    // i advance all four pointers by blockidx.x*S*HEAD_DIM elements where blockidx.x spans on [0,batch*H)
    // each value selects one head's contigious [S,HEAD_DIM] slice in the falttened [batch*H,S,HEAD_DIM] layout

    size_t head_offset = static_cast<size_t>(blockIdx.x) * S * HEAD_DIM; // here size_t will prevent overflow for large models
    Q += head_offset;                                                    // now points this block's head slice of Q
    K += head_offset;                                                    // now points this block's head slice of K
    V += head_offset;                                                    // now points this block's head slice of V
    O += head_offset;                                                    // now points this block's head slice of O

    // shared memory
    __shared__ float s_Q[Br][HEAD_DIM]; // 4kb
    __shared__ float s_K[Bc][HEAD_DIM]; // 4kb
    __shared__ float s_V[Bc][HEAD_DIM]; // 4kb
    __shared__ float s_S[Br][Bc];       // 1kb

    // indexing
    // blockidx.y -> tells which query tile: rows[q_start,q_start+Br) of Q and O
    // threadidx.x -> which head-dim column this thread owns throughout [0,d)
    //                this thread reads Q[*,d_col],K[*,d_col],V[*,d_col]
    //                and writes O[*,d_col]

    int q_start = blockIdx.y * Br; // first query row this block owns
    int d_col = threadIdx.x;       // head-dim column owned by this thread

    // register state for online softmax accumulators
    // for each query row i that spans on [0,Br) in this block's tile, i maintain
    // m[i]: running max for all scores seen so far and initialised with -FLT_MAX so that any real value updates it
    // l[i]: running softmax denominator sum of exp(s-m) for query row i initialised to 0 (empty sum)
    // o[i]: running unnormalised output for query row i, column d_col
    // = sum over exp(s_it -m[i])*V[t,d_col] and is initialised to 0
    // after all Tc KV tiles, the true softmax output is o[i]/l[i]
    // registers count: Br floats * 3 arrays = 48 floats per thread
    // well within 255 register limit per thread on sm_80+

    float m[Br];
    float l[Br];
    float o[Br];

#pragma unroll
    for (int i = 0; i < Br; i++)
    {
        m[i] = -FLT_MAX;
        l[i] = 0.0f;
        o[i] = 0.0f;
    }

    // now i load query tile in shared memory
    // each thread loads Br elements: one per query row, its own d_col column
    // access pattern: Q[(q_start+i)*HEAD_DIM+d_col]
    // padding with 0.0f for out of bounds rows ensure dot product involving those rows produce 0, which is harmless(those rows are never written)

#pragma unroll
    for (int i = 0; i < Br; ++i)
    {
        int row = q_start + i;
        s_Q[i][d_col] = (row < S) ? Q[row * HEAD_DIM + d_col] : 0.0f;
    }
    __syncthreads(); // s_Q must be fully populated before other threads read it

    // outer loop will stream K and V tiles through shared memory
    // Tc iterations each processing Bc rows of K and V
    // and hbm reads per iteration are 2*Bc*HEAD_DIM floats (K tile + V tile)
    // the S*S score is never written to hbm rather it lives in s_S (SRAM) and is dicarded after each iteration, this is the core flash attention thus reducing the HBM traffic

    int Tc = (S + Bc - 1) / Bc;

    for (int j = 0; j < Tc; ++j)
    {
        int kv_start = j * Bc; // first KV row in this tile

        // Note here: in causal attention, query row i can only attend to key positions t where (kv_start+t)<=(q_start+i)
        // if entire KV tile starts after the last query row in this block then kv_start > q_start +Br-1 and every score in this tile would be masked to -FLT_MAX
        // softmax weights are all 0 so o,l,m are unchanged
        // skipping the tile entirely will save 2*Bc * HEAD_DIM (hbm reads for KV tiles loads), Br*Bc*HEAD_DIM(fma for score computation)
        // and Br*Bc exponential evaluations (for softmax updates)

        // the overall result will be for each sequence of S tokens the first query tile (q_start=0) will skip all but 1 tile and last query tile will skip none
        // avg work per block will be approx half of bidirectional so 2 times speedup for causal attention at same sequence length

        if constexpr (IS_CAUSAL)
        {
            if (kv_start > q_start + Br - 1)
            {
                continue; // entire tile is future thus skip loading KV
            }
        }

        // load kv tiles in shared mem
        // padding with 0.0f for out-of-bounds rows
        // s_K padding -> dot products with those rows = 0 -> score =0
        // s_V padding -> those rows contribute 0 to the output sum
        // combined with -FLT_MAX masking in s_S -> exp(-FLT_MAX) = 0 weight

#pragma unroll
        for (int t = 0; t < Bc; ++t)
        {
            int kv_row = kv_start + t;
            s_K[t][d_col] = (kv_row < S) ? K[kv_row * HEAD_DIM + d_col] : 0.0f;
            s_V[t][d_col] = (kv_row < S) ? V[kv_row * HEAD_DIM + d_col] : 0.0f;
        }
        __syncthreads(); // s_K and s_V must be ready before score computation

// cooperative score computation
#pragma unroll
        for (int idx = d_col; idx < Br * Bc; idx += HEAD_DIM)
        {
            int i = idx / Bc; // query row in [0,Br)
            int t = idx % Bc; // key col in [0,Bc)

#pragma unroll
            for (int k = 0; k < HEAD_DIM; ++k)
            {
                dot += s_Q[i][k] * s_K[t][k];
            }

            // per cell causal masking
            // global_q = q_start +i: absolute position of this query token
            // global_k = kv_start + t: absolute position of this key token
            bool out_of_bounds = (kv_start + t > S);

            bool masked;
            if constexpr (IS_CAUSAL)
            {
                bool is_future = ((kv_start + t) > (q_start + i));
                masked = out_of_bounds || is_future;
            }
            else
            {
                masked = out_of_bounds;
            }
            s_S[i][t] = masked ? -FLT_MAX : (dot * scale);
        }
        __syncthreads();

// online softmax update
#pragma unroll
        for (int i = 0; i < Br; ++i)
        {
            if (q_start + i >= S)
                continue; // skip out-of-bounds query row

            float m_tile = -FLT_MAX;
#pragma unroll
            for (int t = 0; t < Bc; ++t)
            {
                m_tile = fmax(m_tile, s_S[i][t]);
            }

            if (m_tile == -FLT_MAX)
                continue;

            // compute correction factor alpha

            float m_new = fmaxf(m[i], m_tile);
            float alpha = __expf(m[i] - m_new);

            // compute tile exponentials and tile sum
            float l_tile = 0.0f;
            float beta[Bc];
#pragma unroll
            for (int t = 0; t < Bc; ++t)
            {
                beta[t] = __expf(s_S[i][t] - m_new);
                l_tile += beta[t];
            }

            // update running denominator
            float l_new = l[i] * alpha + l_tile;

            // update running output vector
            float o_new = o[i] * alpha;
#pragma unroll
            for (int t = 0; t < Bc; ++t)
            {
                o_new += beta[t] * s_V[t][d_col];
            }

            // commit updated state to registers
            m[i] = m_new;
            l[i] = l_new;
            o[i] = o_new;
        }
        __syncthreads(); // now done with s_K,s_V,s_S and safe to overwrite next iter
    }
// final normalisation and writing output to hbm
#pragma unroll
    for (int i = 0; i < Br; ++i)
    {
        int row = q_start + i;
        if (row < S)
        {
            O[row * HEAD_DIM + d_col] = __fdividef(o[i], l[i]);
        }
    }
}

void launch_flash_attention(
    const float *d_Q,
    const float *d_K,
    const float *d_V,
    float *d_O,
    int batch,
    int H,
    int S,
    int d,
    bool is_causal,
    cudaStream_t stream)
{
    if (d != HEAD_DIM)
    {
        throw std::invalid_argument(
            "launch flash attention: d=" + std::to_string(d) +
            "must equal HEAD_DIM=" + std::to_string(HEAD_DIM) +
            ". recompile with #define HEAD_DIM " + std::to_string(d) +
            "for this model.");
    }
    float scale = 1.0f / sqrtf((float)d);

    dim3 block(HEAD_DIM, 1);
    dim3 grid(batch * H, (S + Br - 1) / Br);

    if (is_causal)
    {
        flash_attention_kernel<true><<<grid, block, 0, stream>>>(d_Q, d_K, d_V, d_O, S, scale);
    }
    else
    {
        flash_attention_kernel<false><<<grid, block, 0, stream>>>(d_Q, d_K, d_V, d_O, S, scale);
    }
    CUDA_CHECK(cudaGetLastError());
}