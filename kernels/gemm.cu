#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include "../include/device_tensor.cuh"

#include "../include/activations.cuh"
#include <mma.h>
using namespace nvcuda;
// here i will be writing three types of matrix multiplication kernels

// first one is naive
// C[M,N]=A[M,K] X B[K,N]
// each thread compute one element of C
// thread (row,col) computes C[row,col]=sum_k A[row,k]* B[k,col]

__global__ void gemm_naive_kernel(

    const float *__restrict__ A, //[m,k] row major
    const float *__restrict__ B, //[k,n] row major
    float *__restrict__ C,       //[m,n] row major output
    int M, int K, int N)
{
    // compute this thred's (row,col) in output matrix C
    // blockIdx.y which is row block (0.....ciel(M/16)-1)
    // threadIdx.y is one row within block (0....15)
    // global row in [0,m)
    // blockIdx.x is a column block (0....ciel(N/16)-1)
    // and similarly threadIdx.x is one column within that column block (0...15)
    // global col in [0,n)

    int row = blockIdx.y * blockDim.y + threadIdx.y; // [0,M)
    int col = blockIdx.x * blockDim.x + threadIdx.x; // [0,N)

    // bounds check (grid maybe larger than M*N)
    if (row >= M || col >= N)
        return;

    // dot product over k-dimensions
    // c[row,col] = sum_(K=0 to k-1) A[row,k] * B[k,col]
    // flat index
    // A[row,k] = A[row * K+k] consecutve in k(good)
    // B[k,col] = B[k*N+col] stride N in k (bad for cache)

    float acc = 0.0f;
    for (int k = 0; k < K; ++k)
    {
        acc += A[row * K + k] * // A: walk down row (consecutive yes)
               B[k * N + col];  // B: walk down column(stride N no)
    }
    // write result
    C[row * N + col] = acc;
}

//  here is pytorch layout (W stored as trasposed [N,K])
// C[M,N]=A[M,K]*W^T where W is [N,K] in memory
// this matches the nn.Linear: Y=X@W.T
// W[col,k]=W[col*K+k] consecutive in k much better

__global__ void gemm_pytorch_kernel(
    const float *__restrict__ A, //[m,k] input
    const float *__restrict__ W, //[n,k] weight pytorch layout
    float *__restrict__ C,       //[m,n] output
    int M, int K, int N)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y; // [0,M)
    int col = blockIdx.x * blockDim.x + threadIdx.x; // [0,N)
    // bounds check (grid maybe larger than M*N)
    if (row >= M || col >= N)
        return;
    // dot product and now both A and W walk consecutive memory in k
    // A[row,k]=A[row*K+k] consecutive
    // W[col,k]=W[col*K+k] is also consecutive as w[n,k]
    // this is why pytorch stored weights are transposed
    // better memory access pattern for weight matrix
    float acc = 0.0f;
    for (int k = 0; k < K; ++k)
    {
        acc += A[row * K + k] * // A: walk down row (consecutive yes)
               W[col * K + k];  // W: walk down column(consecutive yes)
    }
    // write result
    C[row * N + col] = acc;
}

// tiled shared memory
// uses 16*16 shared memory tiles to reduce global memory reads
// each tile is loaded ONCE into shared memory and reused 16 times
#define TILE_SIZE 16

template <Activation ACT = Activation::NONE>
__global__ void gemm_tiled_kernel(
    const float *__restrict__ A,    //[m,k] input
    const float *__restrict__ W,    //[n,k] weight pytorch layout
    float *__restrict__ C,          //[m,n] output
    const float *__restrict__ bias, // nullpte= no bias
    int M, int K, int N)
{
    // shared memory tiles

    __shared__ float tileA[TILE_SIZE][TILE_SIZE];     // tile of A
    __shared__ float tileW[TILE_SIZE][TILE_SIZE + 1]; // tile of W and this +1 for banked conflict free

    int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    int col = blockIdx.x * TILE_SIZE + threadIdx.x;

    float acc = 0.0f;

    // loop over tiles in k dimensions
    int num_tiles = (K + TILE_SIZE - 1) / TILE_SIZE;

    for (int t = 0; t < num_tiles; ++t)
    {
        // load tile of A into shared memory
        // each thread loads one element
        int a_col = t * TILE_SIZE + threadIdx.x;
        tileA[threadIdx.y][threadIdx.x] = (row < M && a_col < K) ? A[row * K + a_col] : 0.0f;

        // load tiles of w in shared memory
        // w is [N,K]:w[col,k]=w[col*K+k]
        int w_row = blockIdx.x * TILE_SIZE + threadIdx.y; //  k index[0,K)
        int w_col = t * TILE_SIZE + threadIdx.x;          // k index[0,K)
        tileW[threadIdx.x][threadIdx.y] = (w_row < N && w_col < K) ? W[w_row * K + w_col] : 0.0f;

        // sync: all threads must finish loading before computing
        __syncthreads();

// compute partial dot product from this tile
#pragma unroll
        for (int k = 0; k < TILE_SIZE; ++k)
        {
            acc += tileA[threadIdx.y][k] * tileW[k][threadIdx.x];
        }
        // sync: all threads done computing beforeloading next tile
        __syncthreads();
    }

    // fused epilogue (all inregisters, zero extra hbm reads)
    // write results
    if (row < M && col < N)
    {
        // bias add and pointer check is compile time optimizable
        // and bias will be passed as null pointer for no bias layers say attention projections
        if (bias != nullptr)
        {                                          // acc += bias[col]; // in register
            acc = __fmaf_rn(1.0f, bias[col], acc); // basically acc+=bias[col]
        }
        // second comes activations - and with this no  runtime branching no warp divergence and no extra instructions
        if constexpr (ACT == Activation::GELU)
        {
            acc = gelu_forward(acc);
        }
        else if constexpr (ACT == Activation::SILU)
        {
            acc = silu_forward(acc);
        }
        // and if activation::none then nothing is added and compiler generates identical ptx
        // just like original kernel

        // here comes single write to hbm, and this is the only time acc touches memory
        C[row * N + col] = acc;
    }
}

// wmma kernel
// C[M,N]=A[M,K]*W^T
// launch config will be  dim3(32,1) thus exactly one warp per block
// dim3 gird(m/16,n/16)
// wmma tile size (16*16*16)
// matrix_a frag is 16 R* 16 C of A (row_major,__half)
// matrix_b frag is 16 R* 16 C of W (col_major,__half)
// W is row major in memory
// but wmma sees it as column major
// acc frag 16*16 float
// and if you may be curious why column major for W?
// in standard gemm C=A*B where B[K,N] is row major
// pytorch layout: W[N,K] row major=[K,N] column major
// so declaring b_frag as col major tells hardware that strides in between columns is 1 (consecutive in memory)
// and this matches W[N,K] row major perfectly
#define WMMA_M 16
#define WMMA_N 16
#define WMMA_K 16

// this is a templated tensor core gemm with fused epilogue
// template param act controls the epilogue at compile time
// and i have two epilogue strategies depending on if bias is present
// if no bias(bias==nullptr)
// apply activation directly to acc_frag.x[i] in registers
// and before store_matrx_sync there is a single hbm write with zero extra traffic
// with bias
// store_matrix_sync first(hbm write)
// then fuse bias+activation in post store loop
// read c > add bias > apply activation > write c
// and bias vector is tiny (n floats) so it stays in L2 cache permanently
template <Activation ACT = Activation::NONE>
__global__ void gemm_wmma_kernel(
    const __half *__restrict__ A,   //[m,k] row major fp16
    const __half *__restrict__ W,   //[n,k] row major fp16 pytorch layout
    float *__restrict__ C,          //[m,n] row major fp32 output
    const float *__restrict__ bias, // [N] fp32 or nullptr
    int M, int K, int N)
{
    // tiles coordinates for this warp
    int tile_row = blockIdx.y * WMMA_M;
    int tile_col = blockIdx.x * WMMA_N;

    // declare fragments
    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, __half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, __half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> acc_frag;

    wmma::fill_fragment(acc_frag, 0.0f);

    // k loop -> accumulate tiles
    for (int k = 0; k < K; k += WMMA_K)
    {
        const __half *a_tile_ptr = A + tile_row * K + k;
        const __half *w_tile_ptr = W + tile_row * K + k;

        wmma::load_matrix_sync(a_frag, a_tile_ptr, K);
        wmma::load_matrix_sync(b_frag, w_tile_ptr, K);
        wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
    }

    // epilogue
    // acc_frag.x[] is an array of floats distributed across 32 warp lanes
    // acc_frag.num_elements is the count per thread (typically 8 for 16 x 16)
    // the hardware defined mapping from index i -> (row,col) is opaque
    // but for elementwise function we dont need to know it
    // gelu(acc_frag.x[i]) is correct regardless of which output element
    // acc_frag.x[i] represents, because gelu only depends on the Value
    // and this gives two clean paths

    if (bias == nullptr)
    {
        // no bias , fuse activation before store
        // acc_frag.x[i] is still in register and never touched the hbm after mma
        // apply activation in place on the register array
        // then store_matrix_sync writes the  activated value in one hbm write
        // hbm traffic: 0 reads + 1 write = 1 * M * N floats (which is optimal)
        // with constexpr compiler eliminates dead branches at compile time
        // The none specialisation compiles to zero extra instruction here
        if constexpr (ACT == Activation::GELU)
        {
// iterate over this thread slice of 16*16 acccumulator
// num_elements is compile time constant (8 for standard 16*16)
// the pragma unroll tell the compiler to fully unroll this loop
// since num_elements is known at compile time -> 8 inline gelu calls will happen
#pragma unroll
            for (int i = 0; i < acc_frag.num_elements; ++i)
            {
                acc_frag.x[i] = gelu_forward(acc_frag.x[i]);
            }
        }
        else if constexpr (ACT == Activation::SILU)
        {
#pragma unroll
            for (int i = 0; i < acc_frag.num_elements; ++i)
            {
                acc_frag.x[i] = silu_forward(acc_frag.x[i]);
            }
        }
        // activation::none, loop body is empty and compiler generate nothing
        // activated values goes directly from registers to hbm
        float *c_tile_ptr = C + tile_row * N + tile_col;
        wmma::store_matrix_sync(c_tile_ptr, acc_frag, N, wmma::mem_row_major);
    }
    else
    {
        // with bias store first , then fuse bias +activation
        // we must store first because we need to know (row,col) to index bias[col]
        // the opaque fragment mapping prevents us from knowing which column each acc_frag.x[i] belongs to
        // after store, we do a read modify write in the post store loop
        // there we do know (row,col) from threadidx.x arithmetic
        // hbm traffic-> 1 write(store)+1 read+1 write (bias+act loop) = 3 * tile  traffic, but bias[N] is tiny and l2 cached
        // in practice bias is 512 floats = 2kb for bert -> fits in l1 cache
        // the extra read of C is the only real cost, and it hits l2
        float *c_tile_ptr = C + tile_row * N + tile_col;
        wmma::store_matrix_sync(c_tile_ptr, acc_frag, N, wmma::mem_row_major);

        // post-store loop: 32 thread cover 16*16 = 256 element tile
        // thread layout: threadidx.x in [0,31]
        // threadidx.x%16-> local column in [0,15]
        // threadidx.x/16->0 or 1-> base row offset
        // each thread handles 8 elements across 8 rows
        // loop steps by 2 rows because 32 threads/16 cols = 2 row group
        // row_offset=0,2,4,6,8,10,12,14 -> covers all 16 rows

        int local_col = threadIdx.x % 16;
        int local_row_base = threadIdx.x / 16; // 0 or 1
        int global_col = tile_col + local_col;

        // cache bias value for this thread column- loaded once , reused 8x
        // since all threads in a warp access 16 consecutive bias elements
        // this is a perfectly coalesced 64 byte load (16 float * 4 bytes)
        float bias_val = (global_col < N) ? bias[global_col] : 0.0f;
#pragma unroll

        for (int row_offset = 0; row_offset < WMMA_M; row_offset += 2)
        {
            int local_row = local_row_base + row_offset;
            int global_row = tile_row + local_row;

            if (global_row < M && global_col < N)
            {
                // read the stored value (will hit l2 cache)
                float val = C[global_row * N + global_col];
                // fuse: bias add+activation in registers
                val += bias_val;

                if constexpr (ACT == Activation::GELU)
                {
                    val = gelu_forward(val);
                }
                else if constexpr (ACT == Activation::SILU)
                {
                    val = silu_forward(val);
                }
                C[global_row * N + global_col] = val;
            }
        }
    }
}

// host side launcher functions
// a clean interface that hides cuda grid/block math
// i have kept only to launch pytorch layout or tiled GEMM not naive

void launch_gemm_pytorch(
    const float *d_A, //[m,k] input on gpu
    const float *d_W, //[n,k] weight on gpu
    float *d_C,       //[m,n] output on gpu
    int M, int K, int N, cudaStream_t stream = 0)
{
    dim3 block(16, 16);
    dim3 grid(
        (N + block.x - 1) / block.x,
        (M + block.y - 1) / block.y);

    gemm_pytorch_kernel<<<grid, block, 0, stream>>>(d_A, d_W, d_C, M, K, N);
    CUDA_CHECK(cudaGetLastError());
}

// launch tiled gemm
void launch_gemm_tiled(
    const float *d_A, //[m,k] input on gpu
    const float *d_W, //[n,k] weight on gpu
    float *d_C,       //[m,n] output on gpu
    int M, int K, int N,
    const float *d_bias,
    Activation act,
    cudaStream_t stream)
{
    dim3 block(TILE_SIZE, TILE_SIZE);
    dim3 grid(
        (N + TILE_SIZE - 1) / TILE_SIZE,
        (M + TILE_SIZE - 1) / TILE_SIZE);

    switch (act)
    {
    case Activation::NONE:
        gemm_tiled_kernel<Activation::NONE><<<grid, block, 0, stream>>>(d_A, d_W, d_C, d_bias, M, K, N);
        break;
    case Activation::GELU:
        gemm_tiled_kernel<Activation::GELU><<<grid, block, 0, stream>>>(d_A, d_W, d_C, d_bias, M, K, N);
        break;
    case Activation::SILU:
        gemm_tiled_kernel<Activation::SILU><<<grid, block, 0, stream>>>(d_A, d_W, d_C, d_bias, M, K, N);
        break;
    }
    CUDA_CHECK(cudaGetLastError());
}

// launch wmma gemm
void launch_gemm_wmma(
    const __half *d_A,
    const __half *d_W,
    float *d_C,
    int M, int K, int N,
    Activation act,
    const float *d_bias = nullptr,
    cudaStream_t stream = 0)
{
    if (M % WMMA_M != 0 || N % WMMA_N != 0 || K % WMMA_K != 0)
    {
        throw std::invalid_argument(
            "launch_gemm_wmma: M=" + std::to_string(M) +
            " N=" + std::to_string(N) +
            " K=" + std::to_string(K) +
            " must all be  multiples of 16.");
    }
    dim3 block(32, 1);
    dim3 grid(N / WMMA_N, M / WMMA_M);

    switch (act)
    {
    case Activation::NONE:
        gemm_wmma_kernel<Activation::NONE>
            <<<grid, block, 0, stream>>>(d_A, d_W, d_C, d_bias, M, K, N);
        break;
    case Activation::GELU:
        gemm_wmma_kernel<Activation::GELU>
            <<<grid, block, 0, stream>>>(d_A, d_W, d_C, d_bias, M, K, N);
        break;
    case Activation::SILU:
        gemm_wmma_kernel<Activation::SILU>
            <<<grid, block, 0, stream>>>(d_A, d_W, d_C, d_bias, M, K, N);
        break;
    }
    CUDA_CHECK(cudaGetLastError());
}