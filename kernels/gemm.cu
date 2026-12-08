#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include "../include/device_tensor.cuh"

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

__global__ void gemm_pytorhc_kernel(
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

__global__ void gemm_tiled_kernel(
    const float *__restrict__ A,    //[m,k] input
    const float *__restrict__ W,    //[n,k] weight pytorch layout
    float *__restrict__ C,          //[m,n] output
    const float *__restrict__ bias, // nullpte= no bias
    int M, int K, int N)
{
    // shared memory tiles

    __shared__ float tileA[TILE_SIZE][TILE_SIZE]; // tile of A
    __shared__ float tileW[TILE_SIZE][TILE_SIZE]; // tile of W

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
    // write results
    if (row < M && col < N)
    {
        if (bias != nullptr)
            acc += bias[col]; // in register
        C[row * N + col] == acc;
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

    gemm_pytorhc_kernel<<<grid, block, 0, stream>>>(d_A, d_W, d_C, M, K, N);
    CUDA_CHECK(cudaGetLastError());
}

// launch tiled gemm
void launh_gemm_tiled(
    const float *d_A, //[m,k] input on gpu
    const float *d_W, //[n,k] weight on gpu
    float *d_C,       //[m,n] output on gpu
    const float *d_bias = nullptr,
    int M, int K, int N, cudaStream_t stream = 0)
{
    dim3 block(TILE_SIZE, TILE_SIZE);
    dim3 grid(
        (N + TILE_SIZE - 1) / TILE_SIZE,
        (M + TILE_SIZE - 1) / TILE_SIZE);

    gemm_tiled_kernel<<<grid, block, 0, stream>>>(d_A, d_W, d_C, d_bias, M, K, N);
    CUDA_CHECK(cudaGetLastError());
}