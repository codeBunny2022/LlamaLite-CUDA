// standalone elementwise kernel for cases where fusion is not possible
// residual connections: out = x+sublayer(x)
// standalone activation passes

// here i have used float4 vectorized loads/stores
// each thread process 4 floats per ld/str instr
// this is the minimum granularity that saturates the hbm bandwidth on a100

#include <cuda_runtime.h>
#include "../include/activations.cuh"
#include "../include/device_tensor.cuh"

// the reason i have chosen the float 4 is
// memory transaction granularity on all nvidia gpus = 128 bytes (cache line)
// a warp of 32 threads issues a memory req that get coalsced into 128 byte transactions
// with float -> 4 * 32 = 128 bytes = 1 transaction
// with float4 -> 16 * 32 = 512 bytes = 4 transaction
// although both are fully coalsced float4 is faster
// actually 1 ldg.e.128 instr issues 4x data then ldg.e.32, instruction issue rate is often bottleneck for memory bound kernels on small tensors (the instruction throughput)
// also one float4 register holds 4 values, the compiler can schedule 1 load + 4 computes + 1 store
// vs 4 load + 4 compute +4 stores , fewer instruction slots (basically reduced register pressure)
// fewer, larger loads are easier for hardware prefetcher to pipeline, the L2 cache prefetcher work on 128 byte cache line, a float 4 load fills exactly one cache line per thread (this is called latency hiding)
// the requirement for this is pointer must be 16 byte aligned
// pytorch's cudamalloc always return 256 byte aligned memory
// each thread will process 4 floats
// grid/block: 1d covering n/4 elements where n%4==0
// thread i processes element [4i,4i+1,4i+2,4i+3]

__global__ void gelu_vectorised_kernel(
    const float *__restrict__ input,
    float *__restrict__ output,
    int N)
{
    // global thread index, here each thread handles 4 consecutive floats
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (idx + 3 >= N)
        return; // bounds check on float4 group

    // vectorized load: 1 ldg.e.128 instruction
    // reinterpret cast tells the compiler : "this pointer is 16-byte aligned"
    // load 128 bits in one instruction
    // the hardware issues a single ldg.e.128 (128 bit load) instead of 4 separate ldg.e.32 instructions

    float4 v = reinterpret_cast<const float4 *>(input)[idx / 4];

    // compute 4 gelu activations in registers
    // all 4 values are already in registers from the single load above
    // gelu_forward is __forceincline__ so this compiles to ~20SASS instructions per element, all in registers - zero memory traffic
    v.x = gelu_forward(v.x);
    v.y = gelu_forward(v.y);
    v.z = gelu_forward(v.z);
    v.w = gelu_forward(v.w);

    // vectorised store 1 stg.e.128 instruction
    reinterpret_cast<float4 *>(output)[idx / 4] = v;
}

// vectorised silu kernel (same structure as gelu)

__global__ void silu_vectorised_kernel(
    const float *__restrict__ input,
    float *__restrict__ output,
    int N)
{
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (idx + 3 >= N)
        return;

    float4 v = reinterpret_cast<const float4 *>(input)[idx / 4];
    v.x = silu_forward(v.x);
    v.y = silu_forward(v.y);
    v.z = silu_forward(v.z);
    v.w = silu_forward(v.w);
    reinterpret_cast<float4 *>(output)[idx / 4] = v;
}

// vectorised residual add
// out[i]=x[i]+residual[i]
// used in transformer: output=sublayer(x)+x
// this is most memory-bandwidth-bound operation in the model
// 2 read (x,residual) + 1 write (out)  = 3 * N 4 bytes HBM traffic
// ~2 flops per element (just addition)
// arithmetic intensity = 2/12 = 0.17 flops/byte (approx) pure memory bound
// float4 is critical  here, the compute is so cheap that we need maximum memory bandwidth utilization, float4 gives us 4x more data per instruction

__global__ void residual_add_vectorised_kernel(
    const float *__restrict__ x,
    const float *__restrict__ residual,
    float *__restrict__ out,
    int N)
{
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (idx + 3 >= N)
        return;

    // two 128 bit loads in parallel - hardware can issue both simultaneously
    // since they target different cache lines (different pointers)
    float4 a = reinterpret_cast<const float4 *>(x)[idx / 4];
    float4 b = reinterpret_cast<const float4 *>(residual)[idx / 4];

    // 4 fadd instructions - compiler may use ffma with 1.0 multiplier
    float4 result;
    result.x = a.x + b.x;
    result.y = a.y + b.y;
    result.z = a.z + b.z;
    result.w = a.w + b.w;

    reinterpret_cast<float4 *>(out)[idx / 4] = result;
}

// fused residual add + gelu
// out[i]=gelu(x[i] + residual[i])
// fuses 2 operations into 1 kernel
// unfused: residual_add writes to HBM, gelu reads from HBM -> 5x N traffic
// fused: compute residual + gelu in registers -> 3*N traffic (2R +1W)
// used in bert post-attention residual + MLP input activation

__global__ void residual_add_gelu_vectorised_kernel(
    const float *__restrict__ x,
    const float *__restrict__ residual,
    float *__restrict__ out,
    int N)
{
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (idx + 3 >= N)
        return;

    // two 128 bit loads in parallel - hardware can issue both simultaneously
    // since they target different cache lines (different pointers)
    float4 a = reinterpret_cast<const float4 *>(x)[idx / 4];
    float4 b = reinterpret_cast<const float4 *>(residual)[idx / 4];

    // residual add then gelu- all in registres, zero intermediate HBM writes
    float4 result;
    result.x = gelu_forward(a.x + b.x);
    result.y = gelu_forward(a.y + b.y);
    result.z = gelu_forward(a.z + b.z);
    result.w = gelu_forward(a.w + b.w);

    reinterpret_cast<float4 *>(out)[idx / 4] = result;
}

// host launchers
// block size 256 threads * 4 floats/thread = 1024 float per block
// this gives good occupancy on all gpu architectures (sm70...90)

static constexpr int ACTIVATION_BLOCK = 256; // threads per block

// helper to compute grid size for vectorised (float4) kernels
static inline int vec_grid(int N)
{
    // n/4 elements per thread, activation block threads per block
    return ((N / 4) + ACTIVATION_BLOCK - 1) / ACTIVATION_BLOCK;
}

void launch_gelu(
    const float *d_input,
    float *d_output,
    int N,
    cudaStream_t stream)
{
    if (N % 4 != 0)
    {
        throw std::invalid_argument(
            "launch_gelu N=" + std::to_string(N) +
            " must be divisible by 4 for float4 vectoristaion.");
    }
    gelu_vectorised_kernel<<<vec_grid(N), ACTIVATION_BLOCK, 0, stream>>>(
        d_input, d_output, N);
    CUDA_CHECK(cudaGetLastError());
}

void launch_silu(
    const float *d_input,
    float *d_output,
    int N,
    cudaStream_t stream)
{
    if (N % 4 != 0)
    {
        throw std::invalid_argument(
            "launch_silu N=" + std::to_string(N) +
            " must be divisible by 4 for float4 vectoristaion.");
    }
    silu_vectorised_kernel<<<vec_grid(N), ACTIVATION_BLOCK, 0, stream>>>(
        d_input, d_output, N);
    CUDA_CHECK(cudaGetLastError());
}

void launch_residual_add(
    const float *d_x,
    const float *d_residual,
    float *d_out,
    int N,
    cudaStream_t stream)
{
    if (N % 4 != 0)
    {
        throw std::invalid_argument(
            "launch_residual_add N=" + std::to_string(N) +
            " must be divisible by 4 for float4 vectoristaion.");
    }
    residual_add_vectorised_kernel<<<vec_grid(N), ACTIVATION_BLOCK, 0, stream>>>(
        d_x, d_residual, d_out, N);
    CUDA_CHECK(cudaGetLastError());
}

void launch_residual_add_gelu(
    const float *d_x,
    float *d_residual,
    float *d_out,
    int N,
    cudaStream_t stream)
{
    if (N % 4 != 0)
    {
        throw std::invalid_argument(
            "launch_residual_add_gelu N=" + std::to_string(N) +
            " must be divisible by 4 for float4 vectoristaion.");
    }
    residual_add_gelu_vectorised_kernel<<<vec_grid(N), ACTIVATION_BLOCK, 0, stream>>>(
        d_x, d_residual, d_out, N);
    CUDA_CHECK(cudaGetLastError());
}
