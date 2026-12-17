// __device__ __forceinline__ activation helpers
// going to mark them forceline so the compiler always inline them into gemm epilogue(zero function call overhead zero register spill)
// i am placing them in header sso that both gemm.cu and activations.cu can use them

#pragma once
#include <cuda_runtime.h>
#include <math_constants.h> // for cudart_sqrt_2_over_pi_f,etc.

// gelu- gaussian error linear unit
// used in bert, gpt2,3 , gpt tiny
// gelu(x)=0.5*x*(1+erf(x/sqrt(2)))
// we also have fast tanh approximation used by pytorch and huggingface
// glu(x)=0.5*x*(1+tanh(sqrt(2/pie)*(x+0.044715*x cubed)))

// i implemented tanh approximation because
// first tanhf() maps to single MUFU.TANH hardware instruction on sm_75+
// second pytorch's F.gelu(approximate='tanh') uses exact same formula
// third it matches huggingface bert output bit for bit

__device__ __forceinline__ float gelu_forward(float x)
{
    // const is ssqrt(2/pie)=0.79788
    // 0.0447 is cubic coffecient from original GELU paper(Hendrycks and Gimpel, 2016)
    constexpr float SQRT_2_OVER_PI = 0.7978845608028654f; // i hope i copied it correct
    constexpr float COEFF = 0.044715f;

    // inner= sqrt(2/pie)*(x+0.044715*x cubed)
    // using __fmaf_rn (fused multiply-add and round to nearest) for
    // one fewer rounding error than x+COEFF*x*x*x
    // and it maps to same ffma instruction same throughput as multiply alone
    float x3 = x * x * x;
    float inner = SQRT_2_OVER_PI * __fmaf_rn(COEFF, x3, x);

    // 0.5*x*(1+tanh(inner))
    // tanhf -> MUFU.TANH on Turing/Ampere is ~4 clock cycles
    return 0.5f * x * (1.0f + tanhf(inner));
}

// silu is sigmoid linear unit also known as swish
// used in llama 1,2,3 , mistral, phi3(swiglu variant)
// silu(x)=x*sigmoid(x)=x/(1+e^(-x))
// why am i not writing 1.0f/(1.0f+expf(-x))
//  well __fdividef is faster (uses MUFU.RCP) but less precise
// for inference, prescision loss is negligible

__device__ __forceinline__ float silu_forward(float x)
{
    // __expf is fast hardware exponential (MUFU.EX2 via log2 conversion)
    // ~4 ULP error vs expf's ~1 ULP just fine for inference
    return x * (1.0f / (1.0f + __expf(-x)));
}

// this is a enum to select activation
// will be used as template param so compiler generates separate kernal
// zero runtime branch overhead
// basically with constexpr(ACT==Activation::GELU) acc= gelu(acc);
// compiler will eliminate dead code at compile time thus zero overhead

enum class Activation
{
    NONE, // raw linear output (used in attention projection or output layer)
    GELU, // BERT, MLP intermediate layer
    SILU  // LLama MLP gate/up projections
};
