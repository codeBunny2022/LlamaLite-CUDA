#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h> // half
#include <cuda_bf16.h> // nv bfloat 16

#include <stdexcept>
#include <string>
#include <cstdint>
#include <cstring> // for memcpy
#include <iostream>
#include <iomanip>

#include "safetensors_parser.hpp"
#include "mapped_file.hpp"

// cuda check macro
// idea is to wrap up every cuda call
// and never to use inside destructor (it throws during stack unwind=std::terminate)
// the autoformatter messed this code below i hope it will work
#define CUDA_CHECK(call)                                                                                                                                        \
    do                                                                                                                                                          \
    {                                                                                                                                                           \
        cudaError_t err__ = (call);                                                                                                                             \
        if (err__ != cudaSuccess)                                                                                                                               \
        {                                                                                                                                                       \
            throw std::runtime_error(                                                                                                                           \
                std::string("[CUDA ERROR]") + cudaGetErrorString(err__) + "\n function: " #call + "\n file " __FILE__ + "\n line " + std::to_string(__LINE__)); \
        }                                                                                                                                                       \
    } while (0)

// bf16 and f16 helpers
// on cpu side i treat them as raw uint16_t bit patters
// these helpers will let me inspect the values for debugging without the GPU :) poor kid here has no personal gpu

// bf16 -> f32
// bf16 is just f32 with the bottom 16 mantissa bits chopped off
// so to convert i just shift 16 raw bits left by  16 into a uint32
// then reinterpret those 32 bits as a float with memcpy

// bf16 -> f32
inline float bf16_to_f32(uint16_t raw_bf16)
{
    uint32_t bits = static_cast<uint_fast32_t>(raw_bf16) << 16; // shift to upper 16
    float result;
    std::memcpy(&result, &bits, sizeof(float)); // reinterpret bits as float
    return result;
}

// f32 -> bf16
inline uint16_t f32_to_bf16(float val)
{
    uint32_t bits;
    std::memcpy(&bits, &val, sizeof(uint32_t));
    return static_cast<uint16_t>(bits >> 16); // keep upper 16 bits
}

// f16 -> f32 via cuda (via cuda __half intrinsic)
// on cpu i will use bit manupulation
// on gpu i will use __half2foat() intrinsic
inline float f16_to_f32(uint16_t raw_f16)
{
    __half h;
    std::memcpy(&h, &raw_f16, sizeof(__half));
    return __half2float(h);
}

// devicetensor
// RAII owner of a GPU VRAM allocation
// dtype-agnostic internally (void* d_ptr_)
// type access via data<T>() template

class DeviceTensor
{
private:
    void *d_ptr_ = nullptr; // raw gpu vram pointer
    TensorInfo info_;       // shape, dtype, offset, name
public:
    // constructor that allocates and upload in one step
    // what happens on PCIe bus
    // well 1. cuda malloc -> gpu diver allocates vram and return d_ptr_
    // 2. cudaMemCpy-> the DMA engine read from mf.data()+offset_start transfers info_.byte_size() bytes over PCIe d_ptr_ in GPU VRAM
    explicit DeviceTensor(const TensorInfo &info, const MappedFile &mf) : info_(info)
    {
        // validate offset befoe touching GPU
        if (info_.offset_end > mf.size())
        {
            throw std::out_of_range("Device Tensor " + info_.name + " offset end " + std::to_string(info_.offset_end) + " exceeds file size " + std::to_string(mf.size()));
        }
        if (info_.byte_size() == 0)
        {
            throw std::runtime_error("Device Tensor " + info_.name + " has zero byte size");
        }

        // allocate GPU VRAM
        // cudaMalloc(&d_ptr,N) asks the gpu driver to reserve N bytes
        // in the gpu hbm (HBM/GDDR6X)
        // this returns cudaErrorMemoryAllocation if VRAM is full
        CUDA_CHECK(cudaMalloc(&d_ptr_, info_.byte_size()));

        // copy from mapped host memory to gpu vram
        // src = mf.data() + offset_start
        //     = virtual address in our mmap region
        //     = exact start of this tensor's raw bytes
        // let me educate you here cuda driver will
        // lock physical pages
        // program gpu dma engine with src/dst addresses
        // transfer bytes over pcie bus
        // return when transfer completes
        const void *src = mf.data() + info_.offset_start;
        CUDA_CHECK(cudaMemcpy(
            d_ptr_,                // dst gpu vram
            src,                   // source mmap host pointer
            info_.byte_size(),     // bytes exact tensor size
            cudaMemcpyHostToDevice // direction
            ));
    }

    // async uploads constructor (faster with pinned memory)
    // used when host memory is pinned by cudaHostRegister
    // allows CPU to keep working while DMA transfer happens

    DeviceTensor(const TensorInfo &info, const MappedFile &mf, cudaStream_t stream) : info_(info)
    {
        if (info_.offset_end > mf.size())
            throw std::out_of_range("Device Tensor: offset exceed file size");
        if (info_.byte_size() == 0)
            throw std::runtime_error("Device Tensor zero byte size");
        CUDA_CHECK(cudaMalloc(&d_ptr_, info_.byte_size()));
        const void *src = mf.data() + info_.offset_start;

        // cudaMemCpy returns immediately
        // transfer happens in background in given stream
        CUDA_CHECK(cudaMemcpyAsync(d_ptr_, src, info_.byte_size(), cudaMemcpyHostToDevice, stream));
    }

    // destructor for RAII cleanup
    // no cuda check here
    // cudaFree inside destructor must not throw
    // if called during stack unwinding, throwing = std::terminate
    ~DeviceTensor()
    {
        if (d_ptr_)
        {
            cudaError_t err = cudaFree(d_ptr_);
            if (err != cudaSuccess)
            {
                // log but never throw  destructor
                std::cerr << "[CUDA WARNING] cuda Free failed for tensor " << info_.name << " :" << cudaGetErrorString(err) << "\n";
            }
            d_ptr_ = nullptr;
        }
    }
    // NO COPYING (to prevent double cudaFree)
    DeviceTensor(const DeviceTensor &) = delete;
    DeviceTensor &operator=(const DeviceTensor &) = delete;

    // move constructor
    // transfer ownership of d_ptr_ to new object
    // sets source d_ptr_ to nullptr so destructor wont double free
    DeviceTensor(DeviceTensor &&o) noexcept : d_ptr_(o.d_ptr_), info_(std::move(o.info_))
    {
        o.d_ptr_ = nullptr; // this is critical it prevents the double cudafree
    }

    // move assignment
    DeviceTensor &operator=(DeviceTensor &&o) noexcept
    {
        if (this != &o)
        {
            // free existing GPU memory first
            if (d_ptr_)
            {
                cudaFree(d_ptr_); // no cudacheck in noexcept context
                d_ptr_ = nullptr;
            }
            // take ownership
            d_ptr_ = o.d_ptr_;
            info_ = std::move(o.info_);
            o.d_ptr_ = nullptr;
        }
        return *this;
    }

    // typed GPU pointer accessor
    // F32 -> data<float>()
    // F16 -> data<__half>()
    // BF16 -> data<_nv__bfloat16>()
    // I8 -> data<int8_t>()
    template <typename T>
    T *data()
    {
        return static_cast<T *>(d_ptr_);
    }

    template <typename T>
    const T *data() const
    {
        return static_cast<const T *>(d_ptr_);
    }

    // raw void pointer (for passing to generic CUDA APIs)
    void *raw() { return d_ptr_; }
    const void *raw() const { return d_ptr_; }

    // metadata accessors
    const TensorInfo &info() const { return info_; }
    const std::string &name() const { return info_.name; }
    DType dtype() const { return info_.dtype; }
    int64_t numel() const { return info_.num_elements(); }
    uint64_t byte_size() const { return info_.byte_size(); }
    size_t rank() const { return info_.rank(); }

    // debug download first N elements back to CPU and print
    // useful for verifying GPU values match host values
    void print_first_n(int n = 5) const
    {
        n = static_cast<int>(std::min((int64_t)n, info_.num_elements()));
        std::cout << "DeviceTensor: " << info_.name << "\n";
        std::cout << "dtype :" << dtype_to_string(info_.dtype) << "\n";
        std::cout << "numel :" << info_.num_elements() << "\n";
        std::cout << "bytes :" << info_.byte_size() << "\n";

        // download raw bytes back to host
        std::vector<uint8_t> host_buf(n * dtype_size(info_.dtype));
        cudaError_t err = cudaMemcpy(
            host_buf.data(),
            d_ptr_,
            host_buf.size(),
            cudaMemcpyDeviceToHost);
        if (err != cudaSuccess)
        {
            std::cerr << "[print_first_n] cudaMemcpy failed: " << cudaGetErrorString(err) << "\n";
            return;
        }
        std::cout << std::fixed << std::setprecision(8);
        std::cout << "First " << n << "values: \n";

        // interpret bytes based on dtype
        for (int i = 0; i < n; ++i)
        {
            std::cout << " [" << i << "] = ";
            switch (info_.dtype)
            {
            case DType::F32:
            {
                float v;
                std::memcpy(&v, host_buf.data() + i * 4, 4);
                std::cout << v;
                break;
            }
            case DType::BF16:
            {
                uint16_t raw;
                std::memcpy(&raw, host_buf.data() + i * 2, 2);
                std::cout << bf16_to_f32(raw) << " (raw bf16=0x" << std::hex << raw << std::dec << ")";
                break;
            }
            case DType::I32:
            {
                int32_t v;
                std::memcpy(&v, host_buf.data() + i * 4, 4);
                std::cout << v;
                break;
            }
            case DType::I8:
            {
                std::cout << static_cast<int>(*reinterpret_cast<int8_t *>(host_buf.data() + i));
                break;
            }
            default:
                std::cout << "?";
            }
            std::cout << "\n";
        }
    }
};