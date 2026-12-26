// this is static kv cache for autoregressive llm inference
// i will pre allocate themaximum possible KV cache on the gpu during model load time
// then during decode i will append new KV vectors into next slot and pass the filled prefix [0,seq_pos] to the attention kernel
// layout will be [num_layers,batch,H,s_max,d] row major the consecutive seq positions for the given (layer,batch,head) are contigious in memory
// so there are coalsced reads during attention over past tokens

// NOTE: static kv cache is costly and i will improve it later to paged attention !!!

#pragma once
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include "device_tensor.cuh"

class KVCache
{
public:
    // it will allocate k cache and v cache and zero initialise them
    // let me introduce the params here
    // num_layers: number of transformer layers (L)
    // batch: maximum batch size(B)
    // num_heads: number of attention heads per layer(H)
    // max_seq_len: maximum sequence length (prompt+generation tokens)
    // head_dim: dimension per head (d=D/H)
    KVCache(int num_layers,
            int batch,
            int num_heads,
            int max_seq_len,
            int head_dim) : num_layers_(num_layers), batch_(batch), num_heads_(num_heads), max_seq_len_(max_seq_len), head_dim_(head_dim), seq_pos_(0), k_cache_(nullptr), v_cache_(nullptr)
    {
        // size_t prevents overflow for large configs
        size_t total_elements = static_cast<size_t>(num_layers) * batch * num_heads * max_seq_len * head_dim;
        total_bytes_ = total_elements * sizeof(float);

        // allocate k cache, also throws on OOM before any gpu memory is touched
        cudaError_t err = cudaMalloc(&k_cache_, total_bytes_);
        if (err != cudaSuccess)
        {
            throw std::runtime_error("KV Cache: cuda malloc k_cache failed(" + std::to_string(total_bytes_ / (1024 * 1024)) + " MB): " + cudaGetErrorString(err));
        }

        // allocate v cache, free k on failure and destructor wont run yet
        err = cudaMalloc(&v_cache_, total_bytes_);
        if (err != cudaSuccess)
        {
            cudaFree(k_cache_);
            k_cache_ = nullptr;
            throw std::runtime_error("KV Cache: cuda malloc v_cache failed(" + std::to_string(total_bytes_ / (1024 * 1024)) + " MB): " + cudaGetErrorString(err));
        }

        try
        {
            CUDA_CHECK(cudaMemset(k_cache_, 0, total_bytes_));
            CUDA_CHECK(cudaMemset(v_cache_, 0, total_bytes_));
        }
        catch (...)
        {
            cudaFree(k_cache_);
            cudaFree(v_cache_);
            k_cache_ = nullptr;
            v_cache_ = nullptr;
            throw; // here i rethrow original exception )this preserves type and message
        }
    }
    // non copyable (this owns gpu memory- copying would double free)
    KVCache(const KVCache &) = delete;
    KVCache &operator=(const KVCache &) = delete;

    // movable (trannsfer ownership, null source pointers)
    KVCache(KVCache &&other) noexcept : num_layers_(other.num_layers_), batch_(other.batch_), num_heads_(other.num_heads_), max_seq_len_(other.max_seq_len_), head_dim_(other.head_dim_), seq_pos_(other.seq_pos_), k_cache_(other.k_cache_), v_cache_(other.v_cache_), total_bytes_(other.total_bytes_)
    {
        other.k_cache_ = nullptr;
        other.v_cache_ = nullptr;
    }

    ~KVCache()
    {
        if (k_cache_)
            cudaFree(k_cache_);
        if (v_cache_)
            cudaFree(v_cache_);
    }

    // layer slice access
    // returns pointer to this layers's [batch,H,S_max,d] slice
    // offset = 1*(batch*H*S_max*d) elements of float
    float *get_k_layer(int l)
    {
        return k_cache_ + layer_offset(l);
    }
    float *get_v_layer(int l)
    {
        return v_cache_ + layer_offset(l);
    }
    const float *get_k_layer(int l) const
    {
        return k_cache_ + layer_offset(l);
    }
    const float *get_v_layer(int l) const
    {
        return v_cache_ + layer_offset(l);
    }

    // sequence position management
    // num of tokens currently cached (prompt+generated so far)
    int seq_pos() const { return seq_pos_; }

    // advance seq pos by 1 after appending a new token's kv for all layers
    // called once per decode step (not once per layer)
    void step()
    {
        if (seq_pos_ >= max_seq_len_)
        {
            throw std::runtime_error(
                "KVCache::step(): seq_pos=" + std::to_string(seq_pos_) + " reached max_seq_len=" + std::to_string(max_seq_len_) + ". cannot generate more tokens without resetting.");
        }
        ++seq_pos_;
    }

    // reset for a new sequence
    void reset() { seq_pos_ = 0; }

    // metadata
    int num_layers() const { return num_layers_; }
    int batch() const { return batch_; }
    int num_heads() const { return num_heads_; }
    int max_seq_len() const { return max_seq_len_; }
    int head_dim() const { return head_dim_; }
    size_t vram_bytes() const { return total_bytes_ * 2; } // k+v combined

    // human readable vram string for logging during model load time
    std::string vram_str() const
    {
        double gb = static_cast<double>(total_bytes_ * 2) / (1024.0 * 1024.0 * 1024.0);
        char buf[64];
        snprintf(buf, sizeof(buf), "%.3f GB (K+V Combined,FP32)", gb);
        return std::string(buf);
    }

private:
    size_t layer_offset(int l) const
    {
        if (l < 0 || l > num_layers_)
        {
            throw std::out_of_range(
                "KVCache: layer " + std::to_string(l) + " out of range [0, " + std::to_string(num_layers_) + ")");
        }

        return static_cast<size_t>(l) * batch_ * num_heads_ * max_seq_len_ * head_dim_;
    }
    int num_layers_;
    int batch_;
    int num_heads_;
    int max_seq_len_;
    int head_dim_;
    int seq_pos_;
    float* k_cache_;
    float* v_cache_;
    size_t total_bytes_;
};