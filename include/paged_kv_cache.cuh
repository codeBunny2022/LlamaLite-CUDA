// block granular KV memory manager
// physical pool layout is as follows (k and v per layer)
// [num_layers,num_blocks,_H,BLOCK_SIZE,d]
// k_pool(l) = d_k_pool_ +1*(numblocks * H*BLOCK_SIZE*d)

// ordering contact (caller must obey this)
// 1. allocate slot for next token (b,strem)
// 2. launch paged append kv
// 3. launch paged decode attention
// 4. repeat 2 and 3 for (l=1 to L-1)
// 5. step sequence (b,stream)

#pragma once
#include <vector>
#include <stdexcept>
#include <string>
#include <numeric>   // iota
#include <algorithm> // reverse
#include <utility>   // move

#include "device_tensor.cuh"

static constexpr int BLOCK_SIZE = 16;

void launch_paged_append_kv(
    float *__restrict__ k_pool, // layer slab: [num blocks,H,block_size,d]
    float *__restrict__ v_pool,
    const float *__restrict__ k_new, // [batch,H,d]
    const float *__restrict__ v_new,
    const int *__restrict__ d_block_tables,
    const int *__restrict__ d_seq_lens,
    int batch, int H, int d, int max_blocks_per_seq,
    cudaStream_t stream);

void launch_paged_decode_attention(
    float *__restrict__ d_out, // layer slab: [num blocks,H,block_size,d]
    const float *__restrict__ q,
    const float *__restrict__ k_pool,
    const float *__restrict__ v_pool,
    const int *__restrict__ d_block_tables,
    const int *__restrict__ d_seq_lens,
    int batch, int H, int d, int max_blocks_per_seq, int num_blocks,
    cudaStream_t stream);

class PagedKVCache
{
public:
    // constructor
    PagedKVCache(
        int num_layers,
        int num_blocks,
        int H,
        int d,
        int batch,
        int max_blocks_per_seq) : num_layers_(num_layers), num_blocks_(num_blocks), H_(H), d_(d), batch_(batch), max_blocks_(max_blocks_per_seq)
    {
        layer_stride_ = static_cast<size_t>(num_blocks) * H * BLOCK_SIZE * d;
        size_t pool_elems = static_cast<size_t>(num_layers) * layer_stride_;

        CUDA_CHECK(cudaMalloc(&d_k_pool_, pool_elems * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_v_pool_, pool_elems * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_k_pool_, 0, pool_elems * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_v_pool_, 0, pool_elems * sizeof(float)));

        size_t bt_elems = static_cast<size_t>(batch) * max_blocks_per_seq;
        h_block_tables_.assign(bt_elems, -1);
        CUDA_CHECK(cudaMalloc(&d_block_tables_, bt_elems * sizeof(int)));
        CUDA_CHECK(cudaMemset(d_block_tables_, 0xFF, bt_elems * sizeof(int)));

        // sequence lengths [batch]
        h_seq_lens_.assign(batch, 0);
        CUDA_CHECK(cudaMalloc(&d_seq_lens_, batch * sizeof(int)));
        CUDA_CHECK(cudaMemset(d_seq_lens_, 0, batch * sizeof(int)));

        // free lock list (cpu only)
        // block 0 is the null sentinel- never handed out
        // block 1 .... num_blocks-1 are free
        free_blocks_.resize(num_blocks - 1);
        std::iota(free_blocks_.begin(), free_blocks_.end(), 1); // 1,2,.... , N-1
        std::reverse(free_blocks_.begin(), free_blocks_.end());
    }
    // destructor

    ~PagedKVCache()
    {
        if (d_k_pool_)
            cudaFree(d_k_pool_);
        if (d_v_pool_)
            cudaFree(d_v_pool_);
        if (d_block_tables_)
            cudaFree(d_block_tables_);
        if (d_seq_lens_)
            cudaFree(d_seq_lens_);
    }

    PagedKVCache(const PagedKVCache &) = delete;
    PagedKVCache &operator=(const PagedKVCache &) = delete;

    PagedKVCache(PagedKVCache &&o) noexcept : num_layers_(o.num_layers_),
                                              num_blocks_(o.num_blocks_),
                                              H_(o.H_), d_(o.d_),batch_(o.batch_),
                                              max_blocks_(o.max_blocks_),
                                              layer_stride_(o.layer_stride_),
                                              d_k_pool_(o.d_k_pool_),
                                              d_v_pool_(o.d_v_pool_),
                                              d_block_tables_(o.d_block_tables_),
                                              d_seq_lens_(o.d_seq_lens_),
                                              h_block_tables_(std::move(o.h_block_tables_)),
                                              h_seq_lens_(std::move(o.h_seq_lens_)),
                                              free_blocks_(std::move(o.free_blocks_))
    { // null out moved-from pointers so its destructor is a no-op
        o.d_k_pool_ = nullptr;
        o.d_v_pool_ = nullptr;
        o.d_block_tables_ = nullptr;
        o.d_seq_lens_ = nullptr;
    }
    PagedKVCache &operator=(PagedKVCache &&) = delete; // keeping this simple

    // layer aware pool accessor
    float *k_pool(int l = 0) { return d_k_pool_ + l * layer_stride_; }
    float *v_pool(int l = 0) { return d_v_pool_ + l * layer_stride_; }

    // other accessor
    int *block_tables() { return d_block_tables_; }
    int *seq_lens_gpu() { return d_seq_lens_; }
    int seq_len(int b) const { return h_seq_lens_[b]; }
    int max_blocks() const { return max_blocks_; }
    int num_blocks() const { return num_blocks_; }
    int num_layers() const { return num_layers_; }
    int H() const { return H_; }
    int d() const { return d_; }
    int batch() const { return batch_; }
    int free_block_count() const { return static_cast<int>(free_blocks_.size()); }

    // core host side api
    void allocate_slot_for_next_token(int b, cudaStream_t stream = 0)
    {
        int seq_pos = h_seq_lens_[b]; // position i am about to write
        // a new physical block is only needed at a block boundary
        // any other token lands in the block already mapped for its logical block
        if (seq_pos % BLOCK_SIZE != 0)
            return;

        int logical_block = seq_pos / BLOCK_SIZE;

        if (logical_block >= max_blocks_)
            throw std::runtime_error("PagedKVCache: sequence" + std::to_string(b) + " exceeded max_blocks_per_seq=" + std::to_string(max_blocks_));

        if (free_blocks_.empty())
            throw std::runtime_error("PagedKVCache OOM: no free blocks, do increase num_blocks or free finished sequences");

        int phys = free_blocks_.back();
        free_blocks_.pop_back();

        h_block_tables_[b * max_blocks_ + logical_block] = phys;

        // mirror only single updated int to GPU, minimal PCIe traffic
        size_t offset = static_cast<size_t>(b) * max_blocks_ + logical_block;
        CUDA_CHECK(cudaMemcpyAsync(
            d_block_tables_ + offset,
            h_block_tables_.data() + offset, sizeof(int), cudaMemcpyHostToDevice, stream));
        // seq_len will be increment by step_seq() after all layers complete
    }

    // called once per decode step
    void step_seq(int b, cudaStream_t stream = 0)
    {
        h_seq_lens_[b]++;
        CUDA_CHECK(cudaMemcpyAsync(
            d_seq_lens_ + b,
            h_seq_lens_.data() + b, sizeof(int),
            cudaMemcpyHostToDevice, stream));
    }

    // return all physical blocks of seq b to the free pool
    /// resets seq_len[b] to 0, safe to call at eos or on preemption
    void free_sequence(int b, cudaStream_t stream = 0)
    {
        int num_logical = (h_seq_lens_[b] + BLOCK_SIZE - 1) / BLOCK_SIZE;
        for (int lb = 0; lb < num_logical; ++lb)
        {
            int phys = h_block_tables_[b * max_blocks_ + lb];
            if (phys > 0) // 0 is null sentient never push it back
            {
                free_blocks_.push_back(phys);
                h_block_tables_[b * max_blocks_ + lb] = -1;
            }
        }
        h_seq_lens_[b] = 0;

        // mirror zeroes seq_len and cleared block table row to gpu
        CUDA_CHECK(cudaMemcpyAsync(
            d_seq_lens_ + b, h_seq_lens_.data() + b,
            sizeof(int), cudaMemcpyHostToDevice, stream));

        size_t row_offset = static_cast<size_t>(b) * max_blocks_;
        ;
        CUDA_CHECK(cudaMemcpyAsync(
            d_block_tables_ + row_offset,
            h_block_tables_.data() + row_offset,
            max_blocks_ * sizeof(int),
            cudaMemcpyHostToDevice, stream));
    }
    // reset all sequences (ie. engine.reset())
    void reset(cudaStream_t stream = 0)
    {
        for (int b = 0; b < batch_; ++b)
            free_sequence(b, stream);
    }

private:
    // gpu buffers
    float *d_k_pool_ = nullptr;
    float *d_v_pool_ = nullptr;
    int *d_block_tables_ = nullptr;
    int *d_seq_lens_ = nullptr;

    // cpu mirrors
    std::vector<int> h_block_tables_;
    std::vector<int> h_seq_lens_;
    std::vector<int> free_blocks_;

    // dimensions
    int num_layers_, num_blocks_, H_, d_, batch_, max_blocks_;
    size_t layer_stride_;
};