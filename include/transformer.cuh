// this is a autoregressive transformer a full inference engine
// it owns model weights, kv cache and decode workspace
// i will keep entry point somewhat like int nexttoken= engine.fwdecodestep(tokenid)
// data flow for one flow step will look like
// token_id -> embedding lookup[1,D] +pos_embed[1,D]+ tokentypeembed[1,D]+LayerNorm[1,D]
// for l in 0 to L-1
// q,k,v projections [1,D]
// paged append kv + paged decode attention [1,D]
// MLP intermediate (fused gelu) [1,4D]
// MLP output +residual+LayerNorm[1,D]
// lm head dense + layernorm [1,D]
// vocab projection (tied weights) [1, vocab size]
// argmax -> next token id
// kv_cache_.step_seq(b) for every batch item
// also i have refrained from using the cudamalloc/cudafree inside decoding step

#pragma once
#include <string>
#include <vector>
#include <stdexcept>
#include "device_tensor.cuh"
#include "paged_kv_cache.cuh" // PagedKVCache, BLOCK_SIZE and the two paged launchers
#include "activations.cuh"    // only activate enums will be used

// keeping these hyper params based on bert mini model
static constexpr int BERT_VOCAB = 30522;
static constexpr int BERT_D = 128;
static constexpr int BERT_H = 2;
static constexpr int BERT_D_HEAD = 64;
static constexpr int BERT_MLP_DIM = 512;
static constexpr int BERT_NUM_LAYERS = 2;
static constexpr int BERT_MAX_SEQ = 512;
static constexpr float BERT_LN_EPS = 1e-12f;

// paged kv cache sizing
// one sequence needs at most ceil(max_seq/BLOCK_SIZE) blocks in its block table
static constexpr int BERT_MAX_BLOCKS_PER_SEQ = (BERT_MAX_SEQ + BLOCK_SIZE - 1) / BLOCK_SIZE;

// these are per layer weight pointers

struct LayerWeights
{
    const float *q_weight;
    const float *q_bias;
    const float *k_weight;
    const float *k_bias;
    const float *v_weight;
    const float *v_bias;
    const float *attn_out_weight;
    const float *attn_out_bias;
    const float *attn_ln_weight;
    const float *attn_ln_bias;
    const float *mlp_inter_weight;
    const float *mlp_inter_bias;
    const float *mlp_out_weight;
    const float *mlp_out_bias;
    const float *mlp_ln_weight;
    const float *mlp_ln_bias;
};

// model weights, all gpu tensors for bert tiny
struct ModelWeights
{
    DeviceTensor word_embed;
    DeviceTensor pos_embed;
    DeviceTensor token_type_embed;
    DeviceTensor embed_ln_weight;
    DeviceTensor embed_ln_bias;

    std::vector<LayerWeights> layers;

    struct LayerTensors
    {
        DeviceTensor q_w, q_b;
        DeviceTensor k_w, k_b;
        DeviceTensor v_w, v_b;
        DeviceTensor attn_out_w, attn_out_b;
        DeviceTensor attn_ln_w, attn_ln_b;
        DeviceTensor mlp_inter_w, mlp_inter_b;
        DeviceTensor mlp_out_w, mlp_out_b;
        DeviceTensor mlp_ln_w, mlp_ln_b;
    };
    std::vector<LayerTensors> layer_tensors;

    DeviceTensor lm_dense_weight;
    DeviceTensor lm_dense_bias;
    DeviceTensor lm_ln_weight;
    DeviceTensor lm_ln_bias;
    DeviceTensor lm_pred_bias;

    // tied decoder weight with same gpu memory as word_embed
    const float *tied_decoder_weight() const
    {
        return word_embed.data<float>();
    }
};

// decode workspace
struct DecodeWorkspace
{
    float *d_hidden;   // [batch,D] live hidden state (updated in place)
    float *d_q;        // [batch,D] q projection output
    float *d_k;        // [batch,D] k projection output
    float *d_v;        // [batch,D] v projection output
    float *d_attn_out; // [batch,D] decode attention output
    float *d_proj_out; // [batch,D] sublayer output before residual add
    float *d_mlp_mid;  // [batch,4*D] MLP intermediate (post GELU)
    float *d_logits;   // [batch,vocab] final vocabulary logits
    int *d_argmax;     // [batch] argmax result
    int batch, D, vocab, mlp_dim;

    explicit DecodeWorkspace(int batch_, int D_, int vocab_, int mlp_dim_) : batch(batch_), D(D_), vocab(vocab_), mlp_dim(mlp_dim_), d_hidden(nullptr), d_q(nullptr), d_k(nullptr), d_v(nullptr), d_attn_out(nullptr), d_proj_out(nullptr), d_mlp_mid(nullptr), d_logits(nullptr), d_argmax(nullptr)
    {
        try
        {
            alloc_f(&d_hidden, batch * D);
            alloc_f(&d_q, batch * D);
            alloc_f(&d_k, batch * D);
            alloc_f(&d_v, batch * D);
            alloc_f(&d_attn_out, batch * D);
            alloc_f(&d_proj_out, batch * D);
            alloc_f(&d_mlp_mid, batch * mlp_dim);
            alloc_f(&d_logits, batch * vocab);
            CUDA_CHECK(cudaMalloc(&d_argmax, batch * sizeof(int)));
        }
        catch (...)
        {
            free_all();
            throw;
        }
    }

    ~DecodeWorkspace() { free_all(); }
    DecodeWorkspace(const DecodeWorkspace &) = delete;
    DecodeWorkspace &operator=(const DecodeWorkspace &) = delete;

private:
    void alloc_f(float **p, size_t n)
    {
        CUDA_CHECK(cudaMalloc(p, n * sizeof(float)));
    }

    void free_all()
    {
        auto f = [](void *p)
        {if (p) cudaFree(p); };
        f(d_hidden);
        f(d_q);
        f(d_k);
        f(d_v);
        f(d_attn_out);
        f(d_proj_out);
        f(d_mlp_mid);
        f(d_logits);
        f(d_argmax);
    }
};

// external launcher declarations

extern void launch_embedding_lookup(
    const float *,
    const float *,
    const float *,
    float *,
    int, int, int, int, cudaStream_t);

extern void launch_gemm_tiled(
    const float *,
    const float *,
    const float *,
    int, int, int,
    const float *, Activation, cudaStream_t);

extern void launch_residual_add(
    const float *,
    const float *,
    float *, int, cudaStream_t);

extern void launch_layernorm_inplace(
    float *, const float *, const float *, int, int, float, cudaStream_t);

// launch_paged_append_kv and launch_paged_decode_attention are declared in paged_kv_cache.cuh

extern void launch_argmax(float *, int *, int, int, cudaStream_t);

// berttinyengine

class BertTinyEngine
{
public:
    // the pool holds every sequence at full length: batch * BERT_MAX_BLOCKS_PER_SEQ blocks
    // +1 because block 0 is the null sentinel and is never handed out
    explicit BertTinyEngine(ModelWeights weights, int batch = 1, cudaStream_t stream = 0) : weights_(std::move(weights)), kv_cache_(BERT_NUM_LAYERS, batch * BERT_MAX_BLOCKS_PER_SEQ + 1, BERT_H, BERT_D_HEAD, batch, BERT_MAX_BLOCKS_PER_SEQ), workspace_(batch, BERT_D, BERT_VOCAB, BERT_MLP_DIM), batch_(batch), stream_(stream), seq_pos_(0)

    {
    }

    // returns every physical block to the free list and zeroes the sequence lengths
    void reset()
    {
        kv_cache_.reset(stream_);
        seq_pos_ = 0;
    }

    // run one decode step
    int forward_decode_step(int token_id);

    const PagedKVCache &kv_cache() const { return kv_cache_; }
    const DecodeWorkspace &workspace() const { return workspace_; }
    int seq_pos() const { return seq_pos_; }

private:
    ModelWeights weights_;
    PagedKVCache kv_cache_;
    DecodeWorkspace workspace_;
    int batch_;
    cudaStream_t stream_;
    int seq_pos_;

    void embed_token(int token_id);
    void forward_layer(int l);
    void lm_head();
    int argmax_logits();
};