// here i will wire together all kernels to complete autoregressive decode
// embed_token() -> embedding lookup +layernorm
// forward_layer() ->qkv_proj +kv append+decode attn +output proj +residual +LN
// lm_head() -> dense + LN + tied vocab projection
// argmax logits() -> greedy token selection

// memory contact is as follows
// workspace_.d_hidden is "live" hidden state, updated in place
// workspace_.d_residual saves the pre sublayer hidden state for the residual connection (copied before each sublayer and added after)
// all other workspace buffers are intermediate scratch and are valid only within the scope of functions that write them

#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include "../include/transformer.cuh"

// embed token  d_hidden=LayerNorm(word_embed[token_id]+pos_embed[seq_pos_]+token_type_embed[0])

void BertTinyEngine::embed_token(int token_id)
{
    launch_embedding_lookup(
        weights_.word_embed.data<float>(),
        weights_.pos_embed.data<float>(),
        weights_.token_type_embed.data<float>(),
        workspace_.d_hidden,
        token_id, seq_pos_, batch_, BERT_D, stream_);
    launch_layernorm_inplace(
        workspace_.d_hidden,
        weights_.embed_ln_weight.data<float>(),
        weights_.embed_ln_bias.data<float>(),
        batch_, BERT_D, BERT_LN_EPS, stream_);
}

// forward layer
// runs one complete transformer layer on workspace_d_hidden (inplace)

void BertTinyEngine::forward_layer(int l)
{
    const LayerWeights &lw = weights_.layers[l];
    float *h = workspace_.d_hidden;
    int B = batch_, D = BERT_D, D4 = BERT_MLP_DIM;

    // attention sublayer
    // q,k,v projections all read h and write to separate scratch buffers
    // h is not modified by any of these calls
    launch_gemm_tiled(h, lw.q_weight, workspace_.d_q, B, D, D, lw.q_bias, Activation::NONE, stream_);
    launch_gemm_tiled(h, lw.k_weight, workspace_.d_k, B, D, D, lw.k_bias, Activation::NONE, stream_);
    launch_gemm_tiled(h, lw.v_weight, workspace_.d_v, B, D, D, lw.v_bias, Activation::NONE, stream_);

    // append K,V to cache at slot seq_pos_
    launch_append_kv(workspace_.d_k, workspace_.d_v, kv_cache_, l, stream_);

    // decode attention here q attends over k_cache[0...seq_pos_],v_cache[0..seq_pos_]
    launch_decode_attention(workspace_.d_q, kv_cache_, l, workspace_.d_attn_out, stream_);

    // output projection reads dattnout and writes dprojout
    // h is still unmodified at this point
    launch_gemm_tiled(workspace_.d_attn_out, lw.attn_out_weight, workspace_.d_proj_out, B, D, D, lw.attn_out_bias, Activation::NONE, stream_);

    // here i am doing dprojout + h -> h inplace as kernel reads before write and its safe
    launch_residual_add(workspace_.d_proj_out, h, h, B * D, stream_);

    // layernorm inplace on h
    launch_layernorm_inplace(h, lw.attn_ln_weight, lw.attn_ln_bias, B, D, BERT_LN_EPS, stream_);

    // mlp sublayer
    CUDA_CHECK(cudaMemcpyAsync(
        workspace_.d_attn_out, h, B * D * sizeof(float),
        cudaMemcpyDeviceToDevice, stream_));

    launch_gemm_tiled(h, lw.mlp_inter_weight, workspace_.d_mlp_mid, B, D, D4, lw.mlp_inter_bias, Activation::GELU, stream_);
    launch_gemm_tiled(workspace_.d_mlp_mid, lw.mlp_out_weight, workspace_.d_proj_out, B, D4, D, lw.mlp_out_bias, Activation::NONE, stream_);
    launch_residual_add(workspace_.d_proj_out, workspace_.d_attn_out, h, B * D, stream_);
    launch_layernorm_inplace(h, lw.mlp_ln_weight, lw.mlp_ln_bias, B, D, BERT_LN_EPS, stream_);
}

// lm head d_hidden -> dense -> layernorm -> tied vocab projection -> d logits
// tied weight: cls.predictions.decoder.weight == word_embed
// d_logits = Layernorm(dense(h)) @ word_embed^T+lm_pred_bias

void BertTinyEngine::lm_head()
{
    float *h = workspace_.d_hidden;
    int B = batch_, D = BERT_D, V = BERT_VOCAB;
    launch_gemm_tiled(h, weights_.lm_dense_weight.data<float>(), workspace_.d_proj_out, B, D, D, weights_.lm_dense_bias.data<float>(), Activation::NONE, stream_);
    launch_layernorm_inplace(workspace_.d_proj_out, weights_.lm_ln_weight.data<float>(), weights_.lm_ln_bias.data<float>(), B, D, BERT_LN_EPS, stream_);

    // tied vocab projection
    launch_gemm_tiled(workspace_.d_proj_out, weights_.tied_decoder_weight(), workspace_.d_logits, B, D, V, weights_.lm_pred_bias.data<float>(), Activation::NONE, stream_);
}

// argmax logits
// greedy tokens selection

int BertTinyEngine::argmax_logits()
{
    launch_argmax(workspace_.d_logits, workspace_.d_argmax, batch_, BERT_VOCAB, stream_);

    int result = 0;
    CUDA_CHECK(cudaMemcpyAsync(&result, workspace_.d_argmax, sizeof(int), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    return result;
}

// forward decode step
int BertTinyEngine::forward_decode_step(int token_id)
{
    if (seq_pos_ >= BERT_MAX_SEQ)
    {
        throw std::runtime_error("forward_decode_step: seq_pos=" + std::to_string(seq_pos_) + " reached bert max sequence=" + std::to_string(BERT_MAX_SEQ));
    }

    embed_token(token_id);
    for (int l = 0; l < BERT_NUM_LAYERS; ++l)
    {
        forward_layer(l);
    }
    lm_head();
    int next_token = argmax_logits();

    kv_cache_.step();
    ++seq_pos_;

    return next_token;
}