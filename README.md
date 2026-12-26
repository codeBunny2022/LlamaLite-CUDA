# LlamaLite-CUDA

A CUDA inference path built from the file up. A `.safetensors` checkpoint is memory-mapped, parsed by a hand-written scanner, and each tensor is copied into its own device allocation. On top of that sit the matrix multiplies, the activations, the normalisation kernels, flash attention, a static KV cache with its decode-step attention, and the embedding lookup and argmax at the two ends of a forward pass.

The pieces below are the ones in the tree today.

<p align="center">
  <a href="#load-path">Load path</a> ·
  <a href="#safetensors-scanner">Scanner</a> ·
  <a href="#mapped-file">Mapped file</a> ·
  <a href="#device-tensor">Device tensor</a> ·
  <a href="#model-weights">Model weights</a> ·
  <a href="#gemm">GEMM</a> ·
  <a href="#activations">Activations</a> ·
  <a href="#normalisation">Normalisation</a> ·
  <a href="#flash-attention">Flash attention</a> ·
  <a href="#kv-cache-and-decode-attention">KV cache</a> ·
  <a href="#embedding-and-argmax">Embedding and argmax</a> ·
  <a href="#author-narration">Author narration</a>
</p>

## What is in the tree

| File | Role |
| --- | --- |
| `src/safetensors_parser.cpp` | Cursor scanner and both parse entry points |
| `include/safetensors_parser.hpp` | `DType`, `TensorInfo`, `TensorRegistry` |
| `include/mapped_file.hpp` | Read-only map of the checkpoint, Linux and Windows |
| `include/device_tensor.cuh` | One tensor in VRAM, sync and stream upload |
| `include/model_weights.cuh` | Whole checkpoint resident on the GPU |
| `kernels/gemm.cu` | Naive, PyTorch-layout, tiled, and WMMA GEMM |
| `include/activations.cuh` | Device GELU, SiLU, and the `Activation` enum |
| `kernels/activations.cu` | `float4` GELU, SiLU, residual add, fused residual+GELU |
| `include/norm.cuh` | Warp shuffle reductions and the norm launcher declarations |
| `kernels/norm.cu` | LayerNorm and RMSNorm, single warp, multi-warp, and in place |
| `kernels/flash_attention.cu` | Tiled attention with online softmax, causal as a template |
| `include/kv_cache.cuh` | Static `[L, B, H, S_max, d]` KV cache owned on the GPU |
| `kernels/kv_cache.cu` | KV append and single-token decode attention |
| `kernels/embedding_argmax.cu` | Embedding sum and the greedy argmax over the vocabulary |

## Load path

```mermaid
flowchart LR
  file[".safetensors on disk"] --> map["MappedFile"]
  map --> parse["parse_safetensors_mapped"]
  parse --> registry["TensorRegistry"]
  registry --> weights["ModelWeights"]
  weights --> device["DeviceTensor in VRAM"]
  device --> gemm["GEMM kernels"]
  device --> act["activation kernels"]
  device --> norm["norm kernels"]
  device --> attn["flash attention"]
  device --> emb["embedding and argmax"]
  attn --> kv["KV cache and decode attention"]
```

A safetensors file is an 8-byte little-endian header length, then a JSON header, then the raw tensor bytes. `data_offsets` in that JSON are relative to the first payload byte. The parser adds `8 + header length` and stores absolute `offset_start` and `offset_end`.

```mermaid
flowchart TB
  subgraph host["host"]
    mmap["mmap / MapViewOfFile"]
    scan["cursor scanner"]
    info["TensorInfo: name, dtype, shape, offsets"]
  end
  subgraph device["device"]
    alloc["cudaMalloc"]
    copy["cudaMemcpy or cudaMemcpyAsync"]
    ptr["typed pointer data of T"]
  end
  mmap --> scan --> info --> alloc --> copy --> ptr
```

## Safetensors scanner

The JSON header is read by a cursor scanner in an anonymous namespace. There is no JSON library. The scanner skips whitespace, expects a character, scans strings with the usual escapes, scans integers, scans a shape array, and scans a `data_offsets` pair. An unknown key has its value skipped so the cursor stays aligned. A top-level block named `__metadata__` is skipped entirely.

Each tensor becomes a `TensorInfo`:

- name, `DType`, shape
- absolute byte offsets
- `num_elements()`, `byte_size()`, `rank()`

`TensorRegistry` keeps an `unordered_map` by name and a vector of names in the order the file wrote them.

Two entry points fill that registry:

- `parse_safetensors_header` reads the file with `ifstream`
- `parse_safetensors_mapped` reads the same header from an already mapped pointer. The payload bytes are not copied in this step

The header length is rejected when it is zero, larger than the sanity cap, or past the end of the file.

<details>
<summary>Dtypes the enum carries</summary>

`F64`, `F32`, `F16`, `BF16`, `I64`, `I32`, `I16`, `I8`, `U8`, `BOOL`, and `F8` on the enum. `dtype_size` returns the byte width. `dtype_from_string` and `dtype_to_string` convert the safetensors names.

</details>

## Mapped file

`MappedFile` maps the checkpoint read-only so a tensor can be addressed without reading the whole weight blob into a second host buffer.

| | Linux | Windows |
| --- | --- | --- |
| Open | `open` | `CreateFileA` |
| Size | `fstat` | `GetFileSizeEx` |
| Map | `mmap`, `PROT_READ`, `MAP_PRIVATE` | `CreateFileMappingA`, `MapViewOfFile` |
| Release | `munmap`, `close` | `UnmapViewOfFile`, `CloseHandle` |

Copy is deleted. Move hands the mapping to the new object. `data()` and `size()` are the mapped range. `tensor_ptr<T>` checks `offset_end` against the file size and returns a pointer at `data + offset_start`. That pointer still addresses the mapped file.

## Device tensor

`DeviceTensor` owns one `cudaMalloc`. The stored pointer is `void*`, so the object is dtype-agnostic. `data<T>()` casts it. `raw()` returns the `void*`.

The constructor takes a `TensorInfo` and a `MappedFile`. It rejects an `offset_end` past the file and a zero byte size, allocates `byte_size()` bytes, and copies from `mf.data() + offset_start` with `cudaMemcpy` host to device.

A second constructor takes a `cudaStream_t` and uses `cudaMemcpyAsync`, so the copy is queued on that stream.

`CUDA_CHECK` wraps the CUDA calls. A failure throws with the CUDA error string, the call, the file, and the line. The destructor calls `cudaFree` and prints a warning if that fails. It does not throw.

Copy is deleted, so two objects cannot both free the same pointer. Move transfers `d_ptr_` and clears the source. `info()`, `name()`, `dtype()`, `numel()`, `byte_size()`, and `rank()` read the stored `TensorInfo`.

`print_first_n` copies the first n elements back to the host. `F32`, `BF16`, `I32`, and `I8` are decoded for the print. BF16 is widened by shifting the 16 bits into the top of a `uint32` and reinterpreting those bits as `float`. F16 goes through `__half` and `__half2float`.

<details>
<summary>Upload, in the order the constructor does it</summary>

1. Check `offset_end` against the mapped file size.
2. Reject a tensor whose byte span is 0.
3. `cudaMalloc` for `info.byte_size()`.
4. `cudaMemcpy` or `cudaMemcpyAsync` from the mapped address of that tensor.

</details>

## Model weights

`ModelWeights` is the owner of a whole checkpoint on the GPU.

The constructor maps the file, parses it with `parse_safetensors_mapped`, and walks `registry.insertion_order`. A tensor with `DType::UNKNOWN` or a zero byte size is skipped. Every other tensor is built in place in the map:

```cpp
weights_.emplace(
    std::piecewise_construct,
    std::forward_as_tuple(name),
    std::forward_as_tuple(info, mf));
```

That constructs the `DeviceTensor` directly in the map node. The mapped file is destroyed when the constructor returns. The device copies stay alive inside `ModelWeights`.

| Call | What it does |
| --- | --- |
| `get(name)` | Returns the `DeviceTensor`, or throws if the name is missing |
| `find(name)` | Returns a pointer, or null |
| `contains(name)` | Name lookup |
| `size()` | Number of tensors uploaded |
| `total_bytes()` | Sum of uploaded byte sizes |
| `names()` | Load order |
| `print_summary()` | File, tensor count, VRAM, then each name with dtype, shape, and bytes |
| `inspect(name, n)` | `print_first_n` on that tensor |

Copy is deleted. Move is defaulted. Each `DeviceTensor` still owns its own allocation, so destroying the map frees the weights.

## GEMM

`kernels/gemm.cu` has four kernels. The float kernels are row major. One thread owns one element of `C`, except the WMMA kernel, where one warp owns a 16 by 16 tile.

```mermaid
flowchart LR
  naive["naive: A x B, B walked with stride N"]
  pytorch["PyTorch layout: A x W, W is N by K"]
  tiled["16x16 shared tiles, bias, fused activation"]
  wmma["WMMA 16x16x16, half in, float accum"]
  naive --> pytorch --> tiled --> wmma
```

<details open>
<summary>Naive and PyTorch layout</summary>

`gemm_naive_kernel` computes `C[M,N] = A[M,K] * B[K,N]`. `A` walks consecutive addresses in `k`. `B` walks with stride `N`.

`gemm_pytorch_kernel` computes `C[M,N] = A[M,K] * W[N,K]`. That is `nn.Linear`, `Y = X @ W.T`, because the weight is stored as `[N, K]`. Both `A` and `W` walk consecutive addresses in `k`.

`launch_gemm_pytorch` uses a 16 by 16 block and a grid of `ceil(N/16)` by `ceil(M/16)`, and takes a stream.

</details>

<details open>
<summary>Tiled kernel, bias, and fused activation</summary>

`gemm_tiled_kernel` is a template on `Activation`, default `NONE`. It keeps a 16 by 16 tile of `A` and a 16 by 17 tile of `W` in shared memory. The extra column is the bank-conflict pad.

Each thread loads one element, writes 0 when the index is outside the matrix, then `__syncthreads`. An unrolled loop accumulates the partial dot from the tile, then the block syncs again before the next tile.

After the `K` loop, a present bias is added with `__fmaf_rn`. `Activation::GELU` or `Activation::SILU` runs on that register. The result is written once to `C[row, col]`.

`launch_gemm_tiled` uses the same 16 by 16 launch geometry, accepts an optional bias pointer and a stream, and launches the default `Activation::NONE` instantiation.

</details>

<details open>
<summary>WMMA tensor-core kernel</summary>

`gemm_wmma_kernel` takes `__half` inputs and writes `float` output. One block is one warp, `dim3(32, 1)`. The grid is `N/16` by `M/16`. Each warp owns one 16 by 16 output tile and steps through `K` in chunks of 16.

Fragments: `matrix_a` row major, `matrix_b`, and a `float` accumulator. `wmma::mma_sync` accumulates the tile.

The epilogue has two paths:

- No bias: GELU or SiLU is applied to `acc_frag.x[i]` in registers, then `store_matrix_sync` writes the tile once.
- Bias present: the tile is stored first, because the fragment index does not say which column a value belongs to. Each thread then reads its columns back, adds `bias[col]`, applies the activation, and writes the value again.

`launch_gemm_wmma` requires `M`, `N`, and `K` to be multiples of 16. It selects the `NONE`, `GELU`, or `SILU` instantiation from the `Activation` argument, and takes an optional bias and a stream.

</details>

| Launcher | Inputs | Block | Notes |
| --- | --- | --- | --- |
| `launch_gemm_pytorch` | `float` A, `float` W, `float` C | 16 x 16 | PyTorch weight layout |
| `launch_gemm_tiled` | `float` A, `float` W, `float` C, optional bias | 16 x 16 | Default activation is `NONE` |
| `launch_gemm_wmma` | `__half` A, `__half` W, `float` C, activation, optional bias | 32 x 1 | `M`, `N`, `K` multiples of 16 |

The naive kernel is in the file. The launchers cover the PyTorch-layout kernel, the tiled kernel, and the WMMA kernel.

## Activations

`include/activations.cuh` holds the device helpers. Both are `__device__ __forceinline__`, so a GEMM epilogue can call them without a separate kernel launch.

**GELU** uses the tanh approximation:

```text
gelu(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
```

The cubic term is formed with `__fmaf_rn`. `tanhf` is the device tanh.

**SiLU** is `x / (1 + exp(-x))`, with `__expf` for the exponential.

`Activation` is `NONE`, `GELU`, or `SILU`. The GEMM kernels take it as a template argument, so the activation branch is compiled out of the specializations that do not use it.

`kernels/activations.cu` is the standalone path, for a residual add or an activation that is not fused into a GEMM. Each thread handles four floats with one `float4` load and one `float4` store. The launchers use 256 threads per block and reject an `N` that is not divisible by 4.

| Kernel | Work per element | Launcher |
| --- | --- | --- |
| `gelu_vectorised_kernel` | load, GELU, store | `launch_gelu` |
| `silu_vectorised_kernel` | load, SiLU, store | `launch_silu` |
| `residual_add_vectorised_kernel` | `out = x + residual` | `launch_residual_add` |
| `residual_add_gelu_vectorised_kernel` | `out = gelu(x + residual)` | `launch_residual_add_gelu` |

The fused residual kernel does the add and the GELU in registers. The intermediate sum is not written back to device memory.

```mermaid
flowchart LR
  x["x float4"] --> add["add residual"]
  r["residual float4"] --> add
  add --> gelu["gelu_forward"]
  gelu --> out["out float4"]
```

## Normalisation

`include/norm.cuh` carries two warp shuffle reductions, and every norm kernel is built on them.

`warp_reduce_sum` is a butterfly over `__shfl_xor_sync` with the full `0xffffffff` mask. Five steps, offsets 16 down to 1, and at the end every one of the 32 lanes holds the identical total. There is no shared memory and no `__syncthreads` in it.

`warp_reduce_sum2` carries a sum and a sum of squares through the same five-step butterfly, which is what a mean and a variance need together.

```mermaid
flowchart TB
  l16["offset 16"] --> l8["offset 8"] --> l4["offset 4"] --> l2["offset 2"] --> l1["offset 1"] --> done["every lane holds the total"]
```

`kernels/norm.cu` puts one warp on one token row. The grid is `(M, 1)`, one block per row, and the block is 32 threads. A lane walks its row with stride 32, so both passes are coalesced.

<details open>
<summary>LayerNorm</summary>

`layernorm_kernel` is a template on `bool USE_REG_CACHE`.

Pass one accumulates `sum` and `sum of squares` in a single read of the row, and the variance comes from `E[x^2] - E[x]^2`. Both totals are reduced at once with `warp_reduce_sum2`, so every lane computes the same mean and the same `inv_std` without a broadcast.

The variance is clamped with `fmaxf(0.0f, variance)` before `rsqrtf`. In fp32 a large mean against a tiny variance can leave that subtraction slightly negative, and `rsqrtf` of a negative number is NaN. The clamp turns the worst case into `rsqrtf(eps)`, which is large but finite.

When `D <= 128` the register cache path keeps each lane's four elements in a local array during pass one, so pass two reads registers instead of loading the row a second time. Above that the plain stride-32 loop reloads, and those reads come back through cache.

The epilogue is `t = (x - mean) * inv_std`, then one fused multiply-add against `gamma` and `beta`.

</details>

<details open>
<summary>RMSNorm</summary>

`rmsnorm_kernel` drops the mean subtraction and `beta`. It accumulates only the sum of squares, so it needs one `warp_reduce_sum` instead of the paired one, then scales by `rsqrtf(ms + eps)` and `gamma`. The mean square is clamped the same way before the reciprocal square root.

</details>

<details open>
<summary>Multi-warp LayerNorm for large D</summary>

One warp per row stops paying off when `D` is large, so `layernorm_multiwarp_kernel` is a template on `int WARPS_PER_ROW`.

Each warp strides its own slice of the row and reduces its own 32 lanes with `warp_reduce_sum2`. Lane 0 of each warp writes its partial sum and partial sum of squares into `__shared__ float smem[2 * WARPS_PER_ROW]`. After a `__syncthreads`, warp 0 loads those partials into its lanes, reduces them with the same butterfly, and writes the totals back into `smem[0]` and `smem[1]`. A second `__syncthreads` lets every warp read the final mean and variance, then each warp normalises the columns it loaded.

</details>

In-place LayerNorm and RMSNorm are separate kernels that read and write the same `[M, D]` buffer, with the same stride-32 walk and the same reductions.

`choose_warps(D)` picks the launch width so each warp still has at least four elements to carry:

| `D` | Warps per row | Kernel the launcher picks |
| --- | --- | --- |
| up to 128 | 1 | `layernorm_kernel<true>`, register cache |
| 129 to 512 | 2 | `layernorm_multiwarp_kernel<2>` |
| 513 to 2048 | 4 | `layernorm_multiwarp_kernel<4>` |
| above 2048 | 8 | `layernorm_multiwarp_kernel<8>` |

`launch_layernorm` runs that choice. `launch_rmsnorm` stays on one warp and only picks between the register-cache and the loop specialisation. `launch_layernorm_inplace` and `launch_rmsnorm_inplace` launch the in-place kernels with a 32-thread block. All four take `eps` and a stream.

## Flash attention

`kernels/flash_attention.cu` keeps the `S` by `S` score matrix out of device memory. The scores for one tile live in shared memory, feed the running softmax, and are then discarded.

The tiles are `Br = 16` query rows, `Bc = 16` key and value rows, and `HEAD_DIM = 64`. The grid is `(batch * H, ceil(S / Br))`, so `blockIdx.x` selects a head and `blockIdx.y` selects a query tile. The block is `(HEAD_DIM, 1)`, and a thread owns one head-dimension column for the whole kernel.

All four pointers are advanced by `blockIdx.x * S * HEAD_DIM`, computed in `size_t`, which selects that head's contiguous `[S, HEAD_DIM]` slice of the flattened `[batch * H, S, HEAD_DIM]` layout.

Shared memory per block:

| Buffer | Shape | Reloaded |
| --- | --- | --- |
| `s_Q` | `[Br][HEAD_DIM]` | loaded once, reused across the whole KV loop |
| `s_K` | `[Bc][HEAD_DIM]` | once per KV tile |
| `s_V` | `[Bc][HEAD_DIM]` | once per KV tile |
| `s_S` | `[Br][Bc]` | filled and discarded each KV tile |

The running state is in registers, three arrays of `Br` floats per thread: `m` the running row max, starting at `-FLT_MAX`, `l` the running softmax denominator, and `o` the running unnormalised output for that thread's column.

```mermaid
flowchart LR
  q["load Q tile once"] --> loop["for each KV tile"]
  loop --> kv["load K and V tiles"]
  kv --> s["scores in shared memory"]
  s --> soft["online softmax: rescale m, l, o"]
  soft --> loop
  loop --> out["write O = o / l once"]
```

Each KV iteration fills `s_S` cooperatively, with every thread striding over the `Br * Bc` cells by `HEAD_DIM`. A cell is masked to `-FLT_MAX` when the key is past the end of the sequence, and in the causal specialisation also when the key sits after the query. `exp(-FLT_MAX)` is zero, so a masked cell carries no weight.

The softmax update per query row takes the tile max, forms `m_new = max(m, m_tile)` and the correction `alpha = exp(m - m_new)`, exponentiates the tile into `beta[t]`, then updates `l = l * alpha + l_tile` and `o = o * alpha + sum(beta[t] * V[t, col])`. The rescaling by `alpha` is what lets the result stay correct without ever holding the full row of scores.

`IS_CAUSAL` is a template parameter, so the mask costs no runtime branch and the two specialisations compile to separate kernels. The causal path also skips a KV tile with `continue` when the tile starts past the last query row of the block, since every score in it would be masked anyway. A tile skipped that way costs no KV loads, no dot products, and no exponentials.

The output is normalised once at the end, `O[row, col] = o / l` through `__fdividef`.

`launch_flash_attention` precomputes `scale = 1 / sqrt(d)`, requires `d` to equal `HEAD_DIM`, and picks the causal or the bidirectional specialisation from its `is_causal` argument.

## KV cache and decode attention

`include/kv_cache.cuh` is the static cache. The whole thing is allocated once at load time, laid out as `[num_layers, batch, H, max_seq_len, head_dim]` row major, so consecutive sequence positions for one `(layer, batch, head)` are contiguous and attention over the past reads them coalesced.

The constructor computes the element count in `size_t`, then does two allocations, K and V. If the V allocation fails, K is freed before the throw, because the destructor has not started running yet. The two `cudaMemset` calls are wrapped so that a failure there frees both pointers, nulls them, and rethrows the original exception. The error messages carry the size in MB.

| Call | What it does |
| --- | --- |
| `get_k_layer(l)`, `get_v_layer(l)` | Pointer to that layer's `[batch, H, S_max, d]` slice, const and non-const |
| `seq_pos()` | Tokens currently cached |
| `step()` | Advances by one, throws at `max_seq_len` |
| `reset()` | Back to position 0 for a new sequence |
| `vram_bytes()` | K and V combined |
| `vram_str()` | The same figure as a `GB (K+V Combined,FP32)` string for the load log |

`layer_offset` range-checks the layer index. The class is non-copyable, since two owners would double free, and movable by nulling the source pointers. `step()` is called once per decode step, not once per layer.

`kernels/kv_cache.cu` has the two kernels a decode step needs.

`append_kv_kernel` writes one token's K and V into slot `seq_pos`. The grid is `(batch * H, 1)` and the block is `(d, 1)`, so one thread moves one head-dimension column into `bh * S_max * d + seq_pos * d + d_col`.

`decode_attention_kernel` is the `M = 1` case, one new query against the cached prefix. One warp handles a `(batch, head)` pair, and with `DECODE_HEAD_DIM = 64` each lane owns two elements of the head dimension. The query is loaded into registers once. Then the loop streams the cache positions: a warp-cooperative partial dot reduced by `warp_reduce_sum` gives `s_t` in every lane, and the same online softmax as flash attention updates the scalars `m` and `l` and the register output. There is no shared memory, because a single query vector fits in the register file. The output is divided by `l` and written once.

```mermaid
flowchart LR
  newkv["new K and V for this token"] --> append["append_kv_kernel into slot seq_pos"]
  append --> decode["decode_attention_kernel over prefix 0..seq_len"]
  decode --> o["O for this token"]
```

`launch_append_kv` reads the geometry straight off the cache object and takes the layer index. `launch_decode_attention` uses `seq_pos() + 1` as the prefix length, so it covers the token that was just appended, requires `d` to equal `DECODE_HEAD_DIM`, and launches a 32-thread block per `(batch, head)` pair.

## Embedding and argmax

`kernels/embedding_argmax.cu` holds the two ends of a forward pass.

`embedding_lookup_kernel` builds the hidden state for a token. The grid is `(batch, 1)` and the block is `(D, 1)`, so a thread owns one hidden-dimension column and sums the three embeddings for it:

```text
hidden[b, d] = word_embed[token_id, d] + pos_embed[seq_pos, d] + token_type_embed[0, d]
```

`argmax_kernel` is greedy token selection over `logits[batch, vocab]`, and it reduces in three levels with a 256-thread block, so eight warps:

1. Each thread walks the vocabulary with stride 256 and keeps its own best value and index.
2. `warp_reduce_max_idx` folds 32 lanes down to one. It is the same `__shfl_xor_sync` butterfly as the sum reduction, except the value and its index travel together, and a lane takes the other lane's index whenever it takes the other lane's value.
3. Lane 0 of each warp writes its winner into shared memory, and after a `__syncthreads` warp 0 reduces those eight entries with the same primitive. Lane 0 writes the winning token index into `out_idx[b]`.

Lanes past the warp count enter the last reduction with `-FLT_MAX`, so they cannot win it.

`launch_embedding_lookup` and `launch_argmax` both put one block on one batch item and take a stream.

## Author narration

<details open>
<summary><strong>author narration</strong></summary>

<div style="max-height: 420px; overflow-y: auto; border: 1px solid #30363d; border-radius: 8px; padding: 14px 16px; margin-top: 8px;">
<pre style="white-space: pre-wrap; margin: 0; font-family: inherit; font-size: 14px; line-height: 1.45;">
i started with writing the code to scan safetensors files
a safetensors file is 8 bytes of header length, little endian uint64, then the json header, then the raw tensor bytes
i did not pull in a json library. i wrote a cursor scanner over that json. it skips whitespace, expects a character, scans strings including the usual escapes, scans integers, and can skip a value i do not care about so unknown keys do not throw the cursor off

then i pick up each tensor object eg {"dtype":"F32","shape":[x,y],"data_offsets":[a,b]} and save it in a TensorInfo
the field in data_offsets those two numbers are relative to the start of the byte region, so i add 8 + the header length and store absolute offset_start and offset_end
dtype, shape, and those offsets are what i keep. a block named __metadata__ is skipped
dtype is an enum: F64 F32 F16 BF16 I64 I32 I16 I8 U8 BOOL, and F8 is on the enum. there is a bytes-per-element helper and a string to enum map
TensorInfo also has element count, byte size from the two offsets, and rank. i sketched a check that the byte span should match shape times the dtype width. the parser warns if that fails and still inserts the tensor

all of those go into a TensorRegistry i defined
it is an unordered_map by tensor name, plus a vector of names in insertion order so i can walk the file in the order it was written
insert, size, contains, get

two ways into the parser
parse_safetensors_header opens the file with ifstream, reads the 8 byte length, refuses a header that is empty or over the cap, reads the json, then parses it
parse_safetensors_mapped does the same parse from a pointer and a length. the first 8 bytes are memcpy'd out, the json is taken from the bytes after that. the scanner still gets its own string of the header. the tensor payload is not copied in this step

i mapped the file so i can point at a tensor without copying the whole weight blob into a new buffer
MappedFile is split on the os because the calls are different
windows uses CreateFileA, GetFileSizeEx, CreateFileMappingA, MapViewOfFile, and unmap plus CloseHandle in the destructor
linux uses open, fstat, mmap with PROT_READ and MAP_PRIVATE, and munmap plus close in the destructor
copy is deleted. move hands the mapping off
data() and size() are the mapped range
tensor_ptr takes a TensorInfo, checks offset_end against the file size, and returns a typed pointer at data + offset_start. that pointer still addresses the mapped file

next i wrote DeviceTensor so one tensor can live in gpu memory
it owns a single cudaMalloc. the pointer inside is void* so the class itself does not care about dtype. data<T>() casts it when i ask. raw() hands back the void*
the constructor takes a TensorInfo and a MappedFile. it checks offset_end against the file size and refuses a tensor whose byte size is 0. then cudaMalloc for byte_size, then cudaMemcpy host to device from mf.data() + offset_start. that is the dma over pcie, from the mapped pages into vram
there is a second constructor that also takes a cuda stream and uses cudaMemcpyAsync, so the copy can run on that stream while the cpu keeps going. it does not pin the pages itself. the comment is for when the host memory is already pinned
CUDA_CHECK wraps those calls. if the status is not cudaSuccess it throws a std::string with the cuda error, the call, the file and the line. i do not use that macro in the destructor, because a throw while the stack is already unwinding is std::terminate
the destructor calls cudaFree and only prints a warning if it fails
copy is deleted so two objects cannot both free the same pointer. move hands d_ptr_ over and sets the old one to null
info(), name(), dtype(), numel(), byte_size() and rank() just forward to the TensorInfo
print_first_n copies the first n elements back to the host and prints them. f32, bf16, i32 and i8 are decoded. anything else prints a question mark

bf16 on the cpu is a raw uint16. bf16_to_f32 shifts those 16 bits into the top of a uint32 and memcpy's that into a float, because bf16 is just f32 with the low 16 bits cut off. f32_to_bf16 keeps the top 16. f16_to_f32 copies the bits into a __half and calls __half2float

then i wrote the matmul kernels in kernels/gemm.cu
the naive one is C[M,N] = A[M,K] times B[K,N]. one thread owns one element of C. A walks consecutive in k. B walks with stride N
the pytorch one is C[M,N] = A[M,K] times W[N,K]. that is nn.Linear, Y = X @ W.T, because the weight is stored already transposed. both A and W walk consecutive in k
the tiled one is a template on Activation. it uses a 16 by 16 shared tile of A and a 16 by 17 shared tile of W, the extra column so the banks do not all line up. each thread loads one element, writes 0 if the index is past the matrix, then __syncthreads, then an unrolled partial dot, then syncs again before the next tile. if a bias pointer is passed it adds bias[col] with __fmaf_rn. GELU or SILU runs on that register when the template asks for it. then the result is written once to C
launch_gemm_pytorch and launch_gemm_tiled both use a 16 by 16 block. the tiled launcher takes an optional bias and a stream, and it launches the default NONE instantiation

then the wmma kernel. A and W are __half, C is float. one block is one warp, 32 threads, and that warp owns a 16 by 16 output tile. K is walked in steps of 16. the accumulator fragment is float. with no bias the activation is applied on acc_frag.x[i] and store_matrix_sync writes the tile once. with a bias the tile is stored first, then each thread reads its columns back, adds bias[col], applies the activation, and writes again, because the fragment index does not tell me which column a value belongs to
launch_gemm_wmma refuses M N or K that are not multiples of 16, and it picks NONE, GELU or SILU from the Activation argument

ModelWeights is the whole checkpoint on the gpu
the constructor maps the file, parses the mapped bytes, and walks insertion order. unknown dtype and zero byte tensors are skipped. every other tensor is built in the map with piecewise construct, so the DeviceTensor is created in place
the mapped file dies at the end of the constructor. the gpu copies stay
get throws if the name is missing. find returns null. print_summary walks load order and prints dtype, shape and byte size. inspect calls print_first_n

activations live in include/activations.cuh as device forceinline helpers
gelu is the tanh approximation, 0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715*x cubed))), and the cubic term goes through __fmaf_rn
silu is x divided by 1 plus exp of minus x, using __expf
Activation is an enum, NONE GELU SILU, and the gemm kernels take it as the template argument

kernels/activations.cu is the standalone path. each thread loads a float4, four floats, one 128 bit load and one 128 bit store
gelu, silu, residual add, and residual add then gelu. the fused one does the add and the gelu in registers and does not write the sum back out
the launchers use 256 threads and refuse an N that is not divisible by 4

then the normalisation. first i needed a reduction so i wrote warp_reduce_sum in include/norm.cuh
it is a butterfly on __shfl_xor_sync with the mask 0xffffffff so all 32 lanes join. offsets 16 8 4 2 1, five shuffles, and after that every lane holds the same total. no shared memory and no __syncthreads
then warp_reduce_sum2 which pushes a sum and a sum of squares through that same five step butterfly, because a mean and a variance need both

kernels/norm.cu puts 1 warp on 1 token row. grid is (M,1) and the block is 32 threads. a lane walks its row with stride 32 so the loads and the stores are coalesced
layernorm_kernel is a template on USE_REG_CACHE
pass 1 reads the row once and accumulates sum and sum of squares together, konig, Var(x)=E[x squared]-E[x] squared. warp_reduce_sum2 gives both totals to every lane so i do not need to broadcast the mean
then there is a real bug i had to handle. if the mean is large and the variance is tiny then in fp32 both terms round to nearly the same number and the subtraction can come out slightly negative, and rsqrtf of a negative is NAN. so fmaxf(0.0f, variance) clamps it and the worst case becomes rsqrtf(eps), large but finite
the register cache is the other thing i added. pass 1 was loading x_row[col] and pass 2 was loading the exact same thing again, so for D <= 128 i keep those 4 floats per thread in a local array and pass 2 reads registers instead. above 128 i fall back to the stride 32 loop and the second read comes back from cache
the epilogue is t=(x-mean)*inv_std then one fma against gamma and beta

rmsnorm_kernel is the simpler one. no mean subtraction and no beta, so it only needs sum of squares, which is one warp_reduce_sum, 5 shuffles instead of 10. then rsqrtf(ms+eps) and scale by gamma. it is what llama and mistral use and it is around 30 percent fewer operations than layernorm
1 warp per row stops making sense once D is big so layernorm_multiwarp_kernel is a template on WARPS_PER_ROW. each warp strides its own slice and reduces its own 32 lanes, then lane 0 of each warp drops its partial sum and partial sum of squares into shared memory. __syncthreads, then warp 0 pulls those partials into its lanes, reduces them with the same butterfly, and writes the totals back into smem[0] and smem[1]. another __syncthreads and then every warp reads the final mean and variance and normalises the columns it loaded
the inplace layernorm and rmsnorm are their own kernels reading and writing the same buffer
choose_warps picks the width so each warp still has at least 4 elements, 1 warp up to D=128, then 2, then 4, then 8 above 2048. launch_layernorm runs that choice, launch_rmsnorm stays on one warp and only picks the register cache specialisation

then flash attention in kernels/flash_attention.cu. the whole point is that the S by S score matrix never goes to hbm, it sits in shared memory for one tile, feeds the running softmax, and gets thrown away
Br is 16 query rows, Bc is 16 kv rows, HEAD_DIM is 64. grid is (batch*H, ceil(S/Br)) so blockIdx.x is the head and blockIdx.y is the query tile, and the block is (HEAD_DIM,1) so one thread owns one head dim column for the whole kernel
i advance Q K V and O by blockIdx.x*S*HEAD_DIM in size_t so it does not overflow on a big model, and that lands on this head's contiguous [S,HEAD_DIM] slice
shared memory is s_Q, s_K, s_V and s_S. s_Q is loaded once and reused for the entire kv loop, s_K and s_V are reloaded per tile, s_S is filled and discarded per tile. out of range rows are padded with 0.0f
the running state is in registers, three arrays of Br floats, m the running max starting at -FLT_MAX, l the running denominator, and o the running unnormalised output for my column
each kv iteration fills s_S cooperatively, every thread striding over Br*Bc by HEAD_DIM. a cell is masked to -FLT_MAX if the key is past the sequence, and in the causal version also if the key is after the query. exp(-FLT_MAX) is 0 so a masked cell carries no weight
the softmax update takes the tile max, makes m_new=max(m,m_tile), alpha=exp(m-m_new), beta[t]=exp(s-m_new), then l=l*alpha+l_tile and o=o*alpha+sum(beta[t]*V[t,col]). the alpha rescale is what keeps the answer right without ever holding the whole row of scores
IS_CAUSAL is a template param so there is no runtime branch and i get two separate kernels. the causal one also skips an entire kv tile with continue when the tile starts after the last query row of the block, since every score in it would be masked, and that saves the kv loads, the fmas and the exponentials. first query tile skips nearly everything and the last skips nothing, so causal averages about half the work
at the end O=o/l once, through __fdividef
launch_flash_attention precomputes 1/sqrt(d), refuses a d that is not HEAD_DIM, and picks causal or not

then the kv cache in include/kv_cache.cuh. it is static, the whole thing allocated once at model load, [num_layers,batch,H,max_seq_len,head_dim] row major so consecutive positions for one layer batch head are contiguous and attention over the past reads them coalesced
the element count is size_t. two allocations, k and v. if the v one fails i free k before throwing, because the destructor has not started yet. the memsets are wrapped so a failure there frees both, nulls them, and rethrows the original exception. the messages carry the size in MB
get_k_layer and get_v_layer hand out that layer's slice and layer_offset range checks the index. non copyable because two owners would double free, movable by nulling the source. seq_pos, step which throws at max_seq_len, reset, and vram_str which prints the k+v total in GB for the load log. step is once per decode step, not once per layer

kernels/kv_cache.cu is the two kernels a decode step needs
append_kv_kernel writes one token's k and v into slot seq_pos. grid (batch*H,1) and block (d,1) so one thread moves one column into bh*S_max*d + seq_pos*d + d_col
decode_attention_kernel is the M=1 case, one new query against the cached prefix. one warp per batch head pair, and with head dim 64 each lane owns 2 elements. the query goes into registers once, then the loop streams the cached positions, a warp cooperative partial dot reduced by warp_reduce_sum gives s_t in every lane, and the same online softmax updates the scalars m and l and the register output. no shared memory at all, a single query vector fits in the register file. then divide by l and write once
launch_append_kv reads the geometry off the cache object. launch_decode_attention uses seq_pos+1 so it covers the token just appended, and refuses a d that is not DECODE_HEAD_DIM

last is kernels/embedding_argmax.cu, the two ends of a forward pass
embedding_lookup_kernel is grid (batch,1) and block (D,1), one thread per hidden column, and it sums the word embedding, the position embedding and the token type embedding into hidden[b,d]
argmax_kernel is greedy token selection over logits[batch,vocab] in three levels with a 256 thread block, so 8 warps. level 1 each thread walks the vocab with stride 256 and keeps its own best value and index. level 2 warp_reduce_max_idx folds 32 lanes to 1, same xor butterfly as the sum but the value and the index travel together and a lane takes the other index whenever it takes the other value. level 3 lane 0 of each warp writes its winner to shared memory, syncthreads, and warp 0 reduces those 8 with the same thing and writes the index into out_idx[b]. lanes past the warp count come in with -FLT_MAX so they cannot win
</pre>
</div>

</details>

## License

MIT. See [LICENSE](LICENSE).
