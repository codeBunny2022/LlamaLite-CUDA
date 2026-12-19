# LlamaLite-CUDA

A CUDA inference path built from the file up. A `.safetensors` checkpoint is memory-mapped, parsed by a hand-written scanner, and each tensor is copied into its own device allocation. On top of that sit the matrix-multiply kernels and the activation kernels the layers call.

The pieces below are the ones in the tree today.

<p align="center">
  <a href="#load-path">Load path</a> ·
  <a href="#safetensors-scanner">Scanner</a> ·
  <a href="#mapped-file">Mapped file</a> ·
  <a href="#device-tensor">Device tensor</a> ·
  <a href="#model-weights">Model weights</a> ·
  <a href="#gemm">GEMM</a> ·
  <a href="#activations">Activations</a> ·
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
</pre>
</div>

</details>

## License

MIT. See [LICENSE](LICENSE).
