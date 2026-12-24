# Baryte

Baryte is an inference engine for sparse mixture-of-experts (MoE) language models,
written in C++20 and CUDA. It runs OLMoE- and Qwen3-MoE-style decoder models with
FP16 weights or 4-bit weight-only quantization (W4A16, FP16 activations), and every
kernel is checked against a PyTorch or Hugging Face reference.

Baryte is an active research project, not a production server. Interfaces,
kernels and the checkpoint format may change.

## What works today

- **End-to-end generation** (prefill and decode) for `olmoe` and `qwen3_moe`
  checkpoints such as OLMoE-1B-7B and Qwen3-30B-A3B, in FP16 (BF16 weights are
  converted on load) or W4A16, with greedy, temperature, top-k and top-p sampling.
- **Memory-mapped safetensors loading** with multi-shard checkpoints and strict
  config validation: unsupported or missing settings fail loudly instead of
  being guessed.
- **Hand-written W4A16 kernels**: a GEMV for small batches (M <= 8) and Tensor Core
  GEMMs for Turing (SM 7.5) and Ada (SM 8.9), with split-K.
- **A hand-written FP16 output projection** from hidden states to logits, for the same two
  GPU generations and hidden sizes that are a multiple of 256. With it, no cuBLAS kernel
  is left in a W4A16 decode step.
- **A fused four-stage W4A16 MoE pipeline**: router top-k softmax, token alignment
  into GPU-resident tile queues, grouped gate/up projection with SwiGLU, and grouped
  down projection with atomic or deterministic scatter-reduce.
- **A paged KV cache** in FP16, INT8, INT4 or KIVI-style INT4 with an FP16 window of
  recent tokens. Prefill chunks and decodes of different sequences share one batch,
  and with W4A16 experts the model forward never waits for the host.
- **Continuous batching** through `ServingEngine`: a scheduler that adds prompt chunks
  to the active decodes under a token budget per step, so a long prompt does not stall
  them, and that preempts and replays sequences when KV pages run out.
- **Decode steps from CUDA graphs**: tokens are selected on the GPU, by the same rules as
  on the host, and the next decode step is queued before the host has seen them. The GPU
  does not wait for the host between decode steps.
- **Offline quantization tools** that write Baryte's `baryte_w4a16_v1` format:
  a streaming round-to-nearest and local AWQ quantizer, and a repacker for existing
  AWQ and GPTQ checkpoints.

Not yet: continuous batching is a C++ class without a server or command-line front end,
and `baryte_generate` serves one prompt at a time, sampling on the host. It defaults to
the slower reference path; `--kv` selects the paged one. The fused pipeline and the
graphs need W4A16 experts and 64 or 128 of them, and other models use the reference MoE
block. The reference path and layers kept in FP16 use cuBLAS.

### Design

The code is split into two layers that never depend on PyTorch:

- `csrc/kernels`: CUDA kernels (attention, normalization, RoPE, MoE, W4A16, sampling).
- `csrc/runtime`: the safetensors loader, KV cache, transformer model, sampler and scheduler.

Thin `torch.library` bindings live only in `python/baryte_ops`. They exist so
kernels can be tested against PyTorch and benchmarked against other baselines.

Correctness is measured per token rather than per tensor: relative RMSE for each
token, cosine similarity and element-wise tolerances against FP16 references
(W4A16 results are compared with a dequantized FP16 reference), plus token-for-token
greedy generation checks. NaN and Inf values are propagated and reported, never masked.

## Requirements

- An NVIDIA GPU. Builds target SM 7.5 (Turing) and SM 8.9 (Ada) by default; other
  architectures are untested.
- CUDA Toolkit 12.x, CMake 3.24 or newer, and a C++20 compiler (MSVC, GCC or Clang).
  Linux and Windows are both supported.
- Python 3.12 and PyTorch 2.6.0, needed only for the Python bindings, tests and
  tools. GoogleTest is downloaded automatically.

## Building

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

By default the build expects `python` with PyTorch installed, for the bindings.
To build only the C++/CUDA parts, add `-DBARYTE_BUILD_PYTHON_OPS=OFF`.

| CMake option | Default | Builds |
| --- | --- | --- |
| `BARYTE_BUILD_TESTS` | ON | C++/CUDA unit tests (GoogleTest) |
| `BARYTE_BUILD_TOOLS` | ON | `baryte_generate`, `baryte_verify_layers`, `baryte_device_info` |
| `BARYTE_BUILD_PYTHON_OPS` | ON | PyTorch bindings (`python/baryte_ops`) |
| `BARYTE_BUILD_BENCHMARKS` | ON | CUDA benchmarks |
| `BARYTE_CUDA_LINEINFO` | ON | Line info for Nsight profiling |

Set `CMAKE_CUDA_ARCHITECTURES` to build for other GPUs, for example
`-DCMAKE_CUDA_ARCHITECTURES=89`.

### Python environment

Exact versions are pinned in `pyproject.toml`:

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install transformers==4.57.6 safetensors==0.8.0 tokenizers==0.22.2 \
    accelerate==1.14.0 numpy==2.5.1 pytest==9.1.1
```

## Testing

```bash
ctest --test-dir build --output-on-failure   # add -C Release with Visual Studio generators
python -m pytest
```

The Python tests load the bindings from `build/`; set `BARYTE_OPS_LIB` to use a
library somewhere else. They need a CUDA GPU and build their own small models, so
no downloads are required.

## Quick start

Generate a deterministic two-layer test model and check every layer against
Hugging Face:

```bash
python python/tools/generate_mini_moe.py --preset mini-olmoe --output-dir fixtures
build/baryte_verify_layers --model-dir fixtures/mini-olmoe
```

Quantize it to W4A16 and generate from token IDs:

```bash
python python/tools/quantize_w4a16.py --input-dir fixtures/mini-olmoe \
    --output-dir fixtures/mini-olmoe-w4a16 --method rtn_sym
build/baryte_generate --model-dir fixtures/mini-olmoe-w4a16 \
    --token-ids 1,2,3,4 --max-new-tokens 8
```

For a real model, quantize a downloaded Hugging Face checkpoint the same way
(`--method awq_local` uses calibration data), or convert an existing AWQ/GPTQ
checkpoint with `python/tools/repack_w4a16.py`. Then let the tokenizer bridge
handle text in and out:

```bash
python python/tools/tokenize_bridge.py run --model-dir path/to/olmoe-w4a16 \
    --tokenizer allenai/OLMoE-1B-7B-0125-Instruct --text "The capital of France is"
```

Pass `--help` to any tool for all of its options.

## Repository layout

| Path | Contents |
| --- | --- |
| `csrc/core` | CUDA error checking, RAII memory and stream wrappers, logging |
| `csrc/kernels` | CUDA kernels (no PyTorch dependency) |
| `csrc/runtime` | Loader, KV cache, transformer model, sampler and scheduler |
| `csrc/tools` | Command-line programs |
| `python/baryte_ops` | `torch.library` bindings for the kernels |
| `python/tools` | Quantizer, repacker, tokenizer bridge, test-model generator, real-model audit |
| `python/eval` | Parity metrics and the MoE quantization study |
| `benchmarks/micro` | CUDA microbenchmarks, roofline and Nsight helpers |
| `benchmarks/serving` | Token latency, prefill chunk size and decode steps under the scheduler |
| `tests` | C++ (GoogleTest) and Python (pytest) tests |
| `docs/profiling` | Profiling and study reports (Markdown) with their raw audit and study results (JSON) |
