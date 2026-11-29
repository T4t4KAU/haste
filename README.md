# haste

A C++17 research prototype for heterogeneous speculative decoding built on
llama.cpp. Target verifies draft tokens while a separate Draft worker prepares
candidates for predicted verification outcomes. Target and Draft can independently
run on CPU, Apple Metal, or AMD Vulkan through a shared scheduling layer.

The current implementation supports a single request (batch=1), greedy decoding,
and fixed speculation budgets. Automatic device placement and adaptive budget
selection are not implemented. Performance depends on the models, placement,
input, context length, and speculation budget.

## Build

Requirements: CMake 3.20+, a C++17 compiler, and a local llama.cpp checkout.
Metal execution requires macOS. The tested llama.cpp revision is `08659901c`.
The dependency is consumed without source modifications; the CPU reference-kernel
adapter uses version-specific internal interfaces.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_CPP_DIR=../llama.cpp -DGGML_METAL=ON
cmake --build build -j 8
ctest --test-dir build --output-on-failure
```

`LLAMA_CPP_DIR` defaults to the sibling `../llama.cpp` directory. Non-Apple
builds require OpenSSL for model checksums.

### AMD (Linux, Vulkan)

Install a Vulkan driver and development tools (`libvulkan-dev`, `glslc`,
`spirv-headers`, `libssl-dev` on Ubuntu), then build:

```sh
cmake -S . -B build-amd -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_CPP_DIR=../llama.cpp -DGGML_VULKAN=ON
cmake --build build-amd -j 6
ctest --test-dir build-amd --output-on-failure
./build-amd/haste-cli --list-devices
./build-amd/haste-cli --mode ssd --target-device vulkan --draft-device cpu \
  --target /path/to/target.gguf --draft /path/to/draft.gguf \
  --cpu-kernels optimized --depth 2 --fanout 1 --tokens 64
```

Use a Vulkan SDK compatible with your llama.cpp revision. Vulkan is the validated
AMD path on the Radeon 8060S.

Device selectors are `cpu`, `metal[:N]`, and `vulkan[:N]`.
`N` is a zero-based GPU index within that backend; omitted means zero. Selection
never falls back to another backend. JSON records both requested placement and
resolved backend/device descriptions. CPU Target + Vulkan Draft is also supported.
Linux defaults to CPU/CPU; Apple retains CPU/Metal. Explicit placement is advised.

`--vulkan-kernels accurate` is the default: before backend initialization it sets
`GGML_VK_DISABLE_F16=1` and `GGML_VK_DISABLE_COOPMAT=1`. These are process-wide
llama.cpp controls, so both Vulkan contexts use them. This avoids the tree/path
argmax mismatch observed with native FP16/cooperative-matrix kernels on the 8060S.
It does not promise bitwise identity for every model or batch shape.
`--vulkan-kernels optimized` leaves the environment unchanged and uses native
kernels unless externally disabled; validate with `--self-check` and same-backend
AR before trusting results. The faster setting failed the 8B tree self-check on
our test machine and is not the correctness baseline.

### Shared scheduler and execution boundary

- `include/haste/core.hpp`: backend-independent trees, outcome prediction,
  verification, and worker mailboxes.
- `src/engine.cpp`: the common AR/SD/SSD/HASTE scheduler, speculative worker,
  acceptance, KV recovery, and metrics. There is no Apple/AMD scheduling fork.
- `include/haste/runtime.hpp`: synchronous model execution and KV operations.
- `src/llama_runtime.cpp`: llama.cpp model/context ownership, device selection,
  tokenizer compatibility, logits, and platform softmax optimization.
- `src/llama_adapter.cpp`: version-bound CPU reference kernel adapter.

Each worker owns a separate context and KV state. `decode()` synchronizes device
work before returning; the scheduler does not rely on CPU/GPU memory coherence.
AMD UMA does not mean Target and Draft share model weights or KV allocations.

## Models and input

Download compatible GGUF Target and Draft models separately. Pass their paths
using `--target` and `--draft`. Default paths are relative to the working directory:

```text
models/Qwen3-8B-GGUF/Qwen3-8B-Q8_0.gguf
models/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf
```

Run examples from the project root. `models/`, `build*/`, `results/`, and `work/`
are ignored by version control. No model download is performed automatically.
Model SHA-256 is computed at startup and checked against a `.source.json` sidecar
when present. Tokenizer metadata, vocabulary, special tokens, and prompt
tokenization are checked for compatibility.

Input is a raw `--prompt` string or `--prompt-file`. No chat template, stochastic
sampling, or repetition penalty is applied. EOS/EOG ends generation early.
`--tokens` includes the initial Target token and any terminating token.

## Run

```sh
mkdir -p results
./build/haste-cli --mode ssd --target-device cpu --draft-device metal \
  --depth 3 --fanout 5 --prompt 'Explain a binary search tree.' \
  --tokens 128 --json results/ssd.json

./build/haste-cli --mode ar --target-device metal \
  --prompt 'Explain a binary search tree.' --tokens 128 \
  --json results/metal-ar.json
```

For Metal Target + CPU Draft, for example:

```sh
./build/haste-cli --mode ssd \
  --target models/Qwen3-14B-GGUF/Qwen3-14B-Q8_0.gguf \
  --draft models/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf \
  --target-device metal --draft-device cpu --cpu-kernels optimized \
  --threads 8 --draft-threads 8 --depth 2 --fanout 1 \
  --prompt 'Explain a binary search tree.' --tokens 128 \
  --json results/reverse-ssd.json
```

Stdout contains generated text; stderr contains runtime logs. Text is buffered
until generation completes by default, keeping token formatting and output I/O
outside decode timing. Use `--stream-output` for interactive token streaming;
its output overhead is then included in decode timing. `ttft_ms` measures when
the first token is computed, not when buffered text is displayed. JSON metrics are
written only when `--json` is supplied, and its parent directory must exist.
Use `--help` for all flags. `--diagnostics` enables per-row Target confidence
(logit, runner-up, margin), which copies/scans vocabulary logits and adds timed
overhead. It is off by default; `--self-check` still checks logits independently.
Round records and trace events are serialized after worker shutdown; the hot
path stores typed records in separate Target/Draft buffers. Runtime batches
are allocated once per context and reused across decode calls.

| Mode | Candidate structure | Predicts next-round outcomes |
|---|---|---|
| `ar` | No Draft | No |
| `sd-chain` | Single chain | No |
| `sd-tree` | Tree | No |
| `ssd` | Chain per outcome | Yes |
| `haste` | Tree per outcome | Yes |

`K` corresponds to `--depth`; `F` corresponds to `--fanout`, the maximum number
of predicted outcomes. Neither changes request batch size. Chain length is also
limited by `--nodes`; trees additionally use `--top-k` and `--beam`.
Defaults are depth=4, fanout=8, nodes=16, top-k=2, beam=4, context=4096, threads=8.
Default placement is CPU Target + Metal Draft on Apple and CPU/CPU elsewhere.

`--draft-threads 0` inherits `--threads`. `--cpu-kernels reference` is the default
and prioritizes CPU batch-shape consistency over performance; `optimized` enables
normal GGML CPU kernels. Validate outputs against AR on the same Target backend.
Experimental controls include `--chain-kv linear`, `--cpu-poll`, and
`--draft-softmax accelerate` (Apple only).

## Validation and measurements

Code completion is the primary performance benchmark for subsequent tuning.
The fixed version-1 suite is `benchmarks/code-primary.json`: three Python
completion prompts, 128 tokens, three interleaved repeats against Vulkan Target
AR, with exact output-token checks. It is a throughput suite, not a code
execution/pass@k benchmark. Keep this suite and its baseline fixed when comparing
K/F or scheduling changes. GSM8K math is a secondary transfer/correctness probe;
do not select parameters on its test answers.

`scripts/benchmark_domains.py` runs both domains using explicit model paths and
an externally prepared GSM8K sample (`id`, rendered `prompt`, gold `answer`). Gold
answers are used only by the scorer. Math uses a 512-token cap and scores the
last standalone `#### NUMBER` line with decimal normalization; missing or wrong
answers count as incorrect. Cap hits and token mismatches are reported separately.
The runner records raw generations, configuration, per-pair speedup, pooled
throughput, and exact token equality. Diagnostic sample scores must not be
reported as full-dataset GSM8K results.

```sh
python3 scripts/evaluate.py --quick --tokens 16 --output results/smoke
python3 scripts/evaluate.py --tokens 32 --output results/correctness
scripts/with-awake.sh python3 scripts/evaluate.py \
  --benchmark --tokens 64 --output results/benchmark
```

The evaluation script runs CPU AR, GPU AR, and all four speculative modes.
`--gpu-device vulkan --target-device both` tests CPU/GPU and GPU/CPU placements;
each speculative output is compared to AR on the **same Target backend**.
`--target-device cpu` is the default. `--timeout` bounds each run (default 300 s).
For AMD, for example:

```sh
python3 scripts/evaluate.py --binary build-amd/haste-cli \
  --gpu-device vulkan --target-device both --quick --tokens 16 \
  --target /path/to/target.gguf --draft /path/to/draft.gguf \
  --output results/amd-smoke
```

GPU batch shapes can introduce small numerical differences; a token mismatch is
reported as a failed validation and is never hidden by comparing across backends. Model paths can
be overridden with `--target` and `--draft`. `--self-check` compares first-tree
logits with independent path forwards; diagnostic runs are not performance runs.

JSON includes model identity, configuration, output tokens, per-round acceptance,
cache hits, waits, synchronized forward events, prefill/TTFT, decode throughput,
and peak RSS. Decode time excludes prefill and the initial token but includes
initial drafting and worker shutdown. Overlapping event durations must not be
summed into wall time. Host execution overlap is not a GPU utilization counter.

On one M2 Max workload with 14B Q8_0 Metal Target, 0.6B Q8_0 CPU Draft, and 1024
output tokens, SSD K=2/F=1 reached 18.93 tokens/s versus Metal AR at 15.63 tokens/s
(three-run medians after warmup). All six confirmation outputs matched exactly.
This is a workload-specific result, not a universal speedup or optimal setting.
See [VALIDATION.md](VALIDATION.md) for numerical caveats and historical results.

Research runners and raw logs live in ignored `work/` and `results/` directories.
They may contain interrupted runs and historical machine metadata; they are not
portable production entry points. Automatic calibration, online K/F adaptation,
random sampling, multi-request batching, and HTTP serving remain future work.
