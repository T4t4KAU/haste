# haste

A C++17 research prototype for heterogeneous speculative decoding built on
llama.cpp. Target verifies draft tokens while a separate Draft worker prepares
candidates for predicted verification outcomes. Target and Draft can independently
run on CPU or Metal.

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
CPU builds require OpenSSL for model checksums; AMD/HIP is not supported.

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

Stdout contains generated text; stderr contains runtime logs. JSON metrics are
written only when `--json` is supplied, and its parent directory must exist.
Use `--help` for all flags.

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
Default placement remains CPU Target + Metal Draft.

`--draft-threads 0` inherits `--threads`. `--cpu-kernels reference` is the default
and prioritizes CPU batch-shape consistency over performance; `optimized` enables
normal GGML CPU kernels. Validate outputs against AR on the same Target backend.
Experimental controls include `--chain-kv linear`, `--cpu-poll`, and
`--draft-softmax accelerate` (Apple only).

## Validation and measurements

```sh
python3 scripts/evaluate.py --quick --tokens 16 --output results/smoke
python3 scripts/evaluate.py --tokens 32 --output results/correctness
scripts/with-awake.sh python3 scripts/evaluate.py \
  --benchmark --tokens 64 --output results/benchmark
```

The evaluation script runs CPU AR, Metal AR, and all four speculative modes with
CPU Target. It does not evaluate reverse placement automatically. Model paths can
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
