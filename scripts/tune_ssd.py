#!/usr/bin/env python3
"""Fixed-prompt SSD K/F search; exact CPU AR checks, randomized screening and finalists."""

import argparse, json, pathlib, random, statistics, subprocess, sys

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--binary", default="build/haste-cli")
p.add_argument(
    "--gpu-device", default="metal" if sys.platform == "darwin" else "vulkan"
)
p.add_argument("--target", default="models/Qwen3-8B-GGUF/Qwen3-8B-Q8_0.gguf")
p.add_argument("--draft", default="models/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf")
p.add_argument("--output", default="results/ssd-tuning")
a = p.parse_args()
root = pathlib.Path(a.output)
root.mkdir(parents=True, exist_ok=True)
prompt = "The capital of France is"
reference = None
rows = []
rng = random.Random(20261127)


def run(k, f, label, mode="ssd", device="cpu"):
    global reference
    stem = root / label
    cmd = [
        a.binary,
        "--target",
        a.target,
        "--draft",
        a.draft,
        "--mode",
        mode,
        "--target-device",
        device,
        "--draft-device",
        a.gpu_device,
        "--depth",
        str(k),
        "--fanout",
        str(f),
        "--nodes",
        str(max(16, k)),
        "--threads",
        "8",
        "--tokens",
        "64",
        "--prompt",
        prompt,
        "--json",
        str(stem) + ".json",
    ]
    with open(str(stem) + ".txt", "w") as out, open(str(stem) + ".log", "w") as err:
        subprocess.run(cmd, stdout=out, stderr=err, check=True, timeout=180)
    r = json.load(open(str(stem) + ".json"))
    if mode == "ar" and device == "cpu":
        reference = r["output_tokens"]
    if device == "cpu" and r["output_tokens"] != reference:
        raise RuntimeError("TOKEN MISMATCH " + label)
    print(label, round(r["decode_tokens_per_second"], 3), r["cache"], flush=True)
    return r


def valid(k, f):
    return 1 <= k <= 32 and 1 <= f <= 32 and 2 + (f + 2) * (max(16, k) + 1) <= 256


run(4, 1, "cpu-reference", "ar")
run(8, 5, "warmup")
grid = [(k, f) for k in [4, 8, 12, 16, 24, 32] for f in [1, 3, 5, 8, 12] if valid(k, f)]
rng.shuffle(grid)


def screen(pairs, stage):
    for k, f in pairs:
        r = run(k, f, f"{stage}-k{k}-f{f}")
        rows.append({"k": k, "f": f, "tps": r["decode_tokens_per_second"]})
        (root / "screen.json").write_text(json.dumps(rows, indent=2))


screen(grid, "coarse")
best = max(rows, key=lambda r: r["tps"])
k, f = best["k"], best["f"]
near = {
    (x, y) for x in [k - 2, k, k + 2] for y in [f - 1, f, f + 1] if valid(x, y)
} - set(grid)
screen(sorted(near), "refine")
finalists = sorted(rows, key=lambda r: r["tps"], reverse=True)[:3]
configs = [(r["k"], r["f"], "ssd", "cpu") for r in finalists] + [
    (4, 8, "ssd", "cpu"),
    (4, 1, "ar", a.gpu_device),
]
configs = list(dict.fromkeys(configs))
samples = {c: [] for c in configs}
for k, f, m, d in configs:
    run(k, f, f"final-warmup-{m}-{d}-k{k}-f{f}", m, d)
for rep in range(3):
    order = list(configs)
    rng.shuffle(order)
    for k, f, m, d in order:
        r = run(k, f, f"final-{rep}-{m}-{d}-k{k}-f{f}", m, d)
        samples[k, f, m, d].append(r)
summary = []
for (k, f, m, d), rs in samples.items():
    summary.append(
        {
            "k": k,
            "f": f,
            "mode": m,
            "device": d,
            "median_tps": statistics.median(r["decode_tokens_per_second"] for r in rs),
            "runs_tps": [r["decode_tokens_per_second"] for r in rs],
            "hit_rate": [r["cache"]["hit_rate"] for r in rs],
            "median_verify_ms": statistics.median(
                r["event_totals_ms"].get("target_verify", 0) for r in rs
            ),
            "median_wait_ms": statistics.median(
                r["event_totals_ms"].get("target_wait", 0) for r in rs
            ),
        }
    )
summary.sort(key=lambda r: r["median_tps"], reverse=True)
(root / "summary.json").write_text(
    json.dumps(
        {
            "prompt": prompt,
            "tokens": 64,
            "cpu_kernels": "reference",
            "screened": len(rows),
            "all_speculative_tokens_match_cpu_ar": True,
            "finalists": summary,
        },
        indent=2,
    )
)
print("FINAL", json.dumps(summary), flush=True)
