#!/usr/bin/env python3
"""Fixed code performance suite and an independently sampled GSM8K diagnostic.
Math input is a JSON list with id, prompt (rendered chat template), and answer.
This runner never supplies the gold answer to the model or executes generated code.
"""

import argparse
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import random
import re
import statistics
import subprocess


def answer_number(text):
    matches = re.findall(
        r"^\s*####\s*\$?\s*([-+]?\d[\d,]*(?:\.\d+)?)\s*\.?\s*$", text, re.M
    )
    if not matches:
        return None
    try:
        return str(Decimal(matches[-1].replace(",", "")).normalize())
    except InvalidOperation:
        return None


def summarize(rows):
    groups = {}
    for r in rows:
        if r["warmup"]:
            continue
        groups.setdefault(r["pair"], {})[r["mode"]] = r
    pairs = []
    for key, g in groups.items():
        if set(g) != {"ar", "ssd"}:
            continue
        a, s = g["ar"], g["ssd"]
        pairs.append(
            {
                "pair": key,
                "domain": a["domain"],
                "id": a["id"],
                "tokens_match": a["output_tokens"] == s["output_tokens"],
                "ar_tps": a["tps"],
                "ssd_tps": s["tps"],
                "speedup": s["tps"] / a["tps"] if a["tps"] else None,
                "ar_correct": a.get("correct"),
                "ssd_correct": s.get("correct"),
                "ar_cap_hit": a["cap_hit"],
                "ssd_cap_hit": s["cap_hit"],
            }
        )
    domains = {}
    for domain in ["code", "gsm8k"]:
        selected = [x for x in pairs if x["domain"] == domain]
        summary = {
            "pairs": len(selected),
            "token_mismatches": sum(not x["tokens_match"] for x in selected),
        }
        speedups = [
            x["speedup"]
            for x in selected
            if x["tokens_match"] and x["speedup"] is not None
        ]
        summary["median_matched_pair_speedup"] = (
            statistics.median(speedups) if speedups else None
        )
        for mode in ["ar", "ssd"]:
            rs = [
                r
                for r in rows
                if not r["warmup"] and r["domain"] == domain and r["mode"] == mode
            ]
            if not rs:
                continue
            summary[mode] = {
                "runs": len(rs),
                "median_tps": statistics.median(r["tps"] for r in rs),
                "pooled_tps": sum(r["decode_tokens"] for r in rs)
                * 1000
                / sum(r["decode_ms"] for r in rs),
                "generation_ms": sum(r["generation_ms"] for r in rs),
                "cap_hits": sum(r["cap_hit"] for r in rs),
            }
            if domain == "gsm8k":
                summary[mode].update(
                    correct=sum(r["correct"] for r in rs),
                    missing_answer=sum(r["predicted"] is None for r in rs),
                )
        domains[domain] = summary
    return {"domains": domains, "pairs": pairs}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", required=True)
    p.add_argument("--target", required=True)
    p.add_argument("--draft", required=True)
    p.add_argument("--code-suite", default="benchmarks/code-primary.json")
    p.add_argument("--math-sample", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--timeout", type=float, default=240)
    a = p.parse_args()
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    suite = json.loads(Path(a.code_suite).read_text())
    math = json.loads(Path(a.math_sample).read_text())
    rng = random.Random(20261129)
    rows = []

    def run(domain, case, rep, mode, warmup=False):
        pair = f"{domain}-{case['id']}-{rep}"
        stem = out / f"{pair}-{mode}"
        tokens = suite["tokens"] if domain == "code" else 512
        prompt_file = Path(str(stem) + ".prompt.txt")
        prompt_file.write_text(case["prompt"])
        cmd = [
            a.binary,
            "--target",
            a.target,
            "--draft",
            a.draft,
            "--mode",
            mode,
            "--prompt-file",
            str(prompt_file),
            "--tokens",
            str(tokens),
            "--json",
            str(stem) + ".json",
        ]
        for key, value in suite["ssd"].items():
            cmd += ["--" + key.replace("_", "-"), str(value)]
        print("RUN", pair, mode, flush=True)
        with (
            open(str(stem) + ".txt", "w") as text,
            open(str(stem) + ".log", "w") as log,
        ):
            subprocess.run(cmd, stdout=text, stderr=log, check=True, timeout=a.timeout)
        r = json.loads(Path(str(stem) + ".json").read_text())
        row = dict(
            pair=pair,
            domain=domain,
            id=case["id"],
            repeat=rep,
            mode=mode,
            warmup=warmup,
            tps=r["decode_tokens_per_second"],
            decode_tokens=r["decode_tokens"],
            decode_ms=r["decode_ms"],
            generation_ms=r["generation_ms"],
            output_tokens=r["output_tokens"],
            cap_hit=len(r["output_tokens"]) == tokens,
            accepted=r["accepted_tokens"],
            cache=r["cache"],
            events=r["event_totals_ms"],
        )
        if domain == "gsm8k":
            predicted = answer_number(Path(str(stem) + ".txt").read_text())
            gold = answer_number(case["answer"])
            if gold is None:
                raise ValueError("Unparseable gold answer")
            row.update(predicted=predicted, gold=gold, correct=predicted == gold)
        rows.append(row)
        (out / "runs.json").write_text(json.dumps(rows, indent=2))
        (out / "summary.json").write_text(json.dumps(summarize(rows), indent=2))
        print(
            json.dumps(
                {
                    k: v
                    for k, v in row.items()
                    if k not in ["output_tokens", "events", "cache"]
                }
            ),
            flush=True,
        )

    for mode in ["ar", "ssd"]:
        run("code", suite["cases"][0], -1, mode, True)
    trials = [(case, rep) for case in suite["cases"] for rep in range(suite["repeats"])]
    rng.shuffle(trials)
    for case, rep in trials:
        modes = ["ar", "ssd"]
        rng.shuffle(modes)
        for mode in modes:
            run("code", case, rep, mode)
    # Math gets its own warmup, excluded from scored and timed samples.
    for mode in ["ar", "ssd"]:
        run("gsm8k", math[0], -1, mode, True)
    rng.shuffle(math)
    for case in math:
        modes = ["ar", "ssd"]
        rng.shuffle(modes)
        for mode in modes:
            run("gsm8k", case, 0, mode)
    print("DONE", json.dumps(summarize(rows)["domains"]), flush=True)


if __name__ == "__main__":
    main()
