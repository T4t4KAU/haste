#!/usr/bin/env python3
"""Offline K/F/placement pilot. Does not change the runtime's scheduling policy.

Fit on separate code tasks, freeze predictions before held-out configuration runs,
then measure the selected policy against fixed SSD and GPU AR. Pilot work is
discarded by this process-based runner and is explicitly charged in the report.
"""

import argparse
import hashlib
import json
import math
import random
import statistics
import subprocess
import time
from pathlib import Path

from benchmark_domains import answer_number

FIXED = "vulkan-k2-f1"
PILOT = FIXED
GPU_AR = "vulkan-ar"


def configurations():
    configs = {}
    for device in ("vulkan", "cpu"):
        for k in (2, 4):
            for f in (1, 3):
                configs[f"{device}-k{k}-f{f}"] = dict(
                    mode="ssd",
                    target_device=device,
                    draft_device="cpu" if device == "vulkan" else "vulkan",
                    depth=k,
                    fanout=f,
                )
        configs[f"{device}-ar"] = dict(
            mode="ar",
            target_device=device,
            draft_device="cpu",
            depth=2,
            fanout=1,
        )
    for c in configs.values():
        c.update(
            threads=4 if c["target_device"] == "vulkan" else 8,
            draft_threads=8 if c["target_device"] == "vulkan" else 4,
            # Keep the CPU Target's batch-shape consistency reference path.
            cpu_kernels="optimized" if c["target_device"] == "vulkan" else "reference",
            vulkan_kernels="accurate",
            nodes=16,
            chain_kv="tree",
            cpu_poll=-1,
        )
    return configs


def features(row):
    # Only observable, fixed-budget pilot measurements; no candidate-run labels.
    return [
        math.log2(max(1, row["prompt_tokens"]) / 64),
        row["conditional_acceptance"],
        row["hit_rate"],
    ]


def fit(rows, calibration_ids):
    rows = [r for r in rows if r["split"] == "calibration"]
    profiles = []
    for case_id in calibration_ids:
        pilot = next(r for r in rows if r["phase"] == "pilot" and r["id"] == case_id)
        runs = {
            r["action"]: r for r in rows if r["phase"] == "grid" and r["id"] == case_id
        }
        profiles.append(dict(id=case_id, features=features(pilot), actions=runs))
    # Fail closed for a configuration that failed same-backend AR on any train case.
    eligible = [
        a
        for a in configurations()
        if all(
            a in p["actions"]
            and p["actions"][a].get("match_same_backend_ar") is True
            and not p["actions"][a].get("error")
            for p in profiles
        )
    ]
    if GPU_AR not in eligible or FIXED not in eligible:
        raise ValueError("GPU AR and fixed SSD must pass every calibration case")
    static = max(
        eligible,
        key=lambda a: statistics.mean(
            math.log(p["actions"][a]["tps"] / p["actions"][GPU_AR]["tps"])
            for p in profiles
        ),
    )
    return dict(
        version=1,
        profiles=profiles,
        eligible=eligible,
        static_action=static,
        feature_scales=[2.0, 0.25, 0.25],
        minimum_gain=0.03,
    )


def predict(model, pilot):
    x = features(pilot)
    distances = [
        sum(
            ((a - b) / scale) ** 2
            for a, b, scale in zip(x, p["features"], model["feature_scales"])
        )
        for p in model["profiles"]
    ]
    # Subtract the minimum distance to avoid underflow outside the calibration set.
    weights = [math.exp(-0.5 * (d - min(distances))) for d in distances]
    total = sum(weights)
    weights = [w / total for w in weights]
    estimates = {}
    for action in model["eligible"]:
        reward = sum(
            w * p["actions"][action]["tokens_per_round"]
            for w, p in zip(weights, model["profiles"])
        )
        cost = sum(
            w * p["actions"][action]["ms_per_round"]
            for w, p in zip(weights, model["profiles"])
        )
        estimates[action] = dict(
            tokens_per_round=reward, ms_per_round=cost, tps=1000 * reward / cost
        )
    choice = max(estimates, key=lambda a: estimates[a]["tps"])
    if estimates[choice]["tps"] < estimates[GPU_AR]["tps"] * (
        1 + model["minimum_gain"]
    ):
        choice = GPU_AR
    return dict(
        action=choice,
        features=x,
        weights=weights,
        estimates=estimates,
        static_action=model["static_action"],
    )


def calibration_cases():
    helpers = "\n\n".join(
        [
            "def clamp(value, low, high):\n    return max(low, min(value, high))",
            "def flatten(groups):\n    return [item for group in groups for item in group]",
            "def count_items(items):\n    counts = {}\n    for item in items:\n        counts[item] = counts.get(item, 0) + 1\n    return counts",
            "def chunks(items, size):\n    for i in range(0, len(items), size):\n        yield items[i:i + size]",
            "def invert_mapping(mapping):\n    result = {}\n    for key, value in mapping.items():\n        result.setdefault(value, []).append(key)\n    return result",
        ]
    )
    return [
        dict(
            id="cal_deduplicate",
            prompt="def deduplicate_preserving_order(items):\n    ",
        ),
        dict(id="cal_gcd", prompt="def greatest_common_divisor(a, b):\n    "),
        dict(
            id="cal_group",
            prompt=helpers + "\n\ndef group_records_by_key(records, key):\n    ",
        ),
        dict(
            id="cal_intervals",
            prompt=helpers + "\n\ndef merge_overlapping_intervals(intervals):\n    ",
        ),
    ]


def extract(report):
    # Reject corrupt timing reports before adding any metrics to a persisted row.
    # allow_nan=False also checks nested telemetry, which otherwise breaks the
    # evolutionary runner's strict JSON writer after the failure is caught.
    json.dumps(report, allow_nan=False)
    for name in ("decode_ms", "decode_tokens_per_second", "generation_ms"):
        value = report[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
            raise ValueError(f"Invalid {name}: expected a positive finite number")
    tokens = report["decode_tokens"]
    if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens <= 0:
        raise ValueError("Invalid decode_tokens: expected a positive integer")
    rounds = report["rounds"]
    # For a chain, only positions reached before the first rejection were tested.
    # A token cap/EOS can end a round without testing the next draft position.
    compared = sum(min(r["tree_nodes"], r["committed"]) for r in rounds)
    accepted = sum(r["accepted"] for r in rounds)
    return dict(
        output_tokens=report["output_tokens"],
        prompt_tokens=len(report["prompt_tokens"]),
        tps=report["decode_tokens_per_second"],
        decode_ms=report["decode_ms"],
        decode_tokens=report["decode_tokens"],
        generation_ms=report["generation_ms"],
        conditional_acceptance=(accepted + 0.5) / (compared + 1),
        hit_rate=report["cache"]["hit_rate"],
        cache=report["cache"],
        tokens_per_round=report["decode_tokens"] / max(1, len(rounds)),
        ms_per_round=report["decode_ms"] / max(1, len(rounds)),
        mean_nodes=statistics.mean(r["tree_nodes"] for r in rounds) if rounds else 0,
        wait_ms=sum(r["wait_ms"] for r in rounds),
        verify_ms=sum(r["verify_ms"] for r in rounds),
        events=report["event_totals_ms"],
        overlap_ms=report["overlap_ms"],
    )


def confirmation_totals(rows, pairs):
    """Pool measured tokens/time, charging a fresh pilot for each selected request."""
    completed = {(p["id"], p["repeat"]) for p in pairs}
    measured = [
        r
        for r in rows
        if r["phase"] == "confirm" and (r["id"], r["repeat"]) in completed
    ]
    pilots = {r["id"]: r for r in rows if r["phase"] == "pilot"}
    totals = {}
    for domain in sorted({r["domain"] for r in measured}):
        domain_rows = [r for r in measured if r["domain"] == domain]
        domain_pairs = [p for p in pairs if p["domain"] == domain]
        record = dict(
            pairs=len(domain_pairs),
            token_mismatches=sum(not p["match_gpu_ar"] for p in domain_pairs),
        )
        for role in ("ar", "fixed", "selected"):
            chosen = [r for r in domain_rows if r["role"] == role]
            record[role] = dict(
                runs=len(chosen),
                pooled_tps=1000
                * sum(r["decode_tokens"] for r in chosen)
                / sum(r["decode_ms"] for r in chosen),
                generation_ms=sum(r["generation_ms"] for r in chosen),
                wall_seconds=sum(r["wall_seconds"] for r in chosen),
            )
            if domain == "gsm8k":
                record[role]["correct"] = sum(r["correct"] for r in chosen)
        selected = [r for r in domain_rows if r["role"] == "selected"]
        pilot_ms = sum(pilots[r["id"]]["generation_ms"] for r in selected)
        pilot_wall = sum(pilots[r["id"]]["wall_seconds"] for r in selected)
        record["pilot_generation_ms"] = pilot_ms
        valid = record["token_mismatches"] == 0
        for role in ("ar", "fixed"):
            record["selected_vs_" + role] = (
                record["selected"]["pooled_tps"] / record[role]["pooled_tps"]
                if valid
                else None
            )
        record["charged_generation_vs_fixed"] = (
            record["fixed"]["generation_ms"]
            / (record["selected"]["generation_ms"] + pilot_ms)
            if valid
            else None
        )
        record["charged_wall_vs_fixed"] = (
            record["fixed"]["wall_seconds"]
            / (record["selected"]["wall_seconds"] + pilot_wall)
            if valid
            else None
        )
        totals[domain] = record
    return totals


def summarize(rows, decisions, model):
    evaluation = []
    for case_id, decision in decisions.items():
        runs = {
            r["action"]: r for r in rows if r["phase"] == "grid" and r["id"] == case_id
        }
        if set(runs) != set(configurations()):
            continue
        if any("match_same_backend_ar" not in r for r in runs.values()):
            continue
        valid = {
            a: r for a, r in runs.items() if r.get("match_same_backend_ar") is True
        }
        selected, fixed, ar = runs[decision["action"]], runs[FIXED], runs[GPU_AR]
        pilot = next(r for r in rows if r["id"] == case_id and r["phase"] == "pilot")
        if not valid or any(
            r.get("error") or r.get("match_same_backend_ar") is not True
            for r in (fixed, ar)
        ):
            continue
        oracle = max(valid, key=lambda a: valid[a]["tps"])
        valid_selected = selected.get("match_same_backend_ar") is True
        evaluation.append(
            dict(
                id=case_id,
                domain=selected["domain"],
                selected=decision["action"],
                oracle=oracle,
                selected_valid=valid_selected,
                selected_tps=selected.get("tps"),
                predicted_tps=decision["estimates"][decision["action"]]["tps"],
                fixed_tps=fixed.get("tps"),
                ar_tps=ar.get("tps"),
                oracle_tps=valid[oracle]["tps"],
                speedup_vs_fixed=selected["tps"] / fixed["tps"]
                if valid_selected
                else None,
                speedup_vs_ar=selected["tps"] / ar["tps"] if valid_selected else None,
                fraction_of_grid_oracle=selected["tps"] / valid[oracle]["tps"]
                if valid_selected
                else None,
                static_action=model["static_action"],
                static_tps=runs[model["static_action"]].get("tps"),
                pilot_generation_ms=pilot["generation_ms"],
                # Independent processes discard pilot tokens/KV. Charge all duplicate work.
                charged_generation_speedup_vs_fixed=(
                    fixed["generation_ms"]
                    / (selected["generation_ms"] + pilot["generation_ms"])
                )
                if valid_selected
                else None,
                charged_wall_speedup_vs_fixed=(
                    fixed["wall_seconds"]
                    / (selected["wall_seconds"] + pilot["wall_seconds"])
                )
                if valid_selected
                else None,
            )
        )
    confirmation = []
    for case_id in decisions:
        repeats = sorted(
            {
                r["repeat"]
                for r in rows
                if r["phase"] == "confirm" and r["id"] == case_id
            }
        )
        for rep in repeats:
            group = {
                r["role"]: r
                for r in rows
                if r["phase"] == "confirm" and r["id"] == case_id and r["repeat"] == rep
            }
            if set(group) != {"ar", "fixed", "selected"}:
                continue
            if any(r.get("error") for r in group.values()):
                continue
            ar, fixed, selected = (group[k] for k in ("ar", "fixed", "selected"))
            match = (
                ar["output_tokens"]
                == fixed["output_tokens"]
                == selected["output_tokens"]
            )
            confirmation.append(
                dict(
                    id=case_id,
                    repeat=rep,
                    domain=ar["domain"],
                    match_gpu_ar=match,
                    selected=selected["action"],
                    selected_vs_fixed=selected["tps"] / fixed["tps"] if match else None,
                    selected_vs_ar=selected["tps"] / ar["tps"] if match else None,
                    ar_tps=ar["tps"],
                    fixed_tps=fixed["tps"],
                    selected_tps=selected["tps"],
                    correct={role: r.get("correct") for role, r in group.items()},
                )
            )
    return dict(
        grid=evaluation,
        confirmation=confirmation,
        confirmation_totals=confirmation_totals(rows, confirmation),
        errors=[r["label"] for r in rows if r.get("error")],
        mismatches=[
            r["label"] for r in rows if r.get("match_same_backend_ar") is False
        ],
        note="Offline action prediction, not online adaptation. Grid oracle is noisy, one repeat. "
        "Pilot costs are charged separately; no pilot KV reuse or placement migration.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("binary", "target", "draft", "math-sample", "output"):
        parser.add_argument("--" + arg, required=True)
    parser.add_argument("--code-suite", default="benchmarks/code-primary.json")
    parser.add_argument("--timeout", type=float, default=240)
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "runs.json").exists() or (out / "manifest.json").exists():
        raise ValueError("Use a fresh output directory to preserve frozen decisions")
    configs = configurations()
    train = [
        dict(c, domain="code", split="calibration", tokens=96)
        for c in calibration_cases()
    ]
    suite = json.loads(Path(args.code_suite).read_text())
    code = [
        dict(c, domain="code", split="evaluation", tokens=suite["tokens"])
        for c in suite["cases"]
    ]
    math_cases = [
        dict(c, id=f"gsm8k_{c['id']}", domain="gsm8k", split="evaluation", tokens=128)
        for c in json.loads(Path(args.math_sample).read_text())[:2]
    ]
    test = code + math_cases
    manifest = dict(
        configurations=configs,
        train=train,
        test=test,
        pilot_tokens=48,
        seed=20261130,
        code_suite=suite,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    rows, decisions = [], {}
    model = None
    rng = random.Random(manifest["seed"])

    def save():
        (out / "runs.json").write_text(json.dumps(rows, indent=2))
        if model:
            (out / "summary.json").write_text(
                json.dumps(summarize(rows, decisions, model), indent=2)
            )

    def run(case, action, phase, tokens=None, rep=0, role=""):
        label = f"{phase}-{case['id']}-{rep}-{role or action}"
        stem = out / label
        prompt = Path(str(stem) + ".prompt.txt")
        prompt.write_text(case["prompt"])
        count = tokens or case["tokens"]
        cmd = [
            args.binary,
            "--target",
            args.target,
            "--draft",
            args.draft,
            "--prompt-file",
            str(prompt),
            "--tokens",
            str(count),
            "--json",
            str(stem) + ".json",
        ]
        for k, v in configs[action].items():
            cmd += ["--" + k.replace("_", "-"), str(v)]
        row = dict(
            label=label,
            id=case["id"],
            domain=case["domain"],
            split=case["split"],
            action=action,
            phase=phase,
            repeat=rep,
            role=role,
            tokens_requested=count,
        )
        print("RUN", label, flush=True)
        start = time.monotonic()
        try:
            with (
                open(str(stem) + ".txt", "w") as stdout,
                open(str(stem) + ".log", "w") as stderr,
            ):
                subprocess.run(
                    cmd, stdout=stdout, stderr=stderr, check=True, timeout=args.timeout
                )
            row.update(extract(json.loads(Path(str(stem) + ".json").read_text())))
            if case["domain"] == "gsm8k":
                predicted = answer_number(Path(str(stem) + ".txt").read_text())
                gold = answer_number(case["answer"])
                if gold is None:
                    raise ValueError("Invalid gold answer")
                row.update(predicted=predicted, gold=gold, correct=predicted == gold)
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            subprocess.SubprocessError,
        ) as exc:
            row["error"] = str(exc)
        row["wall_seconds"] = time.monotonic() - start
        rows.append(row)
        save()
        print(
            json.dumps(
                {
                    k: row[k]
                    for k in ("label", "tps", "wall_seconds", "error")
                    if k in row
                }
            ),
            flush=True,
        )
        if row.get("error") and phase != "grid":
            raise RuntimeError(row["error"])
        return row

    def grid(case):
        order = list(configs)
        rng.shuffle(order)
        current = {a: run(case, a, "grid") for a in order}
        for action in (GPU_AR, FIXED):
            if current[action].get("error"):
                raise RuntimeError(
                    f"Required grid baseline failed: {current[action]['label']}"
                )
        for action, row in current.items():
            ref = current[configs[action]["target_device"] + "-ar"]
            row["match_same_backend_ar"] = (
                not row.get("error")
                and not ref.get("error")
                and row["output_tokens"] == ref["output_tokens"]
            )
            gpu_ref = current[GPU_AR]
            row["match_gpu_ar"] = (
                not row.get("error")
                and not gpu_ref.get("error")
                and row["output_tokens"] == gpu_ref["output_tokens"]
            )
        if not current[FIXED]["match_same_backend_ar"]:
            save()
            raise ValueError("Fixed SSD baseline differs from GPU AR")
        pilot = next(r for r in rows if r["phase"] == "pilot" and r["id"] == case["id"])
        pilot["match_same_backend_ar"] = (
            pilot["output_tokens"] == current[GPU_AR]["output_tokens"][:48]
        )
        if not pilot["match_same_backend_ar"]:
            raise ValueError("Pilot differs from GPU AR")
        save()

    for action in (GPU_AR, FIXED):
        run(train[0], action, "warmup", tokens=32)
    for case in train:
        run(case, PILOT, "pilot", tokens=48)
        grid(case)
    model = fit(rows, [c["id"] for c in train])
    (out / "model.json").write_text(json.dumps(model, indent=2))
    print("FITTED", model["eligible"], "static", model["static_action"], flush=True)
    for case in test:
        pilot = run(case, PILOT, "pilot", tokens=48)
        start = time.perf_counter()
        decision = predict(model, pilot)
        decision["predictor_ms"] = (time.perf_counter() - start) * 1000
        decisions[case["id"]] = decision
        # Persist the decision BEFORE running any held-out action measurements.
        (out / "decisions.json").write_text(json.dumps(decisions, indent=2))
        print("PREDICT", case["id"], decision["action"], flush=True)
        grid(case)
    # Confirm frozen choices with randomized, interleaved repeated measurements.
    trials = [(c, rep) for c in code for rep in range(suite["repeats"])]
    trials += [(c, 0) for c in math_cases]
    rng.shuffle(trials)
    for case, rep in trials:
        order = [
            ("ar", GPU_AR),
            ("fixed", FIXED),
            ("selected", decisions[case["id"]]["action"]),
        ]
        rng.shuffle(order)
        for role, action in order:
            run(
                case,
                action,
                "confirm",
                tokens=512 if case["domain"] == "gsm8k" else case["tokens"],
                rep=rep,
                role=role,
            )
    save()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
