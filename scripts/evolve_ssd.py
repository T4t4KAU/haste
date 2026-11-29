#!/usr/bin/env python3
"""Budgeted offline evolutionary tuning, with measured fitness and AR validation.

Each scenario is tuned independently. Search/finalist results are tuning data,
not held-out prediction or online adaptation. No third-party Python dependency.
"""

import argparse
import hashlib
import itertools
import json
import math
import os
import platform
import random
import statistics
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

from benchmark_domains import answer_number
from probe_adaptive import extract
from ssd_tuning import AR, FIXED, GENES, STATIC, ar_options, create_search, space

# Compatibility exports for callers of earlier standalone runner versions.
from ssd_tuning import Candidate as Candidate
from ssd_tuning import initial_population as initial_population
from ssd_tuning import offspring as offspring


def pooled(rows):
    if not rows or any(
        r.get("error")
        or any(
            isinstance(r.get(field), bool)
            or not isinstance(r.get(field), (int, float))
            or not math.isfinite(r[field])
            or r[field] <= 0
            for field in ("decode_tokens", "decode_ms")
        )
        for r in rows
    ):
        return None
    rate = (
        1000 * sum(r["decode_tokens"] for r in rows) / sum(r["decode_ms"] for r in rows)
    )
    return rate if math.isfinite(rate) and rate > 0 else None


def fitness(rows, references, expected_ids):
    """Fail closed on missing cases, failed runs, or different greedy outputs."""
    ids = [r["id"] for r in rows]
    if (
        not expected_ids
        or len(set(expected_ids)) != len(expected_ids)
        or len(ids) != len(expected_ids)
        or set(ids) != set(expected_ids)
        or set(references) != set(expected_ids)
    ):
        return None
    if any(
        r.get("match_same_backend_ar") is not True or r.get("match_gpu_ar") is not True
        for r in rows
    ):
        return None
    ref = [references[i] for i in expected_ids]
    rate, baseline = pooled(rows), pooled(ref)
    if not rate or not baseline:
        return None
    ratio = rate / baseline
    return math.log(ratio) if math.isfinite(ratio) and ratio > 0 else None


def rank_finalists(rows, actions, case_ids, repeats):
    """Rank by mean paired log speedup minus one SE; heuristic, not a CI."""
    if repeats < 1:
        raise ValueError("Confirmation requires at least one repeat")
    results = {}
    for action in actions:
        log_ratios, selected = [], []
        for rep in range(repeats):
            block = [r for r in rows if r["repeat"] == rep]
            controls = [r for r in block if r["action"] == AR]
            refs = {r["id"]: r for r in controls}
            current = [r for r in block if r["action"] == action]
            if (
                len(controls) != len(case_ids)
                or set(refs) != set(case_ids)
                or any(
                    r.get("match_same_backend_ar") is not True
                    or r.get("match_gpu_ar") is not True
                    for r in controls
                )
            ):
                break
            score = fitness(current, refs, case_ids)
            if score is None:
                break
            log_ratios.append(score)
            selected.extend(current)
        if len(log_ratios) != repeats:
            results[action] = dict(eligible=False)
            continue
        se = statistics.stdev(log_ratios) / math.sqrt(repeats) if repeats > 1 else 0
        mean = statistics.mean(log_ratios)
        results[action] = dict(
            eligible=True,
            pooled_tps=pooled(selected),
            log_speedups=log_ratios,
            geometric_speedup=math.exp(mean),
            log_standard_error=se,
            robust_score=mean - se,
            generation_ms=sum(r["generation_ms"] for r in selected),
            wall_seconds=sum(r["wall_seconds"] for r in selected),
            math_correct=sum(r.get("correct", False) for r in selected),
            runs=len(selected),
        )
    eligible = [a for a in actions if results[a]["eligible"]]
    best = max(eligible, key=lambda a: results[a]["robust_score"]) if eligible else None
    return dict(best=best, actions=results)


def snapshot():
    state = dict(load_average=list(os.getloadavg()))
    try:
        mem = dict(
            line.split(":", 1)
            for line in Path("/proc/meminfo").read_text().splitlines()
        )
        state.update({k: int(mem[k].split()[0]) for k in ("MemAvailable", "SwapFree")})
    except (OSError, KeyError, ValueError):
        pass
    return state


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


class Experiment:
    def __init__(self, args, out):
        self.args, self.out, self.rows = args, out, []

    def run(self, scenario, case, action, phase, generation=0, rep=0):
        key = action if isinstance(action, str) else action.key
        options = (
            ar_options(action.removesuffix("-ar"))
            if isinstance(action, str)
            else action.options()
        )
        label = f"{len(self.rows):04d}-{scenario}-{phase}-g{generation}-r{rep}-{case['id']}-{key}"
        stem = self.out / label
        prompt = Path(str(stem) + ".prompt.txt")
        prompt.write_text(case["prompt"])
        cmd = [
            self.args.binary,
            "--target",
            self.args.target,
            "--draft",
            self.args.draft,
            "--prompt-file",
            str(prompt),
            "--tokens",
            str(case["tokens"]),
            "--json",
            str(stem) + ".json",
        ]
        for k, v in options.items():
            cmd.extend(["--" + k.replace("_", "-"), str(v)])
        row = dict(
            label=label,
            scenario=scenario,
            id=case["id"],
            action=key,
            phase=phase,
            generation=generation,
            repeat=rep,
            command=cmd,
            before=snapshot(),
        )
        print("RUN", label, flush=True)
        start = time.monotonic()
        try:
            with (
                open(str(stem) + ".txt", "w") as stdout,
                open(str(stem) + ".log", "w") as stderr,
            ):
                subprocess.run(
                    cmd,
                    stdout=stdout,
                    stderr=stderr,
                    check=True,
                    timeout=self.args.timeout,
                )
            report = json.loads(Path(str(stem) + ".json").read_text())
            row.update(extract(report))
            if not math.isfinite(row["tps"]) or row["tps"] <= 0:
                raise ValueError("Nonpositive/nonfinite throughput")
            row["cap_hit"] = len(row["output_tokens"]) >= case["tokens"]
            if "answer" in case:
                gold = answer_number(case["answer"])
                if gold is None:
                    raise ValueError("Invalid gold answer")
                answer = answer_number(Path(str(stem) + ".txt").read_text())
                row.update(correct=answer == gold, predicted=answer, gold=gold)
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            subprocess.SubprocessError,
        ) as exc:
            row["error"] = str(exc)
        row.update(wall_seconds=time.monotonic() - start, after=snapshot())
        self.rows.append(row)
        self.save()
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
        return row

    def save(self):
        write_json(self.out / "runs.json", self.rows)


def check(row, own, gpu):
    for name, ref in (("match_same_backend_ar", own), ("match_gpu_ar", gpu)):
        row[name] = (
            not row.get("error")
            and not ref.get("error")
            and row["output_tokens"] == ref["output_tokens"]
        )


def tune(experiment, name, cases, args, rng):
    out = experiment.out
    ids = [c["id"] for c in cases]
    search = create_search(
        rng,
        population_size=args.population,
        budget=args.budget,
        offspring_size=args.offspring,
    )
    records, generations = {}, []
    batch = search.ask()
    cpu_refs, gpu_reference_tokens = {}, {}
    start = time.monotonic()
    while batch is not None:
        generation = batch.generation
        pending, lineage = batch.candidates, batch.lineage
        # Each generation has contemporaneous AR controls. Reference output is
        # required to stay stable, rather than silently changing the target task.
        refs = {}
        for case in cases:
            ref = experiment.run(name, case, AR, "control", generation)
            if ref.get("error"):
                raise RuntimeError(f"AR control failed: {ref['label']}")
            tokens = gpu_reference_tokens.setdefault(case["id"], ref["output_tokens"])
            if ref["output_tokens"] != tokens:
                raise RuntimeError("GPU AR output changed between generations")
            refs[case["id"]] = ref
        if any(c.device == "cpu" for c in pending):
            for case in cases:
                if case["id"] not in cpu_refs:
                    ref = experiment.run(name, case, "cpu-ar", "reference", generation)
                    if ref.get("error"):
                        raise RuntimeError(f"CPU AR reference failed: {ref['label']}")
                    cpu_refs[case["id"]] = ref
        jobs = list(itertools.product(pending, cases))
        rng.shuffle(jobs)
        measured = {c: [] for c in pending}
        for candidate, case in jobs:
            row = experiment.run(name, case, candidate, "search", generation)
            gpu = refs[case["id"]]
            check(
                row, gpu if candidate.device == "vulkan" else cpu_refs[case["id"]], gpu
            )
            measured[candidate].append(row)
        scores = {}
        for candidate in pending:
            value = fitness(measured[candidate], refs, ids)
            scores[candidate] = value
            records[candidate.key] = dict(
                genes=asdict(candidate),
                options=candidate.options(),
                fitness=value,
                pooled_tps=pooled(measured[candidate]),
                generation=generation,
                lineage=lineage[candidate.key],
                eligible=value is not None,
                labels=[r["label"] for r in measured[candidate]],
            )
        # Elitist survivor selection. A candidate is measured only once in search;
        # independent confirmation later is essential to correct winner noise.
        search.tell(scores)
        population = search.population
        generations.append(
            dict(
                generation=generation,
                evaluated=[c.key for c in pending],
                survivors=[c.key for c in population],
                best=search.best.key if search.best is not None else None,
                elapsed_seconds=time.monotonic() - start,
            )
        )
        write_json(
            out / f"{name}-search.json",
            dict(candidates=records, generations=generations),
        )
        experiment.save()
        print(
            "GENERATION", name, generation, "best", generations[-1]["best"], flush=True
        )
        if search.evaluated_count >= args.budget or (
            args.max_search_seconds
            and time.monotonic() - start >= args.max_search_seconds
        ):
            break
        batch = search.ask()
    search_seconds = time.monotonic() - start
    ranked = search.ranked()
    candidates = list(dict.fromkeys([FIXED, STATIC] + ranked[: args.finalists]))
    # Freeze the shortlist BEFORE collecting repeated confirmation measurements.
    actions = [AR] + candidates
    write_json(
        out / f"{name}-shortlist.json",
        dict(
            actions=[a if isinstance(a, str) else a.key for a in actions],
            search_seconds=search_seconds,
            unique_candidates=search.evaluated_count,
            reason="Top search finalists plus fixed K2/F1, static K4/F1, and GPU AR anchors",
        ),
    )
    confirm_start = len(experiment.rows)
    for rep in range(args.repeats):
        jobs = list(itertools.product(actions, cases))
        rng.shuffle(jobs)
        block = [
            experiment.run(name, case, action, "confirm", rep=rep)
            for action, case in jobs
        ]
        refs = {r["id"]: r for r in block if r["action"] == AR}
        for row in block:
            gpu = refs[row["id"]]
            if (
                gpu.get("error")
                or gpu["output_tokens"] != gpu_reference_tokens[row["id"]]
            ):
                raise RuntimeError("Confirmation GPU AR failed or changed output")
            own = cpu_refs[row["id"]] if row["action"].startswith("cpu-") else gpu
            check(row, own, gpu)
        experiment.save()
    confirm = experiment.rows[confirm_start:]
    result = rank_finalists(
        confirm,
        [a if isinstance(a, str) else a.key for a in actions],
        ids,
        args.repeats,
    )
    result.update(
        search_seconds=search_seconds,
        unique_candidates=search.evaluated_count,
        cases=ids,
        confirmation_seconds=sum(r["wall_seconds"] for r in confirm),
        note="Tuned and confirmed on these same prompts; no held-out or global-optimum claim. "
        "Robust score = mean paired log throughput ratio minus one standard error; not a confidence bound. "
        "Strict GPU AR token equality is required even for CPU placement.",
    )
    best = result["best"]
    if best is None:
        raise RuntimeError("No candidate passed confirmation, including GPU AR")
    result["best_options"] = (
        ar_options("vulkan")
        if best == AR
        else next(c.options() for c in candidates if c.key == best)
    )
    if best:
        winner = result["actions"][best]
        fixed = result["actions"][FIXED.key]
        savings = (
            (fixed["generation_ms"] - winner["generation_ms"])
            / (len(cases) * args.repeats)
            if fixed["eligible"]
            else 0
        )
        result["estimated_requests_to_amortize_tuning_wall"] = (
            math.ceil(
                (search_seconds + result["confirmation_seconds"]) * 1000 / savings
            )
            if savings > 0
            else None
        )
    write_json(out / f"{name}-best.json", result)
    print("BEST", name, best, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "target", "draft", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--code-suite", default="benchmarks/code-primary.json")
    parser.add_argument(
        "--math-sample", help="Optional math tuning sample (not held-out evaluation)"
    )
    parser.add_argument("--math-count", type=int, default=2)
    parser.add_argument(
        "--budget", type=int, default=12, help="Unique SSD candidates per scenario"
    )
    parser.add_argument("--population", type=int, default=6)
    parser.add_argument("--offspring", type=int, default=3)
    parser.add_argument("--finalists", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--timeout", type=float, default=240)
    parser.add_argument(
        "--max-search-seconds",
        type=float,
        default=0,
        help="Per scenario; checked between generations; 0 = unlimited",
    )
    args = parser.parse_args()
    if not (6 <= args.population <= args.budget <= len(space())):
        parser.error("Require 6 <= population <= budget <= search space size")
    if min(args.offspring, args.finalists, args.math_count) < 1 or args.repeats < 2:
        parser.error(
            "Positive offspring/finalists/math-count and at least two repeats required"
        )
    if (
        not math.isfinite(args.timeout)
        or not math.isfinite(args.max_search_seconds)
        or args.timeout <= 0
        or args.max_search_seconds < 0
    ):
        parser.error("Invalid time limit")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "manifest.json").exists() or (out / "runs.json").exists():
        raise ValueError(
            "Use a fresh output directory; previous evidence is never overwritten"
        )
    suite = json.loads(Path(args.code_suite).read_text())
    scenarios = dict(code=[dict(c, tokens=suite["tokens"]) for c in suite["cases"]])
    if args.math_sample:
        math_cases = json.loads(Path(args.math_sample).read_text())[: args.math_count]
        scenarios["gsm8k"] = [
            dict(c, id=f"gsm8k_{c['id']}", tokens=512) for c in math_cases
        ]
    for cases in scenarios.values():
        if not cases or len({c["id"] for c in cases}) != len(cases):
            raise ValueError("Each scenario needs distinct, nonempty cases")
        for case in cases:
            if not case["id"].replace("_", "").isalnum():
                raise ValueError(
                    "Case IDs must be filename-safe alphanumeric/underscore"
                )
    source_files = [
        Path(__file__),
        Path(__file__).with_name("probe_adaptive.py"),
        Path(__file__).with_name("benchmark_domains.py"),
        Path(__file__).with_name("ssd_tuning.py"),
        Path(__file__).resolve().parents[1] / "python/haste_tuning/__init__.py",
        Path(__file__).resolve().parents[1] / "python/haste_tuning/evolution.py",
        Path(__file__).resolve().parents[1] / "python/pyproject.toml",
    ]
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files}
    write_json(
        out / "manifest.json",
        dict(
            arguments=vars(args),
            scenarios=scenarios,
            gene_space=GENES,
            space_size=len(space()),
            sources=hashes,
            binary_sha256=hashlib.sha256(Path(args.binary).read_bytes()).hexdigest(),
            environment=dict(
                platform=platform.platform(),
                python=platform.python_version(),
                initial=snapshot(),
            ),
            baseline=AR,
            equality="strict GPU AR; also same-backend AR",
            metric="pooled decode tokens/time",
            scope="Offline workload-specific tuning. Gold answers are scored only, never search features/fitness.",
        ),
    )
    for p in source_files:
        (out / ("source-" + p.name)).write_bytes(p.read_bytes())
    experiment = Experiment(args, out)
    rng = random.Random(args.seed)
    for action in (AR, FIXED):
        row = experiment.run(
            "code", dict(scenarios["code"][0], tokens=32), action, "warmup"
        )
        if row.get("error"):
            raise RuntimeError(row["error"])
    results = {}
    for name, cases in scenarios.items():
        results[name] = tune(experiment, name, cases, args, rng)
        write_json(out / "summary.json", results)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
