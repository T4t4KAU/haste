"""Search constraints, measurement validity, and noise-aware finalist selection."""

import json
import random
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evolve_ssd import (
    AR,
    Candidate,
    Experiment,
    fitness,
    initial_population,
    offspring,
    rank_finalists,
    space,
    tune,
)
from ssd_tuning import create_search


def row(case="a", action=AR, rep=0, ms=100, tokens=100, valid=True):
    return dict(
        id=case,
        action=action,
        repeat=rep,
        decode_tokens=tokens,
        decode_ms=ms,
        generation_ms=ms + 10,
        wall_seconds=ms / 1000 + 1,
        match_same_backend_ar=valid,
        match_gpu_ar=valid,
    )


class EvolutionTests(unittest.TestCase):
    def test_failed_report_is_persisted_without_nonfinite_metrics(self):
        reports = [
            None,
            {},
            dict(decode_ms=float("nan")),
            dict(
                decode_ms=1,
                decode_tokens_per_second=1,
                generation_ms=1,
                decode_tokens=0,
            ),
            dict(
                decode_ms=1,
                decode_tokens_per_second=1,
                generation_ms=1,
                decode_tokens=1,
                cache=dict(hit_rate=float("inf")),
            ),
        ]
        for report in reports:
            with self.subTest(report=report), TemporaryDirectory() as directory:
                args = SimpleNamespace(
                    binary="unused", target="target", draft="draft", timeout=1
                )
                experiment = Experiment(args, Path(directory))

                def fake_run(command, **kwargs):
                    Path(command[command.index("--json") + 1]).write_text(
                        json.dumps(report)
                    )

                with patch("evolve_ssd.subprocess.run", side_effect=fake_run):
                    measured = experiment.run(
                        "code", dict(id="a", prompt="x", tokens=4), AR, "search"
                    )
                self.assertTrue(measured.get("error"))
                self.assertNotIn("tps", measured)
                saved = json.loads((Path(directory) / "runs.json").read_text())
                self.assertEqual(saved, [measured])

    def test_invalid_metrics_and_missing_controls_are_ineligible(self):
        refs = {"a": row()}
        for field in ("decode_tokens", "decode_ms"):
            for value in (0, -1, float("nan"), float("inf"), None, True):
                bad = dict(row(), **{field: value})
                with self.subTest(field=field, value=value):
                    self.assertIsNone(fitness([bad], refs, ["a"]))
                    self.assertIsNone(fitness([row()], {"a": bad}, ["a"]))
        self.assertIsNone(fitness([row()], {}, ["a"]))
        self.assertIsNone(fitness([row(), row()], refs, ["a", "a"]))

    def test_duplicate_control_rejects_entire_confirmation_block(self):
        rows = [row(rep=rep) for rep in range(3)]
        rows += [row(action="fast", rep=rep, ms=1) for rep in range(3)]
        rows.append(row(rep=0, ms=500))
        result = rank_finalists(rows, [AR, "fast"], ["a"], 3)
        self.assertIsNone(result["best"])
        self.assertFalse(result["actions"]["fast"]["eligible"])

    def test_unvalidated_control_cannot_support_a_winning_candidate(self):
        rows = [row(rep=rep, valid=rep != 1) for rep in range(3)]
        rows += [row(action="fast", rep=rep, ms=1) for rep in range(3)]
        self.assertIsNone(rank_finalists(rows, [AR, "fast"], ["a"], 3)["best"])

    def test_extracted_search_matches_pre_refactor_golden_trajectory(self):
        fixture = json.loads(
            (Path(__file__).parent / "fixtures/ssd-evolution-v1.json").read_text()
        )
        rng = random.Random(fixture["seed"])
        search = create_search(
            rng,
            population_size=fixture["population"],
            budget=fixture["budget"],
            offspring_size=fixture["offspring"],
        )
        for generation, expected in enumerate(fixture["batches"]):
            batch = search.ask()
            self.assertEqual(batch.generation, generation)
            self.assertEqual([c.key for c in batch.candidates], expected["evaluated"])
            self.assertEqual(batch.lineage, expected["lineage"])
            search.tell({c: expected["scores"][c.key] for c in batch.candidates})
            self.assertEqual([c.key for c in search.population], expected["survivors"])
        self.assertIsNone(search.ask())
        self.assertEqual([c.key for c in search.ranked()], fixture["ranked"])
        self.assertEqual(rng.random(), fixture["next_rng_draw"])

    def test_complete_tuning_keeps_budget_and_rejects_fast_wrong_output(self):
        class FakeExperiment:
            def __init__(self, out):
                self.out, self.rows = Path(out), []

            def save(self):
                pass

            def run(self, scenario, case, action, phase, generation=0, rep=0):
                # CPU output is valid on its own backend, but not the GPU contract.
                cpu = action == "cpu-ar" or (
                    isinstance(action, Candidate) and action.device == "cpu"
                )
                wrong = isinstance(action, Candidate) and action.f > 1
                ms = 100
                if isinstance(action, Candidate):
                    optimum = 4 if scenario == "code" else 2
                    ms = 50 + abs(action.k - optimum) * 10 + abs(action.threads - 8)
                    if cpu or wrong:
                        ms = 1
                result = row(
                    case["id"],
                    action if isinstance(action, str) else action.key,
                    rep,
                    ms,
                )
                result.update(
                    output_tokens=[2 if cpu else 3 if wrong else 1],
                    label=str(len(self.rows)),
                    scenario=scenario,
                    phase=phase,
                    generation=generation,
                )
                self.rows.append(result)
                return result

        args = SimpleNamespace(
            population=6,
            budget=9,
            offspring=3,
            finalists=2,
            repeats=3,
            max_search_seconds=0,
        )
        with TemporaryDirectory() as directory:
            experiment = FakeExperiment(directory)
            for name, expected in (
                ("code", "vulkan-k4-f1-t8"),
                ("math", "vulkan-k2-f1-t8"),
            ):
                result = tune(
                    experiment, name, [{"id": "a"}, {"id": "b"}], args, random.Random(7)
                )
                self.assertEqual(result["unique_candidates"], 9)
                self.assertEqual(result["best"], expected)
                measured = [
                    r
                    for r in experiment.rows
                    if r["scenario"] == name and r["phase"] == "search"
                ]
                self.assertEqual(len(measured), 18)
                self.assertTrue(
                    any(
                        r["match_same_backend_ar"] and not r["match_gpu_ar"]
                        for r in measured
                    )
                )
                self.assertTrue((Path(directory) / f"{name}-shortlist.json").exists())

    def test_space_and_thread_mapping_respect_runtime_constraints(self):
        candidates = space()
        self.assertEqual(len(candidates), 144)
        self.assertEqual(len(set(candidates)), 144)
        for candidate in candidates:
            options = candidate.options()
            self.assertLessEqual(options["depth"], options["nodes"])
            self.assertLessEqual(
                2 + (options["fanout"] + 2) * (options["nodes"] + 1), 256
            )
            self.assertEqual(options["vulkan_kernels"], "accurate")
            cpu_role = "threads" if candidate.device == "cpu" else "draft_threads"
            self.assertEqual(options[cpu_role], candidate.threads)
        self.assertFalse(Candidate(k=32).valid())

    def test_evolution_exhausts_space_without_duplicate_or_invalid_evaluations(self):
        rng = random.Random(4)
        population = initial_population(rng, 6)
        seen = set(population)
        scores = {c: -abs(c.k - 3) - abs(c.f - 2) for c in population}
        kinds = set()
        while len(seen) < len(space()):
            children, lineage = offspring(rng, population, scores, seen, 7)
            self.assertTrue(children)
            self.assertFalse(seen.intersection(children))
            self.assertEqual(len(children), len(set(children)))
            self.assertTrue(all(c.valid() for c in children))
            kinds.update(v["kind"] for v in lineage.values())
            seen.update(children)
            scores.update({c: -abs(c.k - 3) - abs(c.f - 2) for c in children})
            population = sorted(seen, key=lambda c: (-scores[c], c.key))[:6]
        self.assertEqual(len(seen), 144)
        self.assertEqual(kinds, {"crossover_mutation", "random_immigrant"})
        self.assertEqual(offspring(rng, population, scores, seen, 7), ([], {}))

    def test_seed_reproduces_search_trajectory(self):
        def run():
            rng = random.Random(91)
            pop = initial_population(rng, 6)
            scores = {c: c.k / c.f for c in pop}
            return offspring(rng, pop, scores, set(pop), 6)

        self.assertEqual(run(), run())

    def test_fitness_pools_time_instead_of_averaging_rates(self):
        refs = {"a": row("a", ms=200), "b": row("b", ms=200)}
        measured = [row("a", ms=10), row("b", ms=390)]
        self.assertAlmostEqual(fitness(measured, refs, ["a", "b"]), 0)

    def test_incorrect_fast_run_or_missing_case_cannot_win(self):
        refs = {"a": row("a"), "b": row("b")}
        self.assertIsNone(
            fitness([row("a", ms=1, valid=False), row("b")], refs, ["a", "b"])
        )
        self.assertIsNone(fitness([row("a")], refs, ["a", "b"]))
        self.assertIsNone(fitness([row("a"), row("a")], refs, ["a", "b"]))
        cpu = row("a", ms=1)
        cpu["match_gpu_ar"] = False
        self.assertIsNone(fitness([cpu, row("b")], refs, ["a", "b"]))

    def test_confirmation_penalizes_one_lucky_fast_run(self):
        rows = []
        for rep, noisy_ms in enumerate((10, 150, 150)):
            rows.extend(
                [
                    row(action=AR, rep=rep),
                    row(action="steady", rep=rep, ms=80),
                    row(action="noisy", rep=rep, ms=noisy_ms),
                ]
            )
        result = rank_finalists(rows, [AR, "steady", "noisy"], ["a"], 3)
        self.assertEqual(result["best"], "steady")
        self.assertGreater(result["actions"]["noisy"]["pooled_tps"], 0)
        self.assertGreater(result["actions"]["noisy"]["log_standard_error"], 0)

    def test_confirmation_rejects_missing_repeat_and_falls_back_to_ar(self):
        rows = [row(rep=rep) for rep in range(3)]
        rows.extend(row(action="incomplete", rep=rep, ms=1) for rep in range(2))
        rows.extend(
            row(action="bad", rep=rep, ms=1, valid=rep != 2) for rep in range(3)
        )
        result = rank_finalists(rows, [AR, "incomplete", "bad"], ["a"], 3)
        self.assertEqual(result["best"], AR)
        self.assertFalse(result["actions"]["incomplete"]["eligible"])
        self.assertFalse(result["actions"]["bad"]["eligible"])


if __name__ == "__main__":
    unittest.main()
