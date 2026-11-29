"""Check decision isolation and correctness gating without running models."""

import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from probe_adaptive import (
    FIXED,
    GPU_AR,
    configurations,
    confirmation_totals,
    extract,
    fit,
    predict,
    summarize,
)


class PredictorTests(unittest.TestCase):
    def setUp(self):
        self.pilot = dict(prompt_tokens=64, conditional_acceptance=0.8, hit_rate=0.7)
        self.rows = []
        for case in ("a", "b"):
            self.rows.append(
                dict(self.pilot, id=case, split="calibration", phase="pilot")
            )
            for action in configurations():
                self.rows.append(
                    dict(
                        id=case,
                        split="calibration",
                        phase="grid",
                        action=action,
                        match_same_backend_ar=True,
                        tps=50 if action == FIXED else 25,
                        tokens_per_round=2,
                        ms_per_round=40 if action == FIXED else 80,
                    )
                )

    def test_held_out_results_do_not_affect_model(self):
        expected = fit(self.rows, ["a", "b"])
        contamination = [dict(r, split="evaluation", tps=1000000) for r in self.rows]
        self.assertEqual(expected, fit(contamination + self.rows, ["a", "b"]))
        self.assertEqual(predict(expected, self.pilot)["action"], FIXED)

    def test_invalid_action_is_excluded_even_when_fast(self):
        action = "cpu-k4-f3"
        for row in self.rows:
            if row.get("action") == action:
                row.update(tps=1000000, ms_per_round=0.001, match_same_backend_ar=False)
        model = fit(self.rows, ["a", "b"])
        self.assertNotIn(action, model["eligible"])
        self.assertEqual(predict(model, self.pilot)["action"], FIXED)

    def test_small_predicted_gain_falls_back_to_ar(self):
        rows = copy.deepcopy(self.rows)
        for row in rows:
            if row.get("action") == FIXED:
                row["ms_per_round"] = 79
        self.assertEqual(predict(fit(rows, ["a", "b"]), self.pilot)["action"], GPU_AR)

    def test_observable_features_can_change_the_selected_action(self):
        rows = copy.deepcopy(self.rows)
        alternate = "vulkan-k4-f1"
        for row in rows:
            if row["phase"] == "pilot":
                row.update(
                    prompt_tokens=16 if row["id"] == "a" else 1024,
                    conditional_acceptance=0.95 if row["id"] == "a" else 0.1,
                    hit_rate=0.95 if row["id"] == "a" else 0.1,
                )
            elif row["id"] == "a" and row["action"] == alternate:
                row.update(tps=100, ms_per_round=20)
        model = fit(rows, ["a", "b"])
        for case, expected in (("a", alternate), ("b", FIXED)):
            pilot = next(r for r in rows if r["id"] == case and r["phase"] == "pilot")
            self.assertEqual(predict(model, pilot)["action"], expected)

    def test_distant_features_remain_finite(self):
        pilot = dict(self.pilot, prompt_tokens=10**100)
        decision = predict(fit(self.rows, ["a", "b"]), pilot)
        self.assertAlmostEqual(sum(decision["weights"]), 1)
        self.assertEqual(decision["action"], FIXED)

    def test_token_cap_does_not_count_an_unchecked_position(self):
        report = dict(
            rounds=[
                dict(tree_nodes=4, accepted=1, committed=1, wait_ms=0, verify_ms=2)
            ],
            output_tokens=[1, 2],
            prompt_tokens=[0],
            decode_tokens=1,
            decode_ms=2,
            decode_tokens_per_second=500,
            generation_ms=3,
            cache=dict(hit_rate=0),
            event_totals_ms={},
            overlap_ms=0,
        )
        self.assertEqual(extract(report)["conditional_acceptance"], 0.75)

    def test_unvalidated_grid_is_not_reported_as_finished(self):
        rows = [dict(phase="grid", id="test", action=a) for a in configurations()]
        summary = summarize(rows, {"test": dict(action=FIXED)}, {})
        self.assertEqual(summary["grid"], [])

    def test_failed_grid_baselines_do_not_crash_summary(self):
        rows = [dict(phase="pilot", id="test")]
        rows += [
            dict(
                phase="grid",
                id="test",
                action=a,
                label=a,
                match_same_backend_ar=False,
                error="failed",
            )
            for a in configurations()
        ]
        result = summarize(rows, {"test": dict(action=FIXED)}, {})
        self.assertEqual(result["grid"], [])
        self.assertEqual(len(result["errors"]), len(configurations()))
        for row in rows[1:]:
            row.pop("error")
            row["match_same_backend_ar"] = row["action"] != FIXED
        self.assertEqual(summarize(rows, {"test": dict(action=FIXED)}, {})["grid"], [])

    def test_confirmation_includes_custom_repeats_and_gates_mismatches(self):
        rows = [dict(phase="pilot", id="x", generation_ms=20, wall_seconds=0.02)]
        for rep in range(5):
            for role in ("ar", "fixed", "selected"):
                rows.append(
                    dict(
                        phase="confirm",
                        id="x",
                        repeat=rep,
                        domain="code",
                        role=role,
                        action=GPU_AR if role == "ar" else FIXED,
                        tps=100,
                        decode_tokens=10,
                        decode_ms=100,
                        generation_ms=100,
                        wall_seconds=0.1,
                        output_tokens=[2 if rep == 4 and role == "selected" else 1],
                    )
                )
        result = summarize(rows, {"x": dict(action=FIXED)}, {})
        self.assertEqual(len(result["confirmation"]), 5)
        self.assertEqual(result["confirmation_totals"]["code"]["pairs"], 5)
        self.assertIsNone(result["confirmation"][-1]["selected_vs_ar"])
        self.assertIsNone(result["confirmation_totals"]["code"]["selected_vs_ar"])

    def test_confirmation_pools_tokens_and_charges_every_pilot(self):
        rows = [dict(phase="pilot", id="x", generation_ms=20, wall_seconds=0.02)]
        pairs = []
        for rep, tokens, ms in ((0, 10, 100), (1, 90, 900)):
            pairs.append(dict(id="x", repeat=rep, domain="code", match_gpu_ar=True))
            for role in ("ar", "fixed", "selected"):
                duration = 50 if rep == 0 and role == "selected" else ms
                rows.append(
                    dict(
                        phase="confirm",
                        id="x",
                        repeat=rep,
                        domain="code",
                        role=role,
                        decode_tokens=tokens,
                        decode_ms=duration,
                        generation_ms=duration,
                        wall_seconds=duration / 1000,
                    )
                )
        result = confirmation_totals(rows, pairs)["code"]
        self.assertAlmostEqual(result["selected"]["pooled_tps"], 100000 / 950)
        self.assertAlmostEqual(result["charged_generation_vs_fixed"], 1000 / 990)
        self.assertEqual(result["pilot_generation_ms"], 40)
        pairs[0]["match_gpu_ar"] = False
        self.assertIsNone(confirmation_totals(rows, pairs)["code"]["selected_vs_fixed"])


if __name__ == "__main__":
    unittest.main()
