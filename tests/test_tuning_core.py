"""Portable search contract, independent of SSD fields, CLI or accelerator APIs."""

import random
import sys
import unittest
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from haste_tuning import DiscreteSpace, EvolutionSearch


class Config(NamedTuple):
    tile: int
    workers: int
    precision: str = "fp32"


def make_space():
    return DiscreteSpace(
        dict(tile=(1, 2, 4, 8), workers=(1, 2, 4), precision=("fp32",)),
        factory=Config,
        encode=lambda c: c._asdict(),
        key=lambda c: f"{c.tile}/{c.workers}/{c.precision}",
        valid=lambda c: c.tile * c.workers <= 8,
    )


def make_search(**overrides):
    options = dict(population_size=2, budget=7, offspring_size=3, rng=random.Random(42))
    options.update(overrides)
    return EvolutionSearch(make_space(), **options)


class PortableSearchTests(unittest.TestCase):
    def test_other_gene_names_constraints_singleton_axis_and_partial_last_batch(self):
        search = make_search()
        seen, sizes = set(), []
        while (batch := search.ask()) is not None:
            self.assertEqual(batch.generation, len(sizes))
            sizes.append(len(batch.candidates))
            self.assertFalse(seen.intersection(batch.candidates))
            seen.update(batch.candidates)
            for c in batch.candidates:
                self.assertLessEqual(c.tile * c.workers, 8)
                self.assertEqual(c.precision, "fp32")
            search.tell({c: c.tile + c.workers / 10 for c in batch.candidates})
        self.assertEqual(sizes, [2, 3, 2])
        self.assertEqual(search.evaluated_count, 7)
        self.assertEqual(search.best, max(seen, key=lambda c: c.tile + c.workers / 10))
        self.assertEqual(set(search.ranked()), seen)
        self.assertIsNone(search.ask())

    def test_pending_batch_is_idempotent_detached_and_tell_does_not_draw_rng(self):
        rng = random.Random(123)
        search = make_search(rng=rng)
        batch = search.ask()
        state = rng.getstate()
        self.assertEqual(search.ask(), batch)
        self.assertEqual(rng.getstate(), state)
        batch.lineage.clear()
        self.assertEqual(len(search.ask().lineage), 2)
        search.tell({c: 1 for c in batch.candidates})
        self.assertEqual(rng.getstate(), state)
        self.assertEqual(search.evaluated_count, 2)

    def test_tell_rejects_bad_input_atomically_and_can_be_retried(self):
        search = make_search()
        with self.assertRaises(RuntimeError):
            search.tell({})
        batch = search.ask()
        a, b = batch.candidates
        invalid = [
            {},
            {a: 1},
            {a: 1, b: 2, Config(100, 100): 3},
            *(
                {a: 1, b: bad}
                for bad in (float("nan"), float("inf"), -float("inf"), True, "2")
            ),
        ]
        for scores in invalid:
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                search.tell(scores)
            self.assertEqual(search.evaluated_count, 0)
            self.assertEqual(search.ask(), batch)
            self.assertIsNone(search.best)
        search.tell({a: None, b: -100})
        self.assertEqual(search.evaluated_count, 2)
        self.assertEqual(search.ranked(), [b])
        with self.assertRaises(RuntimeError):
            search.tell({a: 1, b: 2})

    def test_rejected_candidates_consume_budget_but_never_win(self):
        search = make_search(budget=len(make_space()))
        evaluated = []
        while (batch := search.ask()) is not None:
            evaluated.extend(batch.candidates)
            search.tell({c: None for c in batch.candidates})
            self.assertIsNone(search.best)
            self.assertEqual(search.ranked(), [])
        self.assertEqual(set(evaluated), set(make_space().candidates))
        self.assertEqual(len(evaluated), len(set(evaluated)))

    def test_equal_fitness_is_ordered_by_key_not_hash_or_tell_mapping_order(self):
        search = make_search(budget=len(make_space()))
        while (batch := search.ask()) is not None:
            search.tell({c: 1 for c in reversed(batch.candidates)})
        expected = sorted(search.space.candidates, key=search.space.key)
        self.assertEqual(search.ranked(), expected)
        self.assertEqual(search.population, tuple(expected[:2]))

    def test_seeded_runs_have_identical_candidates_lineage_and_ranking(self):
        def run():
            search = make_search()
            batches = []
            while (batch := search.ask()) is not None:
                batches.append(batch)
                search.tell({c: -abs(c.tile - 4) for c in batch.candidates})
            return batches, search.ranked()

        self.assertEqual(run(), run())

    def test_single_feasible_candidate_and_seed_validation(self):
        space = DiscreteSpace(
            dict(tile=(1,), workers=(1,), precision=("fp32",)),
            factory=Config,
            encode=lambda c: c._asdict(),
            key=str,
        )
        search = EvolutionSearch(space, population_size=1, budget=1, offspring_size=1)
        self.assertEqual(search.ask().candidates, (Config(1, 1),))
        search.tell({Config(1, 1): 0})
        self.assertIsNone(search.ask())
        self.assertEqual(search.best, Config(1, 1))
        with self.assertRaises(ValueError):
            make_search(seeds=[Config(8, 4)])
        search = make_search(seeds=[Config(4, 1), Config(4, 1)])
        self.assertEqual(search.ask().candidates[0], Config(4, 1))
        self.assertEqual(len(set(search.ask().candidates)), 2)

    def test_bad_budgets_and_spaces_fail_before_measurement(self):
        for options in (
            dict(budget=0),
            dict(budget=100),
            dict(population_size=0),
            dict(population_size=8),
            dict(offspring_size=0),
            dict(budget=1.5),
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                make_search(**options)
        defaults = dict(factory=Config, encode=lambda c: c._asdict(), key=str)
        for axes in ({}, dict(tile=(), workers=(1,)), dict(tile=(1, 1), workers=(1,))):
            with self.assertRaises(ValueError):
                DiscreteSpace(axes, **defaults)
        axes = dict(tile=(1, 2), workers=(1,), precision=("fp32",))
        with self.assertRaises(ValueError):
            DiscreteSpace(axes, **defaults, valid=lambda _: False)
        with self.assertRaises(ValueError):
            DiscreteSpace(axes, **dict(defaults, key=lambda _: "same"))
        with self.assertRaises(ValueError):
            DiscreteSpace(axes, **dict(defaults, encode=lambda _: {}))


if __name__ == "__main__":
    unittest.main()
