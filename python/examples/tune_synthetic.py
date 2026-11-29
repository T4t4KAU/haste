"""Runnable portability example with synthetic costs, not a hardware benchmark.

From the repository: PYTHONPATH=python python3 python/examples/tune_synthetic.py
Or install ./python, then run this file from any working directory.
"""

import random
from typing import NamedTuple

from haste_tuning import DiscreteSpace, EvolutionSearch


class Config(NamedTuple):
    tile: int
    workers: int


def evaluate(config):
    # Replace with configure -> warm up -> measure -> validate on the new device.
    # Return None for failed/incorrect runs. Higher finite scores are better.
    latency = 1 + (config.tile - 4) ** 2 + (config.workers - 2) ** 2
    return -latency


def main():
    space = DiscreteSpace(
        dict(tile=(1, 2, 4, 8), workers=(1, 2, 4)),
        factory=Config,
        encode=lambda c: c._asdict(),
        key=lambda c: f"tile{c.tile}-workers{c.workers}",
        valid=lambda c: c.tile * c.workers <= 16,
    )
    search = EvolutionSearch(
        space,
        population_size=3,
        budget=9,
        offspring_size=2,
        seeds=[Config(1, 1)],
        rng=random.Random(42),
    )
    while (batch := search.ask()) is not None:
        search.tell({config: evaluate(config) for config in batch.candidates})
        print("generation", batch.generation, "best measured", search.best)
    print(
        "evaluated", search.evaluated_count, "of", len(space), "feasible configurations"
    )
    # In a real benchmark, independently remeasure search.ranked()[:N] alongside
    # a baseline before deployment; selection alone does not correct timing noise.


if __name__ == "__main__":
    main()
