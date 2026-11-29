"""CPU/Vulkan SSD search-space adapter for the current haste-cli benchmark.

Hardware/runtime policy belongs here, not in haste_tuning. New backends can
supply their own candidate type, axes, constraints, seeds and CLI mapping.
"""

import sys
from dataclasses import asdict, dataclass
from pathlib import Path

# Preserve direct checkout execution without requiring a package installation.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from haste_tuning import DiscreteSpace, EvolutionSearch

GENES = dict(
    device=("vulkan", "cpu"), k=(1, 2, 3, 4, 6, 8), f=(1, 2, 3, 4), threads=(4, 8, 16)
)


@dataclass(frozen=True)
class Candidate:
    device: str = "vulkan"
    k: int = 2
    f: int = 1
    threads: int = 8

    @property
    def key(self):
        return f"{self.device}-k{self.k}-f{self.f}-t{self.threads}"

    def valid(self):
        return (
            all(getattr(self, name) in values for name, values in GENES.items())
            and self.k <= 16
            and 2 + (self.f + 2) * (16 + 1) <= 256
            and self.f * 4 <= 512
        )

    def options(self):
        gpu = self.device == "vulkan"
        return dict(
            mode="ssd",
            target_device=self.device,
            draft_device="cpu" if gpu else "vulkan",
            depth=self.k,
            fanout=self.f,
            threads=4 if gpu else self.threads,
            draft_threads=self.threads if gpu else 4,
            cpu_kernels="optimized" if gpu else "reference",
            vulkan_kernels="accurate",
            nodes=16,
            top_k=2,
            beam=4,
            chain_kv="tree",
            cpu_poll=-1,
            context=4096,
        )


FIXED = Candidate()
STATIC = Candidate(k=4)
AR = "vulkan-ar"


def ar_options(device):
    options = Candidate(device=device).options()
    options.update(mode="ar", draft_device="cpu")
    return options


SEEDS = (
    FIXED,
    STATIC,
    Candidate(device="cpu"),
    Candidate(k=6),
    Candidate(k=4, f=2),
    Candidate(k=4, threads=4),
)
SEARCH_SPACE = DiscreteSpace(
    GENES,
    factory=Candidate,
    encode=asdict,
    key=lambda c: c.key,
    valid=lambda c: c.valid(),
)


def space():
    return list(SEARCH_SPACE.candidates)


def initial_population(rng, size):
    return SEARCH_SPACE.initial_population(rng, size, SEEDS)


def offspring(rng, population, scores, seen, count):
    return SEARCH_SPACE.offspring(rng, population, scores, seen, count)


def create_search(rng, *, population_size, budget, offspring_size):
    return EvolutionSearch(
        SEARCH_SPACE,
        population_size=population_size,
        budget=budget,
        offspring_size=offspring_size,
        seeds=SEEDS,
        rng=rng,
    )
