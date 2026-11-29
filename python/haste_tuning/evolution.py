"""Budgeted, maximizing ask/tell search over a finite discrete configuration space.

Candidates must be immutable/hashable. Factories, encoders, keys and constraints
must be deterministic. The space is eagerly enumerated: use bounded axes, not an
unbounded or very large Cartesian product. There are no hardware dependencies.
"""

import itertools
import math
import random
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Generic, TypeVar

C = TypeVar("C", bound=Hashable)


class DiscreteSpace(Generic[C]):
    """Ordered gene axes plus a candidate codec, stable string key and constraint.

    ``factory(**genes)`` and ``encode(candidate)`` must round-trip exactly.
    ``valid`` filters resource limits and unsupported combinations before search.
    Axis/value order is part of seeded reproducibility.
    """

    def __init__(
        self,
        axes: Mapping[str, Sequence],
        *,
        factory: Callable[..., C],
        encode: Callable[[C], Mapping],
        key: Callable[[C], str],
        valid: Callable[[C], bool] = lambda _: True,
    ):
        self.axes = MappingProxyType(
            {name: tuple(values) for name, values in axes.items()}
        )
        if not self.axes or any(
            not isinstance(name, str) or not values or len(set(values)) != len(values)
            for name, values in self.axes.items()
        ):
            raise ValueError("Axes must have string names and nonempty, unique values")
        self.factory, self.encode, self.key = factory, encode, key
        candidates, keys = [], set()
        for values in itertools.product(*self.axes.values()):
            genes = dict(zip(self.axes, values))
            candidate = factory(**genes)
            if not valid(candidate):
                continue
            if dict(encode(candidate)) != genes:
                raise ValueError("Candidate factory and encoder must round-trip")
            identifier = key(candidate)
            if not isinstance(identifier, str) or not identifier or identifier in keys:
                raise ValueError("Candidates must have unique, nonempty string keys")
            keys.add(identifier)
            candidates.append(candidate)
        self.candidates = tuple(candidates)
        self._members = frozenset(candidates)
        if not candidates or len(self._members) != len(candidates):
            raise ValueError(
                "Space must contain distinct, hashable feasible candidates"
            )

    def __len__(self):
        return len(self.candidates)

    def initial_population(self, rng, size, seeds=()):
        if not 1 <= size <= len(self):
            raise ValueError("Population size must be within the feasible space")
        seeds = list(dict.fromkeys(seeds))
        if any(c not in self._members for c in seeds):
            raise ValueError("Seed is outside the feasible space")
        available = [c for c in self.candidates if c not in seeds]
        rng.shuffle(available)
        return (seeds + available)[:size]

    def offspring(self, rng, population, scores, seen, count):
        """Tournament selection, uniform crossover, mutation and a random immigrant.

        A bounded retry loop falls back to random unseen feasible candidates when
        constraints prevent recombination. Singleton axes are never mutated.
        """
        if count < 0:
            raise ValueError("Offspring count cannot be negative")
        available = [c for c in self.candidates if c not in seen]
        count = min(count, len(available))
        children, lineage = [], {}
        mutable = [name for name, values in self.axes.items() if len(values) > 1]

        def tournament():
            entrants = rng.sample(population, min(3, len(population)))
            return max(entrants, key=lambda c: scores.get(c, -math.inf))

        for _ in range(max(0, count - 1) if population and mutable else 0):
            for _attempt in range(100):
                a, b = tournament(), tournament()
                parents = {a: self.encode(a), b: self.encode(b)}
                genes = {name: parents[rng.choice((a, b))][name] for name in self.axes}
                changed = {rng.choice(mutable)}
                changed.update(name for name in mutable if rng.random() < 0.25)
                for name in self.axes:
                    if name in changed:
                        genes[name] = rng.choice(
                            [v for v in self.axes[name] if v != genes[name]]
                        )
                child = self.factory(**genes)
                if (
                    child in self._members
                    and child not in seen
                    and child not in children
                ):
                    children.append(child)
                    lineage[self.key(child)] = dict(
                        kind="crossover_mutation", parents=[self.key(a), self.key(b)]
                    )
                    break
            else:
                break
        remaining = [c for c in available if c not in children]
        for child in rng.sample(remaining, count - len(children)):
            children.append(child)
            lineage[self.key(child)] = dict(kind="random_immigrant", parents=[])
        return children, lineage


@dataclass(frozen=True)
class SearchBatch(Generic[C]):
    """One generation to evaluate; lineage is a detached JSON-compatible copy."""

    generation: int
    candidates: tuple[C, ...]
    lineage: dict


class EvolutionSearch(Generic[C]):
    """Single-objective, maximizing evolutionary search with a unique-trial budget.

    ``ask()`` returns the same pending generation until ``tell()`` receives one
    finite score (or ``None`` for rejection/failure) per candidate. Invalid scores
    never become a best result. No evaluations, retries, timing, persistence or
    confirmation are performed here; those belong to the caller. A caller may
    stop between generations without asking for more candidates.
    """

    def __init__(
        self,
        space: DiscreteSpace[C],
        *,
        population_size: int,
        budget: int,
        offspring_size: int,
        seeds: Sequence[C] = (),
        rng: random.Random | None = None,
    ):
        if not all(
            isinstance(n, int) and not isinstance(n, bool)
            for n in (population_size, budget, offspring_size)
        ):
            raise ValueError("Search sizes must be integers")
        if not 1 <= population_size <= budget <= len(space) or offspring_size < 1:
            raise ValueError(
                "Require 1 <= population <= budget <= space and offspring > 0"
            )
        self.space = space
        self.population_size, self.budget = population_size, budget
        self.offspring_size = offspring_size
        self._seeds = tuple(seeds)
        if any(c not in space._members for c in self._seeds):
            raise ValueError("Seed is outside the feasible space")
        self._rng = rng if rng is not None else random.Random()
        self._population, self._scores = [], {}
        self._pending = None
        self._generation = 0

    @property
    def evaluated_count(self):
        return len(self._scores)

    @property
    def population(self):
        return tuple(self._population)

    def ranked(self):
        """All eligible measured candidates, best first; key breaks score ties."""
        return sorted(
            (c for c in self._scores if math.isfinite(self._scores[c])),
            key=lambda c: (-self._scores[c], self.space.key(c)),
        )

    @property
    def best(self):
        return next(iter(self.ranked()), None)

    def ask(self) -> SearchBatch[C] | None:
        if self._pending is None:
            remaining = self.budget - self.evaluated_count
            if remaining <= 0:
                return None
            if not self._scores:
                candidates = self.space.initial_population(
                    self._rng, self.population_size, self._seeds
                )
                lineage = {
                    self.space.key(c): dict(kind="seed", parents=[]) for c in candidates
                }
            else:
                candidates, lineage = self.space.offspring(
                    self._rng,
                    self._population,
                    self._scores,
                    set(self._scores),
                    min(self.offspring_size, remaining),
                )
            self._pending = SearchBatch(self._generation, tuple(candidates), lineage)
        batch = self._pending
        return SearchBatch(
            batch.generation,
            batch.candidates,
            {
                k: dict(kind=v["kind"], parents=list(v["parents"]))
                for k, v in batch.lineage.items()
            },
        )

    def tell(self, scores: Mapping[C, float | None]) -> None:
        """Complete the pending batch atomically. Reject partial/extra/nonfinite input.

        Rejected candidates still consume budget and may remain as low-ranked
        parents when there are too few valid candidates, preserving exploration.
        The next generation is generated only by the next ``ask()`` call.
        """
        if self._pending is None:
            raise RuntimeError("Call ask() before tell()")
        if set(scores) != set(self._pending.candidates):
            raise ValueError("Scores must cover exactly the pending candidates")
        validated = {}
        for candidate in self._pending.candidates:
            value = scores[candidate]
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError("Scores must be finite numbers or None")
            validated[candidate] = value if value is not None else -math.inf
        self._scores.update(validated)
        self._population = sorted(
            set(self._population).union(self._pending.candidates),
            key=lambda c: (-self._scores[c], self.space.key(c)),
        )[: self.population_size]
        self._pending = None
        self._generation += 1
