"""Seeded selection shared by tree search and parameter bandits."""

from random import Random
from typing import Iterable, TypeVar

T = TypeVar("T")


def random_argmax(scores: Iterable[tuple[T, float]], rng: Random, *, key=repr) -> T:
    """Sample exact maxima uniformly, independently of candidate order."""
    best = float("-inf")
    ties = []
    for candidate, score in scores:
        if score > best:
            best = score
            ties = [candidate]
        elif score == best:
            ties.append(candidate)
    if not ties:
        raise ValueError("No selectable candidates")
    if len(ties) == 1:
        return ties[0]
    # Actions can be strings, probe enums, or structured stage-two moves.
    return rng.choice(sorted(ties, key=key))
