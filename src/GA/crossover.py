"""
Crossover and mutation operators for real-valued chromosomes.
"""

from __future__ import annotations

import random
from typing import Tuple

import numpy as np


def simple_arithmetic_crossover(
    p1: np.ndarray, p2: np.ndarray, alpha: float = 0.5
) -> Tuple[np.ndarray, np.ndarray]:
    """Blend a single randomly-chosen gene, copy the rest from each parent."""
    point = random.randint(0, len(p1) - 1)
    child1, child2 = p1.copy(), p2.copy()
    child1[point] = alpha * p1[point] + (1 - alpha) * p2[point]
    child2[point] = alpha * p2[point] + (1 - alpha) * p1[point]
    return child1, child2


def whole_arithmetic_crossover(
    p1: np.ndarray, p2: np.ndarray, alpha: float = 0.5
) -> Tuple[np.ndarray, np.ndarray]:
    """Blend every gene by the same weight alpha."""
    child1 = alpha * p1 + (1 - alpha) * p2
    child2 = alpha * p2 + (1 - alpha) * p1
    return child1, child2


CROSSOVER_METHODS = {
    "simple": simple_arithmetic_crossover,
    "whole": whole_arithmetic_crossover,
}


def mutate(
    chromosome: np.ndarray,
    lower_bound: float,
    upper_bound: float,
    rate: float = 0.01,
) -> np.ndarray:
    """Reset-mutation: each gene independently has `rate` probability of being
    replaced by a fresh uniform random value within the search bounds."""
    mutated = chromosome.copy()
    for i in range(len(mutated)):
        if random.random() < rate:
            mutated[i] = np.random.uniform(lower_bound, upper_bound)
    return mutated
