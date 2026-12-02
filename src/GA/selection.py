"""
Parent-selection operators.

Every operator has the signature ``(population, fitness_values, **kwargs) ->
individual`` where ``fitness_values`` is a pre-computed array aligned with
``population`` (higher is better - the GA engine always maximizes). Passing
fitness in rather than recomputing it inside each operator keeps a single
generation to O(population_size) fitness evaluations instead of O(n^2).
"""

from __future__ import annotations

import random
from typing import List, Sequence

import numpy as np


def random_selection(population: Sequence[np.ndarray], fitness_values: np.ndarray) -> np.ndarray:
    """Pick a parent uniformly at random, ignoring fitness entirely."""
    return random.choice(population)


def tournament_selection(
    population: Sequence[np.ndarray], fitness_values: np.ndarray, t: int = 3
) -> np.ndarray:
    """Sample t individuals and return the fittest of the group."""
    indices = random.sample(range(len(population)), t)
    best = max(indices, key=lambda i: fitness_values[i])
    return population[best]


def truncation_selection(
    population: Sequence[np.ndarray], fitness_values: np.ndarray, h: float = 0.5
) -> np.ndarray:
    """Keep only the top h-fraction of the population and sample uniformly from it."""
    n = max(1, int(h * len(population)))
    top_indices = np.argsort(fitness_values)[-n:]
    chosen = np.random.choice(top_indices)
    return population[chosen]


def proportional_selection(population: Sequence[np.ndarray], fitness_values: np.ndarray) -> np.ndarray:
    """Fitness-proportionate (roulette-wheel) selection.

    Fitness values are shifted to be strictly positive before building the
    wheel, since this GA's fitness can be negative (it maximizes -f(x) for a
    minimization benchmark).
    """
    min_fit = np.min(fitness_values)
    adjusted = fitness_values - min_fit + 1e-6
    probabilities = adjusted / adjusted.sum()
    idx = np.random.choice(len(population), p=probabilities)
    return population[idx]


def rank_based_selection(population: Sequence[np.ndarray], fitness_values: np.ndarray) -> np.ndarray:
    """Linear rank selection: selection probability grows with fitness rank,
    independent of how large the raw fitness gaps are."""
    sorted_idx = np.argsort(fitness_values)  # worst -> best
    ranks = np.arange(1, len(population) + 1)
    probabilities = ranks / ranks.sum()
    chosen = np.random.choice(len(population), p=probabilities)
    return population[sorted_idx[chosen]]


SELECTION_METHODS = {
    "random": random_selection,
    "tournament": tournament_selection,
    "truncation": truncation_selection,
    "proportional": proportional_selection,
    "rank": rank_based_selection,
}


def hybrid_selection(
    population: Sequence[np.ndarray],
    fitness_values: np.ndarray,
    random_prob: float = 0.05,
    proportional_prob: float = 0.5,
) -> np.ndarray:
    """The mixed strategy used by the original experiments: mostly
    proportional/rank-based selection, with a small chance of pure random
    selection to preserve diversity."""
    if random.random() < random_prob:
        return random_selection(population, fitness_values)
    if random.random() < proportional_prob:
        return proportional_selection(population, fitness_values)
    return rank_based_selection(population, fitness_values)
