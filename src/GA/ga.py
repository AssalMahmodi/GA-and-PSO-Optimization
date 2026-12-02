"""
The GeneticAlgorithm engine: a real-valued GA with elitism, pluggable
selection/crossover operators, reset mutation, and stall-based early
stopping. It always MAXIMIZES the objective it is given; to minimize a
benchmark function f(x), pass ``lambda x: -f(x)`` (this is what
``gaopt.cli`` and the examples do).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np

from .crossover import CROSSOVER_METHODS, mutate
from .selection import hybrid_selection


@dataclass
class GAResult:
    best_chromosome: np.ndarray
    best_value: float               # value of the ORIGINAL (minimized) objective
    best_fitness_history: List[float] = field(default_factory=list)
    generations_run: int = 0
    stopped_early: bool = False


class GeneticAlgorithm:
    """A configurable real-valued genetic algorithm.

    Parameters
    ----------
    objective : callable
        Function to minimize, f: R^n -> R.
    dimension : int
        Chromosome length (problem dimensionality).
    bounds : (float, float)
        (lower, upper) bound applied to every gene.
    population_size : int
    selection : callable, optional
        ``(population, fitness_values) -> individual``. Defaults to the
        hybrid random/proportional/rank-based strategy from the original
        experiments.
    crossover : str
        One of ``"simple"``, ``"whole"``. Defaults to a 50/50 mix of both,
        matching the original experiment design.
    crossover_rate : float
        Probability that two selected parents are actually recombined
        (otherwise they are cloned).
    mutation_rate : float
    elitism_count : int
        Number of best individuals copied unchanged into the next generation.
    max_generations : int
    stall_limit : int
        Stop early if the best fitness does not improve for this many
        consecutive generations.
    seed : int, optional
        Seed for both ``random`` and ``numpy.random`` for reproducibility.
    """

    def __init__(
        self,
        objective: Callable[[np.ndarray], float],
        dimension: int,
        bounds: tuple,
        population_size: Optional[int] = None,
        selection: Optional[Callable] = None,
        crossover: Optional[str] = None,
        alpha: float = 0.5,
        crossover_rate: float = 0.75,
        mutation_rate: float = 0.01,
        elitism_count: int = 2,
        max_generations: int = 2000,
        stall_limit: int = 500,
        seed: Optional[int] = None,
    ):
        self.objective = objective
        self.dimension = dimension
        self.lower_bound, self.upper_bound = bounds
        self.population_size = population_size or dimension
        self.selection = selection or hybrid_selection
        self.crossover_name = crossover
        self.alpha = alpha
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.elitism_count = elitism_count
        self.max_generations = max_generations
        self.stall_limit = stall_limit

        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

    # -- internals ---------------------------------------------------
    def _create_chromosome(self) -> np.ndarray:
        return np.random.uniform(self.lower_bound, self.upper_bound, self.dimension)

    def _fitness(self, chromosome: np.ndarray) -> float:
        # The engine maximizes; benchmarks are minimization problems, so the
        # caller is expected to hand in `lambda x: -f(x)` as the objective.
        return self.objective(chromosome)

    def _crossover(self, p1: np.ndarray, p2: np.ndarray):
        name = self.crossover_name
        if name is None:
            name = random.choice(list(CROSSOVER_METHODS))
        return CROSSOVER_METHODS[name](p1, p2, self.alpha)

    # -- public API ----------------------------------------------------
    def run(self, verbose: bool = False, display_interval: int = 200) -> GAResult:
        population = [self._create_chromosome() for _ in range(self.population_size)]
        best_fitness = -np.inf
        stall_counter = 0
        history: List[float] = []
        generation = 0
        stopped_early = False

        for generation in range(self.max_generations):
            fitness_values = np.array([self._fitness(ch) for ch in population])
            best_idx = int(np.argmax(fitness_values))
            current_best_fitness = fitness_values[best_idx]
            history.append(float(current_best_fitness))

            if verbose and generation % display_interval == 0:
                print(
                    f"Generation {generation:>6} | best fitness = "
                    f"{current_best_fitness:.6f} | objective = {-current_best_fitness:.6f}"
                )

            if current_best_fitness <= best_fitness:
                stall_counter += 1
            else:
                stall_counter = 0
                best_fitness = current_best_fitness

            if stall_counter >= self.stall_limit:
                stopped_early = True
                break

            elite_idx = np.argsort(fitness_values)[-self.elitism_count :]
            new_population = [population[i].copy() for i in elite_idx]

            while len(new_population) < self.population_size:
                parent1 = self.selection(population, fitness_values)
                parent2 = self.selection(population, fitness_values)

                if random.random() < self.crossover_rate:
                    child1, child2 = self._crossover(parent1, parent2)
                else:
                    child1, child2 = parent1.copy(), parent2.copy()

                child1 = mutate(child1, self.lower_bound, self.upper_bound, self.mutation_rate)
                child2 = mutate(child2, self.lower_bound, self.upper_bound, self.mutation_rate)
                new_population.extend([child1, child2])

            population = new_population[: self.population_size]

        final_fitness = np.array([self._fitness(ch) for ch in population])
        best_idx = int(np.argmax(final_fitness))
        return GAResult(
            best_chromosome=population[best_idx],
            best_value=float(-final_fitness[best_idx]),
            best_fitness_history=history,
            generations_run=generation + 1,
            stopped_early=stopped_early,
        )
