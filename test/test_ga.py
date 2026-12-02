"""
Lightweight smoke tests - run with: python -m pytest tests/
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np

from gaopt.benchmarks import BENCHMARKS, get_benchmark, sphere
from gaopt.crossover import mutate, simple_arithmetic_crossover, whole_arithmetic_crossover
from gaopt.ga import GeneticAlgorithm
from gaopt.selection import (
    proportional_selection,
    rank_based_selection,
    random_selection,
    tournament_selection,
    truncation_selection,
)


def test_registry_has_45_functions():
    assert len(BENCHMARKS) == 45


def test_get_benchmark_by_id_and_name():
    by_id = get_benchmark(1)
    by_name = get_benchmark("sphere")
    assert by_id.name == "Sphere"
    assert by_id.func is by_name.func


def test_sphere_minimum_is_zero_at_origin():
    assert sphere(np.zeros(10)) == 0.0


def test_selection_operators_return_population_member():
    population = [np.random.uniform(-1, 1, 5) for _ in range(8)]
    fitness = np.array([-sphere(ind) for ind in population])
    for fn in (random_selection, tournament_selection, truncation_selection,
               proportional_selection, rank_based_selection):
        parent = fn(population, fitness)
        assert any(np.array_equal(parent, ind) for ind in population)


def test_crossover_preserves_shape():
    p1 = np.random.uniform(-1, 1, 6)
    p2 = np.random.uniform(-1, 1, 6)
    for fn in (simple_arithmetic_crossover, whole_arithmetic_crossover):
        c1, c2 = fn(p1, p2, alpha=0.5)
        assert c1.shape == p1.shape
        assert c2.shape == p2.shape


def test_mutate_stays_within_bounds():
    chrom = np.zeros(20)
    mutated = mutate(chrom, lower_bound=-3, upper_bound=3, rate=1.0)
    assert np.all(mutated >= -3) and np.all(mutated <= 3)


def test_ga_improves_on_sphere():
    spec = get_benchmark("Sphere")
    ga = GeneticAlgorithm(
        objective=lambda x: -spec.func(x),
        dimension=spec.dimension,
        bounds=(spec.lower_bound, spec.upper_bound),
        max_generations=150,
        stall_limit=150,
        seed=0,
    )
    result = ga.run()
    # A random chromosome in [-6, 6]^30 has an expected Sphere value far
    # above 50; after 150 generations the GA should do much better than that.
    assert result.best_value < 50
    assert len(result.best_fitness_history) == result.generations_run
