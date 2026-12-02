"""
Minimal example: minimize the 30-D Sphere function with the GA engine
and print the convergence trace every 200 generations.

Run from the repository root with:
    python examples/run_sphere.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from gaopt import GeneticAlgorithm, get_benchmark

spec = get_benchmark("Sphere")

ga = GeneticAlgorithm(
    objective=lambda x: -spec.func(x),   # the engine maximizes
    dimension=spec.dimension,
    bounds=(spec.lower_bound, spec.upper_bound),
    max_generations=2000,
    stall_limit=500,
    seed=42,
)

result = ga.run(verbose=True, display_interval=200)

print("\nBest chromosome:", result.best_chromosome)
print("Best Sphere value:", result.best_value)
print("Generations run:", result.generations_run, "| stopped early:", result.stopped_early)
