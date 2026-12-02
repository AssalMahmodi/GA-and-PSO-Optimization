"""
Compare every selection operator on the same benchmark function and plot
their convergence curves side by side.

Run from the repository root with:
    python examples/compare_selection_methods.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import matplotlib.pyplot as plt

from gaopt import GeneticAlgorithm, get_benchmark
from gaopt.selection import SELECTION_METHODS

FUNCTION = "Rastrigin"
spec = get_benchmark(FUNCTION)

plt.figure(figsize=(9, 6))

for name, selection_fn in SELECTION_METHODS.items():
    ga = GeneticAlgorithm(
        objective=lambda x: -spec.func(x),
        dimension=spec.dimension,
        bounds=(spec.lower_bound, spec.upper_bound),
        selection=selection_fn,
        max_generations=800,
        stall_limit=800,
        seed=0,
    )
    result = ga.run()
    plt.plot(result.best_fitness_history, label=name)
    print(f"{name:<13} best value = {result.best_value:.4f}")

plt.xlabel("Generation")
plt.ylabel("Best fitness (higher is better)")
plt.title(f"Selection strategy comparison - {FUNCTION}")
plt.legend()
plt.tight_layout()

os.makedirs("results", exist_ok=True)
out_path = os.path.join("results", "selection_comparison.png")
plt.savefig(out_path, dpi=150)
print(f"\nSaved plot to {out_path}")
