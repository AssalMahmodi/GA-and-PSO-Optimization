"""
Command-line interface.

Examples
--------
List every available benchmark function:
    python -m gaopt.cli --list

Run the GA on Rastrigin with tournament selection and plot the convergence curve:
    python -m gaopt.cli --function Rastrigin --selection tournament --plot

Run Sphere (id 1) for 5 independent trials and report mean/std of the best value:
    python -m gaopt.cli --function 1 --runs 5
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from .benchmarks import get_benchmark, list_benchmarks
from .ga import GeneticAlgorithm
from .selection import SELECTION_METHODS, hybrid_selection


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gaopt", description="Run the real-valued genetic algorithm on a benchmark function."
    )
    parser.add_argument("--list", action="store_true", help="List all benchmark functions and exit.")
    parser.add_argument("--function", "-f", help="Benchmark id (1-45) or name, e.g. 'Rastrigin'.")
    parser.add_argument(
        "--selection",
        choices=list(SELECTION_METHODS) + ["hybrid"],
        default="hybrid",
        help="Parent-selection operator (default: hybrid).",
    )
    parser.add_argument(
        "--crossover", choices=["simple", "whole", "mixed"], default="mixed",
        help="Crossover operator (default: mixed, i.e. randomly pick simple/whole each time).",
    )
    parser.add_argument("--population-size", type=int, default=None)
    parser.add_argument("--max-generations", type=int, default=2000)
    parser.add_argument("--stall-limit", type=int, default=500)
    parser.add_argument("--mutation-rate", type=float, default=0.01)
    parser.add_argument("--crossover-rate", type=float, default=0.75)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--elitism", type=int, default=2)
    parser.add_argument("--runs", type=int, default=1, help="Number of independent trials.")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--plot", action="store_true", help="Save a convergence plot to results/.")
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list or not args.function:
        print(list_benchmarks())
        if not args.function:
            print("\nPass --function <id|name> to run the GA, e.g. --function Rastrigin")
        return 0

    spec = get_benchmark(args.function)
    selection_fn = None if args.selection == "hybrid" else SELECTION_METHODS[args.selection]
    crossover_name = None if args.crossover == "mixed" else args.crossover

    print(f"Function : {spec.name} (n={spec.dimension}, bounds=[{spec.lower_bound}, {spec.upper_bound}])")
    print(f"Selection: {args.selection}   Crossover: {args.crossover}")

    results = []
    histories = []
    for run in range(args.runs):
        seed = None if args.seed is None else args.seed + run
        ga = GeneticAlgorithm(
            objective=lambda x: -spec.func(x),
            dimension=spec.dimension,
            bounds=(spec.lower_bound, spec.upper_bound),
            population_size=args.population_size,
            selection=selection_fn,
            crossover=crossover_name,
            alpha=args.alpha,
            crossover_rate=args.crossover_rate,
            mutation_rate=args.mutation_rate,
            elitism_count=args.elitism,
            max_generations=args.max_generations,
            stall_limit=args.stall_limit,
            seed=seed,
        )
        result = ga.run(verbose=args.verbose)
        results.append(result.best_value)
        histories.append(result.best_fitness_history)
        print(f"Run {run + 1}/{args.runs}: best value = {result.best_value:.6f} "
              f"(generations: {result.generations_run}, "
              f"{'stopped early' if result.stopped_early else 'reached max_generations'})")

    results = np.array(results)
    print("\n=== Summary ===")
    print(f"Best value : {results.min():.6f}")
    print(f"Mean       : {results.mean():.6f}")
    print(f"Std        : {results.std():.6f}")

    if args.plot:
        _save_plot(spec.name, histories)

    return 0


def _save_plot(function_name: str, histories) -> None:
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs("results", exist_ok=True)
    plt.figure(figsize=(8, 5))
    for i, history in enumerate(histories):
        plt.plot(history, label=f"run {i + 1}")
    plt.xlabel("Generation")
    plt.ylabel("Best fitness")
    plt.title(f"GA convergence - {function_name}")
    if len(histories) > 1:
        plt.legend()
    plt.tight_layout()
    out_path = os.path.join("results", f"{function_name.lower().replace(' ', '_')}_convergence.png")
    plt.savefig(out_path, dpi=150)
    print(f"\nSaved convergence plot to {out_path}")


if __name__ == "__main__":
    sys.exit(main())
