# Genetic Algorithm Optimization

A from-scratch, real-valued **Genetic Algorithm (GA)** toolkit in Python, built to study and compare classic evolutionary-computation operators (selection, crossover, mutation, elitism) on **45 classical unimodal and multimodal benchmark functions** (Sphere, Rastrigin, Rosenbrock, Ackley, Griewank, Schwefel variants, Hartman, and more).

This repository started as coursework experimentation and has been reorganized into a clean, tested, installable Python package so the algorithm, the operators, and the benchmark suite can be reused and extended independently.

<p align="center">
  <img src="results/selection_comparison.png" alt="Convergence of five selection strategies on the Rastrigin function" width="640">
</p>

## Table of Contents

- [Why this project](#why-this-project)
- [Features](#features)
- [Repository structure](#repository-structure)
- [Installation](#installation)
- [Quick start](#quick-start)
  - [Command line](#command-line)
  - [Python API](#python-api)
- [How the algorithm works](#how-the-algorithm-works)
- [Benchmark functions](#benchmark-functions)
- [Results](#results)
- [Testing](#testing)
- [Roadmap](#roadmap)
- [License](#license)

## Why this project

Genetic algorithms are population-based, metaheuristic search methods inspired by natural selection: a population of candidate solutions is iteratively refined through **selection**, **crossover**, and **mutation** until it converges on a good solution. They are a standard tool for optimization problems where the objective function is non-differentiable, noisy, or has many local optima.

This project implements a GA engine for continuous (real-valued) optimization and uses it to answer practical questions that come up when designing a GA:

- How much does the **choice of selection operator** (random, proportional/roulette-wheel, rank-based, tournament, truncation) affect convergence speed and final solution quality?
- How does **arithmetic crossover** (simple vs. whole) interact with mutation rate and elitism?
- How well does the same GA configuration generalize across very different fitness landscapes — smooth and unimodal (Sphere) vs. highly multimodal (Rastrigin, Ackley)?

## Features

- **Pluggable operators** — 5 selection strategies and 2 crossover strategies, mix-and-matched through a single `GeneticAlgorithm` class.
- **45 benchmark functions** — a ready-made registry (`gaopt.benchmarks.BENCHMARKS`) with the canonical dimensionality and search bounds for each function, so experiments are reproducible without re-deriving magic numbers.
- **Elitism + stall-based early stopping** — avoids wasting generations once the population has converged.
- **Reproducible runs** — every run accepts a random seed.
- **CLI and library** — use it from the terminal (`python -m gaopt.cli`) or import it directly into your own scripts/notebooks.
- **Tested** — a small `pytest` suite covers the operators and a convergence sanity-check for the end-to-end GA.

## Repository structure

```
genetic-algorithm-optimization/
├── src/gaopt/
│   ├── benchmarks.py      # 45 benchmark functions + metadata registry
│   ├── selection.py       # random, proportional, rank-based, tournament, truncation
│   ├── crossover.py       # simple & whole arithmetic crossover + reset mutation
│   ├── ga.py              # the GeneticAlgorithm engine
│   └── cli.py             # `python -m gaopt.cli` command-line interface
├── examples/
│   ├── run_sphere.py                  # minimal end-to-end example
│   └── compare_selection_methods.py   # reproduces results/selection_comparison.png
├── tests/
│   └── test_ga.py          # pytest suite
├── results/                 # sample plots, GIFs and the original experiment spreadsheet
├── requirements.txt
├── pyproject.toml
└── LICENSE
```

## Installation

```bash
git clone https://github.com/KiarashDadpour/Genetic-Algorithm-Optimization.git
cd Genetic-Algorithm-Optimization

python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

Optional: install the package itself (enables `import gaopt` from anywhere and the `gaopt` console command):

```bash
pip install -e .
```

## Quick start

### Command line

List every available benchmark function:

```bash
python -m gaopt.cli --list
```

Minimize Rastrigin with tournament selection and whole-arithmetic crossover, saving a convergence plot:

```bash
python -m gaopt.cli --function Rastrigin --selection tournament --crossover whole --plot
```

Run Sphere for 10 independent trials and report mean/standard deviation of the best value found:

```bash
python -m gaopt.cli --function Sphere --runs 10 --seed 0
```

### Python API

```python
from gaopt import GeneticAlgorithm, get_benchmark

spec = get_benchmark("Rosenbrock")   # or get_benchmark(11)

ga = GeneticAlgorithm(
    objective=lambda x: -spec.func(x),      # the engine maximizes, benchmarks are minimized
    dimension=spec.dimension,
    bounds=(spec.lower_bound, spec.upper_bound),
    selection=None,                          # None -> hybrid proportional/rank/random strategy
    crossover=None,                          # None -> randomly mix simple & whole each generation
    population_size=50,
    mutation_rate=0.01,
    elitism_count=2,
    max_generations=2000,
    stall_limit=500,
    seed=42,
)

result = ga.run(verbose=True)
print(result.best_value, result.best_chromosome)
```

## How the algorithm works

Each generation:

1. **Evaluate** every chromosome's fitness.
2. **Elitism** — copy the `elitism_count` best chromosomes unchanged into the next generation.
3. **Selection** — pick two parents using the configured operator (`random`, `proportional`, `rank`, `tournament`, `truncation`, or the default `hybrid` mix).
4. **Crossover** — with probability `crossover_rate`, recombine the parents (`simple_arithmetic_crossover` blends one gene; `whole_arithmetic_crossover` blends every gene by the same weight `alpha`); otherwise the parents are cloned.
5. **Mutation** — each gene of each offspring is independently reset to a new random value within the search bounds with probability `mutation_rate`.
6. Repeat until `max_generations` is reached or the best fitness fails to improve for `stall_limit` consecutive generations (early stopping).

## Benchmark functions

The registry in [`src/gaopt/benchmarks.py`](src/gaopt/benchmarks.py) covers 45 functions spanning unimodal, multimodal, and fixed-dimension test problems — e.g. `Sphere`, `Rosenbrock`, `Rastrigin`, `Ackley`, `Griewank`, `Schwefel 1.2 / 2.20 / 2.21 / 2.22 / 2.23 / 2.26`, `Zakharov`, `Dixon-Price`, `Styblinski-Tang`, `Hartman No. 1 / No. 2`, `Branin's RCOS`, `Cross-in-Tray`, and more. Run `python -m gaopt.cli --list` for the full table with dimensionality and search bounds.

## Results

`results/` contains sample output from earlier experiment runs:

| File | Description |
| --- | --- |
| `selection_comparison.png` | Convergence of all five selection operators on Rastrigin (reproduced by `examples/compare_selection_methods.py`) |
| `best_fitness_over_generations.png`, `best_fitness_evolution.png` | Best-fitness convergence curves from the original experiments |
| `fitness_distribution.gif`, `fitness_barchart.gif` | Animated population-fitness distribution across generations |
| `fitness_art.png` | A visualization generated from the fitness landscape exploration |
| `CI-ga.xlsx` | Spreadsheet of recorded experiment results (selection/crossover combinations, best values, run statistics) |

## Testing

```bash
pip install pytest
python -m pytest tests/ -v
```

## Roadmap

- [ ] Add binary/Gray-coded chromosome support alongside the current real-valued representation
- [ ] Add adaptive mutation/crossover rates
- [ ] Add multi-objective (NSGA-II style) support
- [ ] Publish benchmark results (mean/std over N runs) for every selection × crossover combination across all 45 functions

## License

Released under the [MIT License](LICENSE).
