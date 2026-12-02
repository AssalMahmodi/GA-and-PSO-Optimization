"""
gaopt - a small, dependency-light real-valued Genetic Algorithm toolkit.

Modules
-------
benchmarks  : 45 classical unimodal / multimodal benchmark functions
selection   : parent-selection operators (random, proportional, rank-based,
              tournament, truncation)
crossover   : arithmetic crossover operators + gaussian-reset mutation
ga          : the GeneticAlgorithm engine that ties everything together
"""

from .ga import GeneticAlgorithm, GAResult  # noqa: F401
from .benchmarks import BENCHMARKS, get_benchmark  # noqa: F401

__version__ = "1.0.0"
