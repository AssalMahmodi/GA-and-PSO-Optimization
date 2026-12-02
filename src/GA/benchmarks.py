"""
Classical unimodal and multimodal benchmark (fitness) functions used to
exercise and compare the genetic algorithm.

Each function takes a 1-D numpy array ``x`` and returns a scalar to be
*minimized*. ``BENCHMARKS`` registers every function together with the
problem dimension and search-space bounds it is conventionally evaluated
on, so experiments are reproducible without re-typing magic numbers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict

import numpy as np

# --------------------------------------------------------------------------
# Unimodal functions
# --------------------------------------------------------------------------

def sphere(x: np.ndarray) -> float:
    x = np.asarray(x)
    return float(np.sum(x ** 2))


def quartic(x: np.ndarray) -> float:
    """Quartic function with noise: sum(i * x_i^4) + U(0, 1)."""
    x = np.asarray(x)
    i = np.arange(1, len(x) + 1)
    return float(np.sum(i * x ** 4) + np.random.rand())


def powell_sum(x: np.ndarray) -> float:
    x = np.asarray(x)
    i = np.arange(1, len(x) + 1)
    return float(np.sum(np.abs(x) ** (i + 1)))


def schwefel_2_20(x: np.ndarray) -> float:
    x = np.asarray(x)
    return float(np.sum(np.abs(x)))


def schwefel_2_21(x: np.ndarray) -> float:
    x = np.asarray(x)
    return float(np.max(np.abs(x)))


def step_function(x: np.ndarray) -> float:
    x = np.asarray(x)
    return float(np.sum(np.floor(np.abs(x))))


def stepint_function(x: np.ndarray) -> float:
    x = np.asarray(x)
    return float(25 + np.sum(np.floor(x)))


def schwefel_1_2(x: np.ndarray) -> float:
    x = np.asarray(x)
    return float(np.sum([np.sum(x[: i + 1]) ** 2 for i in range(len(x))]))


def schwefel_2_22(x: np.ndarray) -> float:
    x = np.asarray(x)
    return float(np.sum(np.abs(x)) + np.prod(np.abs(x)))


def schwefel_2_23(x: np.ndarray) -> float:
    x = np.asarray(x)
    return float(np.sum(x ** 10))


def rosenbrock(x: np.ndarray, a: float = 1, b: float = 100) -> float:
    x = np.asarray(x)
    return float(np.sum(b * (x[1:] - x[:-1] ** 2) ** 2 + (a - x[:-1]) ** 2))


def brown(x: np.ndarray) -> float:
    x = np.asarray(x)
    return float(
        np.sum((x[:-1] ** 2) ** (x[1:] ** 2 + 1) + (x[1:] ** 2) ** (x[:-1] ** 2 + 1))
    )


def dixon_price(x: np.ndarray) -> float:
    x = np.asarray(x)
    n = len(x)
    term1 = (x[0] - 1) ** 2
    term2 = np.sum([i * (2 * x[i] ** 2 - x[i - 1]) ** 2 for i in range(1, n)])
    return float(term1 + term2)


def powell_singular(x: np.ndarray) -> float:
    """Requires len(x) >= 4."""
    x = np.asarray(x)
    term1 = (x[0] + 10 * x[1]) ** 2
    term2 = 5 * (x[2] - x[3]) ** 2
    term3 = (x[1] - 2 * x[2]) ** 4
    term4 = 10 * (x[0] - x[3]) ** 4
    return float(term1 + term2 + term3 + term4)


def zakharov(x: np.ndarray) -> float:
    x = np.asarray(x)
    n = len(x)
    sum1 = np.sum(x ** 2)
    sum2 = np.sum(0.5 * np.arange(1, n + 1) * x)
    return float(sum1 + sum2 ** 2 + sum2 ** 4)


def xin_she_yang(x: np.ndarray) -> float:
    """Stochastic variant: epsilon_i ~ U(0, 1)."""
    x = np.asarray(x)
    n = len(x)
    epsilons = np.random.uniform(0, 1, n)
    return float(np.sum(epsilons * np.abs(x) ** np.arange(1, n + 1)))


# --------------------------------------------------------------------------
# 2-D multimodal functions
# --------------------------------------------------------------------------

def three_hump_camel_back(x: np.ndarray) -> float:
    x1, x2 = x
    return float(2 * x1 ** 2 - 1.05 * x1 ** 4 + (x1 ** 6) / 6 + x1 * x2 + x2 ** 2)


def beale(x: np.ndarray) -> float:
    x1, x2 = x
    return float(
        (1.5 - x1 + x1 * x2) ** 2
        + (2.25 - x1 + x1 * x2 ** 2) ** 2
        + (2.625 - x1 + x1 * x2 ** 3) ** 2
    )


def booth(x: np.ndarray) -> float:
    x1, x2 = x
    return float((x1 + 2 * x2 - 7) ** 2 + (2 * x1 + x2 - 5) ** 2)


def brent(x: np.ndarray) -> float:
    x1, x2 = x
    return float((x1 + 10) ** 2 + (x2 + 10) ** 2 + np.exp(-(x1 ** 2) - x2 ** 2))


def matyas(x: np.ndarray) -> float:
    x1, x2 = x
    return float(0.26 * (x1 ** 2 + x2 ** 2) - 0.48 * x1 * x2)


def schaffer_n4(x: np.ndarray) -> float:
    x1, x2 = x
    numerator = np.cos(np.sin(abs(x1 ** 2 - x2 ** 2))) ** 2 - 0.5
    denominator = (1 + 0.001 * (x1 ** 2 + x2 ** 2)) ** 2
    return float(0.5 + numerator / denominator)


def leon(x: np.ndarray) -> float:
    x1, x2 = x
    return float(100 * (x2 - x1 ** 3) ** 2 + (1 - x1) ** 2)


# --------------------------------------------------------------------------
# General multimodal functions
# --------------------------------------------------------------------------

def schwefel_226(x: np.ndarray) -> float:
    x = np.asarray(x)
    return float(-np.sum(x * np.sin(np.sqrt(np.abs(x)))))


def rastrigin(x: np.ndarray) -> float:
    x = np.asarray(x)
    n = len(x)
    return float(10 * n + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x)))


def periodic(x: np.ndarray) -> float:
    x = np.asarray(x)
    return float(1 + np.sum(np.sin(x) ** 2) - 0.1 * np.exp(-np.sum(x ** 2)))


def qing(x: np.ndarray) -> float:
    x = np.asarray(x)
    i = np.arange(1, len(x) + 1)
    return float(np.sum((x ** 2 - i) ** 2))


def alpine_n1(x: np.ndarray) -> float:
    x = np.asarray(x)
    return float(np.sum(np.abs(x * np.sin(x) + 0.1 * x)))


def ackley(x: np.ndarray) -> float:
    """Standard Ackley function (completed to the canonical two-term form)."""
    x = np.asarray(x)
    d = len(x)
    sum_sq = np.sum(x ** 2)
    sum_cos = np.sum(np.cos(2 * np.pi * x))
    term1 = -20 * np.exp(-0.2 * np.sqrt(sum_sq / d))
    term2 = -np.exp(sum_cos / d)
    return float(term1 + term2 + 20 + np.e)


def salomon(x: np.ndarray) -> float:
    x = np.asarray(x)
    sqrt_sum = np.sqrt(np.sum(x ** 2))
    return float(1 - np.cos(2 * np.pi * sqrt_sum) + 0.1 * sqrt_sum)


def styblinski_tang(x: np.ndarray) -> float:
    x = np.asarray(x)
    return float(0.5 * np.sum(x ** 4 - 16 * x ** 2 + 5 * x))


def griewank(x: np.ndarray) -> float:
    x = np.asarray(x)
    sum_part = np.sum(x ** 2 / 4000)
    prod_part = np.prod(np.cos(x / np.sqrt(np.arange(1, len(x) + 1))))
    return float(1 + sum_part - prod_part)


def xin_she_yang_n4(x: np.ndarray) -> float:
    x = np.asarray(x)
    sum1 = np.sum(np.sin(x) ** 2)
    sum2 = np.sum(x ** 2)
    sum3 = np.sum(np.sin(np.sqrt(np.abs(x))) ** 2)
    return float((sum1 - np.exp(-sum2)) * np.exp(-sum3))


def xin_she_yang_n2(x: np.ndarray) -> float:
    x = np.asarray(x)
    sum_abs = np.sum(np.abs(x))
    sum_sin = np.sum(np.sin(x ** 2))
    return float(sum_abs * np.exp(-sum_sin))


def generalized_penalized(x: np.ndarray) -> float:
    x = np.asarray(x)
    term1 = np.sin(3 * np.pi * x[0]) ** 2
    term2 = np.sum((x[:-1] - 1) ** 2 * (1 + np.sin(3 * np.pi * x[1:]) ** 2))
    return float(0.1 * (term1 + term2))


# --------------------------------------------------------------------------
# More 2-D functions
# --------------------------------------------------------------------------

def egg_crate(x: np.ndarray) -> float:
    x1, x2 = x
    return float(x1 ** 2 + x2 ** 2 + 25 * (np.sin(x1) ** 2 + np.sin(x2) ** 2))


def ackley_n3(x: np.ndarray) -> float:
    x1, x2 = x
    return float(
        -200 * np.exp(-0.2 * np.sqrt(x1 ** 2 + x2 ** 2))
        + 5 * np.exp(np.cos(3 * x1) + np.sin(3 * x2))
    )


def adjiman(x: np.ndarray) -> float:
    x1, x2 = x
    return float(np.cos(x1) * np.sin(x2) - x1 / (x2 ** 2 + 1))


def bird(x: np.ndarray) -> float:
    x1, x2 = x
    return float(
        np.sin(x1) * np.exp((1 - np.cos(x2)) ** 2)
        + np.cos(x2) * np.exp((1 - np.sin(x1)) ** 2)
        + (x1 - x2) ** 2
    )


def six_hump_camel_back(x: np.ndarray) -> float:
    x1, x2 = x
    return float(
        4 * x1 ** 2
        - 2.1 * x1 ** 4
        + (x1 ** 6) / 3
        + x1 * x2
        - 4 * x2 ** 2
        + 4 * x2 ** 4
    )


def branin_rcos(x: np.ndarray) -> float:
    x1, x2 = x
    f1 = (x2 - 5.1 / (4 * np.pi ** 2) * x1 ** 2 + 5 / np.pi * x1 - 6) ** 2
    f2 = 10 * (1 - 1 / (8 * np.pi)) * np.cos(x1)
    f3 = 10
    eps = 1e-6
    return float(-1 / (f1 + f2 + f3 + eps))


def hartman1(x: np.ndarray) -> float:
    a = np.array(
        [[3.0, 10, 30], [0.1, 10, 35], [3.0, 10, 30], [0.1, 10, 35]]
    )
    c = np.array([1.0, 1.2, 3.0, 3.2])
    p = np.array(
        [
            [0.3689, 0.1170, 0.2673],
            [0.4699, 0.4387, 0.7470],
            [0.1091, 0.8732, 0.5547],
            [0.03815, 0.5743, 0.8828],
        ]
    )
    total = 0.0
    for i in range(4):
        total += c[i] * np.exp(-np.sum(a[i] * (x - p[i]) ** 2))
    return float(-total)


def hartman2(x: np.ndarray) -> float:
    a = np.array(
        [
            [10, 3, 17, 3.5, 1.7, 8],
            [0.05, 10, 17, 0.1, 8, 14],
            [3, 3.5, 1.7, 10, 17, 8],
            [17, 8, 0.05, 10, 0.1, 14],
        ]
    )
    c = np.array([1.0, 1.2, 3.0, 3.2])
    p = np.array(
        [
            [0.1312, 0.1696, 0.5569, 0.0124, 0.8283, 0.5886],
            [0.2329, 0.4135, 0.8307, 0.3736, 0.1004, 0.9991],
            [0.2348, 0.1451, 0.3522, 0.2883, 0.3047, 0.6650],
            [0.4047, 0.8828, 0.8732, 0.5743, 0.1091, 0.0381],
        ]
    )
    total = 0.0
    for i in range(4):
        total += c[i] * np.exp(-np.sum(a[i] * (x - p[i]) ** 2))
    return float(-total)


def cross_in_tray(x: np.ndarray) -> float:
    x1, x2 = x
    exp_term = np.abs(100 - np.sqrt(x1 ** 2 + x2 ** 2) / np.pi)
    return float(
        -0.0001
        * (np.abs(np.sin(x1) * np.sin(x2) * np.exp(exp_term)) + 1) ** 0.1
    )


def bartels_conn(x: np.ndarray) -> float:
    x1, x2 = x
    return float(
        np.abs(x1 ** 2 + x2 ** 2 + x1 * x2) + np.abs(np.sin(x1)) + np.abs(np.cos(x2))
    )


# --------------------------------------------------------------------------
# Registry: id -> metadata, used by the CLI and by run_ga()
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class BenchmarkSpec:
    id: int
    name: str
    func: Callable[[np.ndarray], float]
    dimension: int
    lower_bound: float
    upper_bound: float


_TWO_PI = 2 * np.pi

_RAW = [
    (1, "Sphere", sphere, 30, -6, 6),
    (2, "Quartic", quartic, 30, -1.28, 1.28),
    (3, "Powell Sum", powell_sum, 30, -1, 1),
    (4, "Schwefel 2.20", schwefel_2_20, 30, -100, 100),
    (5, "Schwefel 2.21", schwefel_2_21, 30, -100, 100),
    (6, "Step Function", step_function, 30, -100, 100),
    (7, "Stepint Function", stepint_function, 30, -5.12, 5.12),
    (8, "Schwefel 1.2", schwefel_1_2, 10, -100, 100),
    (9, "Schwefel 2.22", schwefel_2_22, 30, -100, 100),
    (10, "Schwefel 2.23", schwefel_2_23, 30, -10, 10),
    (11, "Rosenbrock", rosenbrock, 30, -5, 10),
    (12, "Brown", brown, 30, -1, 4),
    (13, "Dixon-Price", dixon_price, 30, -10, 10),
    (14, "Powell's Singular", powell_singular, 30, -10, 10),
    (15, "Zakharov", zakharov, 30, -5, 10),
    (16, "Xin-She Yang", xin_she_yang, 30, -10, 10),
    (17, "Three-Hump Camel-Back", three_hump_camel_back, 2, -5, 5),
    (18, "Beale", beale, 2, -4.5, 4.5),
    (19, "Booth", booth, 2, -10, 10),
    (20, "Brent", brent, 2, -10, 10),
    (21, "Matyas", matyas, 2, -10, 10),
    (22, "Schaffer N.4", schaffer_n4, 2, -100, 100),
    (23, "Leon", leon, 2, -1.2, 1.2),
    (24, "Schwefel's No. 2.26", schwefel_226, 30, -500, 500),
    (25, "Rastrigin", rastrigin, 30, -5.12, 5.12),
    (26, "Periodic", periodic, 30, -10, 10),
    (27, "Qing", qing, 30, -500, 500),
    (28, "Alpine N.1", alpine_n1, 30, -10, 10),
    (29, "Ackley", ackley, 30, -5, 5),
    (30, "Salomon", salomon, 10, -5, 5),
    (31, "Styblinski-Tang", styblinski_tang, 30, -5, 5),
    (32, "Griewank", griewank, 10, -10, 10),
    (33, "Xin-She Yang N.4", xin_she_yang_n4, 10, -10, 10),
    (34, "Xin-She Yang N.2", xin_she_yang_n2, 30, -_TWO_PI, _TWO_PI),
    (35, "Generalized Penalized", generalized_penalized, 30, -50, 50),
    (36, "Egg Crate", egg_crate, 2, -np.pi, np.pi),
    (37, "Ackley N.3", ackley_n3, 2, -5, 5),
    (38, "Adjiman", adjiman, 2, -1, 2),
    (39, "Bird", bird, 2, -_TWO_PI, _TWO_PI),
    (40, "Six-Hump Camel-Back", six_hump_camel_back, 2, -5, 5),
    (41, "Branin's RCOS", branin_rcos, 2, -5, 10),
    (42, "Hartman No. 1", hartman1, 3, 0, 1),
    (43, "Hartman No. 2", hartman2, 6, 0, 1),
    (44, "Cross-in-Tray", cross_in_tray, 2, -10, 10),
    (45, "Bartels Conn", bartels_conn, 2, -500, 500),
]

BENCHMARKS: Dict[int, BenchmarkSpec] = {row[0]: BenchmarkSpec(*row) for row in _RAW}
BENCHMARKS_BY_NAME: Dict[str, BenchmarkSpec] = {
    spec.name.lower(): spec for spec in BENCHMARKS.values()
}


def get_benchmark(identifier) -> BenchmarkSpec:
    """Look up a benchmark by numeric id (1-45) or by (case-insensitive) name."""
    if isinstance(identifier, int) or (isinstance(identifier, str) and identifier.isdigit()):
        return BENCHMARKS[int(identifier)]
    spec = BENCHMARKS_BY_NAME.get(str(identifier).lower())
    if spec is None:
        raise KeyError(f"Unknown benchmark function: {identifier!r}")
    return spec


def list_benchmarks() -> str:
    """Return a human-readable table of all registered benchmarks."""
    lines = [f"{'ID':>3}  {'Name':<24} {'n':>3}  {'Bounds'}"]
    for spec in BENCHMARKS.values():
        lines.append(
            f"{spec.id:>3}  {spec.name:<24} {spec.dimension:>3}  "
            f"[{spec.lower_bound:g}, {spec.upper_bound:g}]"
        )
    return "\n".join(lines)
