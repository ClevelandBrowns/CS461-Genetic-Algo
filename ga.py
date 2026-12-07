"""Genetic algorithm engine.

Population layout: numpy int array of shape (N, N_ACTIVITIES, 3); the last
axis is (room_index, time_index, facilitator_index).
"""

import math
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from data import N_ACTIVITIES, DOMAIN_SIZES
from fitness import evaluate

DOMAIN = np.array(DOMAIN_SIZES)


def make_rng(seed: Optional[int] = None) -> np.random.Generator:
    """PCG64DXSM generator, as suggested in the assignment."""
    return np.random.Generator(np.random.PCG64DXSM(seed))


def random_schedule(rng: np.random.Generator) -> np.ndarray:
    return rng.integers(0, DOMAIN, size=(N_ACTIVITIES, 3))


def random_population(rng: np.random.Generator, n: int) -> np.ndarray:
    return rng.integers(0, DOMAIN, size=(n, N_ACTIVITIES, 3))


def evaluate_population(population: np.ndarray, extras: bool = False) -> np.ndarray:
    return np.array([evaluate(s, extras) for s in population])


def softmax(scores: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable softmax: probabilities that sum to 1."""
    z = (np.asarray(scores, dtype=float) - np.max(scores)) / temperature
    e = np.exp(z)
    return e / e.sum()


def crossover(p1: np.ndarray, p2: np.ndarray, rng: np.random.Generator,
              method: str = "uniform"):
    """Return two children built from copies of the parents' genes.
    The parents themselves are never modified."""
    if method == "single":
        cut = rng.integers(1, N_ACTIVITIES)
        c1 = np.concatenate([p1[:cut], p2[cut:]])
        c2 = np.concatenate([p2[:cut], p1[cut:]])
    elif method == "uniform":
        mask = rng.random(N_ACTIVITIES) < 0.5
        c1 = np.where(mask[:, None], p1, p2)
        c2 = np.where(mask[:, None], p2, p1)
    else:
        raise ValueError(f"unknown crossover method: {method}")
    return c1, c2


def mutate(population: np.ndarray, rate: float, rng: np.random.Generator) -> np.ndarray:
    """Each variable (room, time, facilitator) of each activity is replaced
    with a random value from its own domain with probability `rate`.
    Mutates `population` in place and returns it."""
    mask = rng.random(population.shape) < rate
    if mask.any():
        replacement = rng.integers(0, DOMAIN, size=population.shape)
        population[mask] = replacement[mask]
    return population


def improvement_pct(prev_avg: float, avg: float) -> float:
    """Generation-to-generation improvement of average fitness, in percent of
    the previous average's magnitude (fitness may be negative)."""
    if abs(prev_avg) < 1e-12:
        return math.inf if avg > prev_avg else 0.0
    return (avg - prev_avg) / abs(prev_avg) * 100.0


@dataclass
class GAConfig:
    population_size: int = 500
    mutation_rate: float = 0.01
    min_generations: int = 100
    max_generations: int = 1000
    improvement_threshold: float = 1.0   # percent
    elite: int = 2                       # best schedules carried over unchanged
    crossover: str = "uniform"           # "uniform" or "single"
    temperature: float = 1.0             # softmax temperature
    extras: bool = False                 # optional fitness rules
    seed: Optional[int] = None


@dataclass
class GAResult:
    best_schedule: np.ndarray
    best_fitness: float
    history: list = field(default_factory=list)   # one dict per generation
    population: Optional[np.ndarray] = None
    fitness: Optional[np.ndarray] = None

    @property
    def generations(self) -> int:
        return len(self.history)


def next_generation(population, fitness, cfg: GAConfig, rng) -> np.ndarray:
    """Build the next population from a copy of the parents' genes."""
    n = len(population)
    probs = softmax(fitness, cfg.temperature)
    n_children = n - cfg.elite
    n_pairs = math.ceil(n_children / 2)
    parent_idx = rng.choice(n, size=(n_pairs, 2), p=probs)

    children = np.empty((n_pairs * 2, N_ACTIVITIES, 3), dtype=population.dtype)
    for k, (i, j) in enumerate(parent_idx):
        children[2 * k], children[2 * k + 1] = crossover(
            population[i], population[j], rng, cfg.crossover)
    children = mutate(children[:n_children], cfg.mutation_rate, rng)

    if cfg.elite:
        elite_idx = np.argsort(fitness)[-cfg.elite:]
        children = np.concatenate([population[elite_idx].copy(), children])
    return children


def run(cfg: GAConfig, on_generation: Optional[Callable[[dict], None]] = None) -> GAResult:
    """Run the GA until at least `min_generations` have passed and the average
    fitness improves by less than `improvement_threshold` percent (or
    `max_generations` is reached)."""
    rng = make_rng(cfg.seed)
    population = random_population(rng, cfg.population_size)
    history = []
    prev_avg = None
    best_schedule, best_fitness = None, -math.inf

    for gen in range(1, cfg.max_generations + 1):
        fitness = evaluate_population(population, cfg.extras)
        best_i = int(np.argmax(fitness))
        avg = float(fitness.mean())
        imp = None if prev_avg is None else improvement_pct(prev_avg, avg)
        row = {
            "generation": gen,
            "best": float(fitness[best_i]),
            "average": avg,
            "worst": float(fitness.min()),
            "improvement_pct": imp,
            "mutation_rate": cfg.mutation_rate,
            "best_schedule": population[best_i].copy(),
        }
        history.append(row)
        if row["best"] > best_fitness:
            best_fitness, best_schedule = row["best"], population[best_i].copy()
        if on_generation:
            on_generation(row)

        if gen >= cfg.min_generations and imp is not None and imp < cfg.improvement_threshold:
            break
        prev_avg = avg
        population = next_generation(population, fitness, cfg, rng)

    return GAResult(best_schedule, best_fitness, history, population, fitness)


def tune_mutation_rate(cfg: GAConfig, min_rate: float = 1e-4,
                       on_run: Optional[Callable[[dict], None]] = None) -> list:
    """Start at cfg.mutation_rate and keep halving it while the final average
    fitness keeps improving. Returns one summary dict per rate tried."""
    results = []
    rate = cfg.mutation_rate
    prev_avg = -math.inf
    while rate >= min_rate:
        run_cfg = GAConfig(**{**cfg.__dict__, "mutation_rate": rate})
        res = run(run_cfg)
        summary = {
            "mutation_rate": rate,
            "best": res.best_fitness,
            "final_average": res.history[-1]["average"],
            "generations": res.generations,
            "result": res,
        }
        results.append(summary)
        if on_run:
            on_run(summary)
        if summary["final_average"] <= prev_avg:
            break
        prev_avg = summary["final_average"]
        rate /= 2
    return results
