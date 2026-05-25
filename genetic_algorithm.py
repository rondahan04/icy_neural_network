import os
import numpy as np
if 'KERAS_BACKEND' not in os.environ:
    os.environ['KERAS_BACKEND'] = 'jax'

import keras
from neural_net import build_model, get_flat_weights, set_flat_weights, random_flat_weights
from icy_tower import IcyTower as IcyTowerSim   # headless game, zero sim gap


class GeneticAlgorithm:
    """
    Genetic Algorithm that evolves neural network weights to play Icy Tower.

    Population: list of flat numpy arrays (one per agent).
    Each array encodes all weights + biases of a Keras feedforward NN.

    Each generation:
      1. evaluate  — simulate every agent, record fitness (height climbed)
      2. select    — keep top elite_count agents unchanged
      3. crossover — breed remaining slots from the elite pool
      4. mutate    — add Gaussian noise to non-elite offspring
    """

    def __init__(
        self,
        pop_size: int = 50,
        elite_count: int = 10,
        mutation_std: float = 0.1,
    ):
        self.pop_size = pop_size
        self.elite_count = elite_count
        self.mutation_std = mutation_std
        self.generation = 0

        # One shared Keras model — weights swapped per agent for inference
        self._model = build_model()

        # Initialise population with random weights
        self.population: list[np.ndarray] = [
            random_flat_weights(self._model) for _ in range(pop_size)
        ]
        self.fitness = np.zeros(pop_size, dtype=np.float32)

        # Adaptive mutation state
        self._stagnant_gens = 0
        self._last_best = -np.inf

        # Layer boundaries for layer-wise crossover: [w1+b1, w2+b2, w3+b3]
        # Derived from model weight shapes so stays in sync with architecture changes.
        sizes = [int(np.prod(w.shape)) for w in self._model.weights]
        # Pair consecutive (kernel, bias) into layers
        self._layer_splits: list[int] = []
        acc = 0
        for k, b in zip(sizes[::2], sizes[1::2]):
            acc += k + b
            self._layer_splits.append(acc)

    # ── Evaluation ────────────────────────────────────────────────────────────

    def _run_agent(self, flat_weights: np.ndarray) -> float:
        set_flat_weights(self._model, flat_weights)
        sim = IcyTowerSim()
        state = sim.reset()
        done = False
        while not done:
            inp = state[np.newaxis].astype(np.float32)           # shape (1, 14)
            out = np.array(self._model(inp, training=False))[0]  # shape (3,)
            left  = bool(out[0] > 0.5)
            right = bool(out[1] > 0.5)
            jump  = bool(out[2] > 0.5)
            state, _, done = sim.step(left, right, jump)

        # Floor is the primary goal.
        # Height credit (tiny) gives nonzero signal in Gen 1 before any agent lands on a platform.
        # Once floor > 0, floor*1000 dominates — agents that reach higher floors always win.
        from icy_tower import LH
        height_credit = float(LH - sim.minY) * 0.5
        return height_credit + float(sim.highestFloor) * 1000.0

    def evaluate_all(self, progress_callback=None):
        """Evaluate every agent in the population; optionally call progress_callback(i, fitness)."""
        for i, weights in enumerate(self.population):
            self.fitness[i] = self._run_agent(weights)
            if progress_callback:
                progress_callback(i, self.fitness[i])

    # ── Selection ─────────────────────────────────────────────────────────────

    def _select_elite(self) -> list[np.ndarray]:
        """Return the top elite_count agents by fitness (descending)."""
        ranked = np.argsort(self.fitness)[::-1]
        return [self.population[i].copy() for i in ranked[: self.elite_count]]

    # ── Crossover ─────────────────────────────────────────────────────────────

    def _crossover(self, parents: list[np.ndarray]) -> list[np.ndarray]:
        """
        Layer-wise crossover: each layer (kernel+bias pair) is taken wholesale
        from one parent. Preserves intra-layer weight coordination.
        Bottom 10% of offspring are fresh random weights for diversity.
        """
        num_random = max(1, self.pop_size // 10)
        children = list(parents)  # elites pass through unchanged
        n = len(parents)
        splits = self._layer_splits  # e.g. [240, 376, 403]
        while len(children) < self.pop_size - num_random:
            a, b = np.random.choice(n, 2, replace=False)
            segments_a = np.split(parents[a], splits[:-1])
            segments_b = np.split(parents[b], splits[:-1])
            child_segs = [
                sa if np.random.rand() < 0.5 else sb
                for sa, sb in zip(segments_a, segments_b)
            ]
            children.append(np.concatenate(child_segs).astype(np.float32))
        for _ in range(num_random):
            children.append(random_flat_weights(self._model))
        return children

    # ── Mutation ──────────────────────────────────────────────────────────────

    def _mutate(self, population: list[np.ndarray]) -> list[np.ndarray]:
        """
        Gaussian mutation on non-elite agents with adaptive std.
        std doubles after 5 stagnant generations; decays 10% each improving generation.
        """
        result = []
        for i, w in enumerate(population):
            if i < self.elite_count:
                result.append(w)
            else:
                noise = (np.random.randn(*w.shape) * self.mutation_std).astype(np.float32)
                result.append(w + noise)
        return result

    def _adapt_mutation(self, best_fitness: float):
        """Update mutation_std based on fitness improvement."""
        if best_fitness > self._last_best + 1.0:
            self._stagnant_gens = 0
            self.mutation_std = max(0.01, self.mutation_std * 0.9)
        else:
            self._stagnant_gens += 1
            if self._stagnant_gens >= 5:
                self.mutation_std = min(0.5, self.mutation_std * 2.0)
                self._stagnant_gens = 0
        self._last_best = max(self._last_best, best_fitness)

    # ── Full generation step ──────────────────────────────────────────────────

    def next_generation(self, progress_callback=None) -> dict:
        """
        Run a complete generation cycle.
        Returns stats dict: generation, best_fitness, avg_fitness, best_weights.
        """
        self.evaluate_all(progress_callback)

        best_idx = int(np.argmax(self.fitness))
        self._adapt_mutation(float(self.fitness[best_idx]))

        elite = self._select_elite()
        new_pop = self._crossover(elite)
        self.population = self._mutate(new_pop)
        self.generation += 1

        return {
            'generation':    self.generation,
            'best_fitness':  float(self.fitness[best_idx]),
            'avg_fitness':   float(np.mean(self.fitness)),
            'best_weights':  self.population[best_idx].copy(),
            'mutation_std':  self.mutation_std,
        }
