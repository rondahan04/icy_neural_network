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

        # Composite fitness (three tiers of signal):
        #   (LH - minY) * 2  → partial credit for height reached even without landing on a platform
        #   totalScrolled*10 → primary reward once agent starts climbing consistently
        #   highestFloor*100 → strong bonus per platform landed on
        from icy_tower import LH
        height_credit = float(LH - sim.minY) * 2.0
        return height_credit + sim.totalScrolled * 10.0 + sim.highestFloor * 100.0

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
        Uniform crossover + diversity injection.
        Bottom 10% of offspring are fresh random weights to prevent gene-pool collapse.
        """
        num_random = max(1, self.pop_size // 10)
        children = list(parents)  # elites pass through unchanged
        n = len(parents)
        while len(children) < self.pop_size - num_random:
            a, b = np.random.choice(n, 2, replace=False)
            mask = np.random.rand(len(parents[0])) < 0.5
            child = np.where(mask, parents[a], parents[b]).astype(np.float32)
            children.append(child)
        for _ in range(num_random):
            children.append(random_flat_weights(self._model))
        return children

    # ── Mutation ──────────────────────────────────────────────────────────────

    def _mutate(self, population: list[np.ndarray]) -> list[np.ndarray]:
        """Add Gaussian noise to all non-elite agents."""
        result = []
        for i, w in enumerate(population):
            if i < self.elite_count:
                result.append(w)  # elite agents never mutated
            else:
                noise = (np.random.randn(*w.shape) * self.mutation_std).astype(np.float32)
                result.append(w + noise)
        return result

    # ── Full generation step ──────────────────────────────────────────────────

    def next_generation(self, progress_callback=None) -> dict:
        """
        Run a complete generation cycle.
        Returns stats dict: generation, best_fitness, avg_fitness, best_weights.
        """
        self.evaluate_all(progress_callback)

        elite = self._select_elite()
        new_pop = self._crossover(elite)
        self.population = self._mutate(new_pop)
        self.generation += 1

        best_idx = int(np.argmax(self.fitness))
        return {
            'generation':    self.generation,
            'best_fitness':  float(self.fitness[best_idx]),
            'avg_fitness':   float(np.mean(self.fitness)),
            'best_weights':  self.population[best_idx].copy(),
        }
