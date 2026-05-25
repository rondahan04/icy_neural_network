import json
import os
import numpy as np

# Keras 3 is backend-agnostic; use JAX when TensorFlow is unavailable.
if 'KERAS_BACKEND' not in os.environ:
    os.environ['KERAS_BACKEND'] = 'jax'

import keras
from keras import layers

INPUT_SIZE = 14   # 5 player state + 3 platforms × 3 values
HIDDEN1 = 16
HIDDEN2 = 8
OUTPUT_SIZE = 3   # [left, right, jump]


def build_model() -> keras.Model:
    """
    Feedforward neural network for the Icy Tower AI agent.
    Input:  14-dim normalized game state vector
    Output: 3-dim sigmoid — [P(left), P(right), P(jump)]
    Threshold at 0.5 to get boolean actions.
    """
    model = keras.Sequential([
        layers.Input(shape=(INPUT_SIZE,)),
        layers.Dense(HIDDEN1, activation='relu'),
        layers.Dense(HIDDEN2, activation='relu'),
        layers.Dense(OUTPUT_SIZE, activation='sigmoid'),
    ], name='icy_agent')
    return model


# ── Weight serialization helpers (used by GA for crossover/mutation) ─────────

def get_flat_weights(model: keras.Model) -> np.ndarray:
    """Flatten all Keras weight tensors into a single 1-D numpy array."""
    return np.concatenate([w.numpy().flatten() for w in model.weights])


def set_flat_weights(model: keras.Model, flat: np.ndarray):
    """Restore a flat weight array back into a Keras model."""
    new_weights = []
    idx = 0
    for w in model.weights:
        size = int(np.prod(w.shape))
        new_weights.append(flat[idx: idx + size].reshape(w.shape))
        idx += size
    model.set_weights(new_weights)


def random_flat_weights(model: keras.Model) -> np.ndarray:
    """He init for weight matrices, zero init for biases."""
    parts = []
    for w in model.weights:
        if len(w.shape) == 1:
            parts.append(np.zeros(w.shape, dtype=np.float32))
        else:
            fan_in = w.shape[0]
            parts.append((np.random.randn(*w.shape) * np.sqrt(2.0 / fan_in)).astype(np.float32))
    return np.concatenate([p.flatten() for p in parts])


# ── JSON export (read by the JS game's AI mode) ───────────────────────────────

def save_best_weights(model: keras.Model, path: str = 'best_weights.json'):
    """
    Export weights to JSON so the JS game can load and run the same NN.
    Format:
      { "architecture": {"input": 14, "hidden1": 16, "hidden2": 8, "output": 3},
        "weights": [[layer0_w], [layer0_b], [layer1_w], [layer1_b], ...] }
    """
    payload = {
        'architecture': {
            'input': INPUT_SIZE,
            'hidden1': HIDDEN1,
            'hidden2': HIDDEN2,
            'output': OUTPUT_SIZE,
        },
        'weights': [w.numpy().tolist() for w in model.weights],
    }
    with open(path, 'w') as f:
        json.dump(payload, f)
