"""
train_headless.py — long-run headless training with curriculum learning.

No display, no Gradio. Logs progress to stdout + training.log.
Warm-starts from best_weights.json. Saves best weights every generation.

Usage:
    caffeinate -i python3 train_headless.py
"""

import os, json, time, signal, sys
import numpy as np

if 'KERAS_BACKEND' not in os.environ:
    os.environ['KERAS_BACKEND'] = 'jax'

from genetic_algorithm import GeneticAlgorithm
from neural_net import (
    build_model, set_flat_weights, get_flat_weights,
    save_best_weights, random_flat_weights,
    INPUT_SIZE, HIDDEN1, HIDDEN2, OUTPUT_SIZE,
)
from icy_tower import IcyTower as IcyTowerSim

# ── Hyperparameters ───────────────────────────────────────────────────────────
POP_SIZE       = 200
NUM_GENS       = 2000
ELITE_COUNT    = 20
MUTATION_STD   = 0.1
RENDER_EVERY   = 8    # frames between physics ticks (higher = faster, less visual)
GEN_TIMEOUT    = 180  # seconds per generation hard kill
OUTPUT_PATH    = os.path.join(os.path.dirname(__file__), 'best_weights.json')
LOG_PATH       = os.path.join(os.path.dirname(__file__), 'training.log')

# ── Curriculum thresholds ─────────────────────────────────────────────────────
PHASE1_THRESH  = 3_000.0   # 5-gen trailing avg to advance phase 0→1
PHASE2_THRESH  = 15_000.0  # 5-gen trailing avg to advance phase 1→2

# ── Fast numpy inference (avoids Keras overhead) ──────────────────────────────
_SHAPES = [
    (INPUT_SIZE, HIDDEN1), (HIDDEN1,),
    (HIDDEN1, HIDDEN2),    (HIDDEN2,),
    (HIDDEN2, OUTPUT_SIZE),(OUTPUT_SIZE,),
]
_SIZES = [int(np.prod(s)) for s in _SHAPES]
_OFFS  = [0] + list(np.cumsum(_SIZES))

def np_forward(w, state):
    w1 = w[_OFFS[0]:_OFFS[1]].reshape(_SHAPES[0])
    b1 = w[_OFFS[1]:_OFFS[2]]
    w2 = w[_OFFS[2]:_OFFS[3]].reshape(_SHAPES[2])
    b2 = w[_OFFS[3]:_OFFS[4]]
    w3 = w[_OFFS[4]:_OFFS[5]].reshape(_SHAPES[4])
    b3 = w[_OFFS[5]:_OFFS[6]]
    h1 = np.maximum(0.0, state @ w1 + b1)
    h2 = np.maximum(0.0, h1 @ w2 + b2)
    return 1.0 / (1.0 + np.exp(-(h2 @ w3 + b3)))

# ── Template sequence ─────────────────────────────────────────────────────────
def _get_template_sequence(phase, rng_seed):
    if phase == 0:
        return [0]
    if phase == 1:
        return [0, 1, 2]
    rng = np.random.default_rng(rng_seed)
    return rng.permutation(10).tolist()

# ── Run one generation ────────────────────────────────────────────────────────
def run_generation(weights_list, gen_seed, template_sequence):
    n = len(weights_list)
    sims = [IcyTowerSim() for _ in range(n)]
    states = np.array(
        [s.reset(seed=gen_seed, template_sequence=template_sequence) for s in sims],
        dtype=np.float32,
    )
    deadline = time.monotonic() + GEN_TIMEOUT
    while not all(s.done for s in sims):
        if time.monotonic() > deadline:
            for s in sims: s.done = True
            break
        for i in range(n):
            if sims[i].done:
                continue
            try:
                out = np_forward(weights_list[i], states[i])
                new_state, _, _ = sims[i].step(
                    bool(out[0] > 0.5), bool(out[1] > 0.5), bool(out[2] > 0.5),
                )
                states[i] = new_state
            except Exception:
                sims[i].done = True
    return sims

# ── Warm-start ────────────────────────────────────────────────────────────────
def _load_best_flat():
    if not os.path.exists(OUTPUT_PATH):
        return None
    try:
        with open(OUTPUT_PATH) as f:
            data = json.load(f)
        m = build_model()
        m.set_weights([np.array(w, dtype=np.float32) for w in data['weights']])
        return get_flat_weights(m)
    except Exception:
        return None

# ── Graceful ctrl-c ───────────────────────────────────────────────────────────
_stop = False
def _handle_sigint(sig, frame):
    global _stop
    print('\n[interrupted] finishing current generation then saving...')
    _stop = True
signal.signal(signal.SIGINT, _handle_sigint)

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    log = open(LOG_PATH, 'a')
    def out(msg):
        print(msg, flush=True)
        log.write(msg + '\n')
        log.flush()

    out('=' * 65)
    out(f'  Icy Tower Headless Training  —  {time.strftime("%Y-%m-%d %H:%M:%S")}')
    out(f'  pop={POP_SIZE}  gens={NUM_GENS}  elite={ELITE_COUNT}  mut={MUTATION_STD}')
    out(f'  timeout/gen={GEN_TIMEOUT}s  output={OUTPUT_PATH}')
    out('=' * 65)

    ga = GeneticAlgorithm(pop_size=POP_SIZE, elite_count=ELITE_COUNT,
                          mutation_std=MUTATION_STD)

    seed_flat = _load_best_flat()
    if seed_flat is not None:
        n = len(seed_flat)
        third = POP_SIZE // 3
        tmp = build_model()
        for i in range(third):
            ga.population[i] = seed_flat + np.random.randn(n).astype(np.float32) * 0.02
        for i in range(third, 2 * third):
            ga.population[i] = seed_flat + np.random.randn(n).astype(np.float32) * 0.15
        for i in range(2 * third, POP_SIZE):
            ga.population[i] = random_flat_weights(tmp)
        ga._last_best = -np.inf
        out('  Warm-start: loaded best_weights.json (3-zone seeding)')
    else:
        out('  Cold start: random population')

    best_history, avg_history = [], []
    curriculum_phase = 0
    overall_best = -np.inf
    t_start = time.monotonic()

    for gen in range(1, NUM_GENS + 1):
        if _stop:
            break

        gen_seed = int(np.random.randint(0, 2**31))
        template_sequence = _get_template_sequence(curriculum_phase, gen_seed)

        t0 = time.monotonic()
        sims = run_generation(ga.population, gen_seed, template_sequence)
        gen_secs = time.monotonic() - t0

        # Fitness
        for i, sim in enumerate(sims):
            ga.fitness[i] = float((600 - sim.minY) * 0.5 + sim.highestFloor * 1000)

        best_idx = int(np.argmax(ga.fitness))
        best = float(ga.fitness[best_idx])
        avg  = float(np.mean(ga.fitness))
        best_history.append(best)
        avg_history.append(avg)

        # Save best weights
        if best > overall_best:
            overall_best = best
            export = build_model()
            set_flat_weights(export, ga.population[best_idx])
            save_best_weights(export, OUTPUT_PATH)
            saved_marker = ' ★'
        else:
            saved_marker = ''

        # Curriculum phase advancement (trailing 5-gen avg)
        prev_phase = curriculum_phase
        if len(avg_history) >= 5:
            trail = float(np.mean(avg_history[-5:]))
            if curriculum_phase == 0 and trail >= PHASE1_THRESH:
                curriculum_phase = 1
            elif curriculum_phase == 1 and trail >= PHASE2_THRESH:
                curriculum_phase = 2

        phase_note = f' → Phase {curriculum_phase}!' if curriculum_phase != prev_phase else ''

        elapsed = time.monotonic() - t_start
        out(
            f'  Gen {gen:4d}/{NUM_GENS}'
            f'  best={best:10.0f}  avg={avg:8.0f}'
            f'  floor={max(s.highestFloor for s in sims):3d}'
            f'  mut={ga.mutation_std:.3f}'
            f'  P{curriculum_phase}'
            f'  {gen_secs:.1f}s'
            f'  total={elapsed/60:.1f}m'
            f'{saved_marker}{phase_note}'
        )

        # Evolve
        ga._adapt_mutation(best)
        elite         = ga._select_elite()
        new_pop       = ga._crossover(elite)
        ga.population = ga._mutate(new_pop)
        ga.generation += 1

    out('=' * 65)
    out(f'  Done. Overall best fitness: {overall_best:.0f}')
    out(f'  Weights saved to: {OUTPUT_PATH}')
    out(f'  Total time: {(time.monotonic()-t_start)/60:.1f}m')
    out('=' * 65)
    log.close()


if __name__ == '__main__':
    main()
