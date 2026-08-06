# Icy Tower — Neural Network AI

A genetic algorithm that evolves a 403-parameter neural network to play Icy
Tower. No gradients, no reward shaping beyond a two-term fitness — just
mutation, layer-wise crossover, and selection over a population of 200 agents.

The same network runs in three places: a headless Python sim for training, a
pygame renderer for watching, and the browser game's **AI Mode**, which loads
the exported weights and re-implements the forward pass in vanilla JS.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-3-D00000?logo=keras&logoColor=white)
![JAX](https://img.shields.io/badge/backend-JAX-8A2BE2)
![NumPy](https://img.shields.io/badge/NumPy-1.24%2B-013243?logo=numpy&logoColor=white)
![pygame](https://img.shields.io/badge/pygame-2.0%2B-4CAF50)
![No RL lib](https://img.shields.io/badge/GA-hand--rolled-4c1)

---

## Results

[![Training showcase](docs/training_showcase.png)](training_showcase.mp4)

> **[▶ Watch the training showcase (MP4)](training_showcase.mp4)** — fitness and
> best-floor charts building over 2,000 generations, with the trained agent
> playing alongside.

[![Best recorded run](docs/best_run.png)](best_score_cropped.mp4)

> **[▶ Watch the best recorded run (MP4)](best_score_cropped.mp4)**

| Metric                                        | Value                                                  |
| --------------------------------------------- | ------------------------------------------------------ |
| Best floor reached                            | **179** (generation 1, Phase 0 — see the caveat below) |
| Best floor under Phase 2 (shuffled templates) | ~81–104, typically ~90                                 |
| Final generation                              | best 83,231 (floor 83), avg 35,165                     |
| Peak fitness                                  | 179,225                                                |
| Generations                                   | 2,000                                                  |
| Population / elite                            | 200 / 20                                               |
| Wall-clock                                    | 350.5 min (~5 h 50 m)                                  |

> **Read the headline number carefully.** That 179 was scored in **generation
> 1**, by a warm-started population, on Phase 0's _easiest fixed template_. It
> is not the product of 2,000 generations of search, and it is not comparable to
> the floor ~90 figures, which are measured on Phase 2's randomly shuffled
> templates — a much harder task. The run logged exactly **one** new-best save
> (`★`), at generation 1, so `best_weights.json` as shipped is essentially the
> warm-start seed: the 2,000-generation run never beat its own starting point.
> See [Known gaps](#known-gaps) for why.

---

## How it works

```mermaid
flowchart TD
    subgraph T["Training (Python)"]
        GA[genetic_algorithm.py<br/>population of 200 flat weight vectors]
        GA -->|weights| EV[run_generation<br/>np_forward, no Keras in the loop]
        EV -->|left/right/jump| SIM[icy_tower.py<br/>headless port of game.js]
        SIM -->|14-dim state| EV
        SIM -->|minY, highestFloor| FIT["fitness =<br/>(LH − minY)·0.5 + floor·1000"]
        FIT --> SEL[elite select → layer-wise crossover<br/>→ adaptive Gaussian mutation]
        SEL --> GA
        FIT -->|new best| W[(best_weights.json)]
    end

    W -->|fetch| JS[game.js AI Mode<br/>nnForward + aiGameState]
    W -->|load| PY[icy_tower.py --ai<br/>pygame render]
    GA -.->|live charts| DASH[train_dashboard.py<br/>FastAPI + SSE, :7860]
```

The key design constraint is **zero sim-to-real gap**: `icy_tower.py` is a
line-for-line port of `game.js`, and `game.js`'s `aiGameState()` builds its
input vector with the same normalisation as the Python `_state()`. An agent
evolved against the Python sim behaves identically in the browser.

### Network

| Property          | Value                                   |
| ----------------- | --------------------------------------- |
| Architecture      | 14 → 16 → 8 → 3                         |
| Hidden activation | ReLU                                    |
| Output activation | Sigmoid, thresholded at 0.5 → boolean   |
| Parameters        | 403                                     |
| Init              | He normal for kernels, zeros for biases |

**Inputs (14), all normalised:**

| #    | Input                                 | Normalisation                               |
| ---- | ------------------------------------- | ------------------------------------------- |
| 1    | Player x                              | `(x − WALL_WIDTH) / PLAY_WIDTH`             |
| 2    | Height above ground                   | `clip((GROUND_TOP − y) / GROUND_TOP, 0, 1)` |
| 3    | X velocity                            | `clip(velX / PLAYER_SPEED, −1, 1)`          |
| 4    | Y velocity                            | `clip(velY / 20, −1, 1)`                    |
| 5    | Grounded flag                         | `0` or `1`                                  |
| 6–14 | 3 nearest platforms × (Δx, Δy, width) | Δ relative to player centre, over `LW`/`LH` |

Platforms are ordered **above the player first** (nearest first), then those at
or below as a fallback. Sorting purely by `|Δy|` would feed the agent the
platform it just left; the agent only cares about what it can still jump to.

The grounded flag is passed as `wasOnGround` — the value from _before_ the
frame's flag reset — because the sim's state vector reflects end-of-previous-frame
grounding. Passing the post-reset value silently desyncs the browser agent from
the trained one.

**Outputs (3):** `[move left, move right, jump]`, each an independent sigmoid.
Both directions can fire at once; the sim applies both and they cancel.

### Fitness

```
fitness = (LH − minY) × 0.5  +  highestFloor × 1000
```

Floor count must dominate, and `× 1000` guarantees it: reaching floor N is
always worth more than any amount of sub-floor height credit. Without that
dominance an agent could farm fitness by hovering near the ground making small
upward hops without ever landing on a platform.

The height-credit term exists purely to bootstrap generation 1. Before any agent
has landed on a platform every floor count is 0, so the GA would have no gradient
to select on and mutation would be a random walk. Height credit gives a weak but
non-flat signal — agents that jump higher rank higher — which is enough to steer
the population toward basic jumping before the floor bonus takes over.

### Genetic algorithm

| Parameter                          | Value                             |
| ---------------------------------- | --------------------------------- |
| Population                         | 200                               |
| Elite (passed through unchanged)   | 20 (top 10%)                      |
| Fresh random agents per generation | 20 (bottom 10%)                   |
| Mutation σ                         | 0.10, adaptive within [0.01, 0.5] |
| Crossover                          | Layer-wise uniform                |
| Generation timeout                 | 180 s hard kill                   |
| Episode cap                        | 3,600 frames (60 s at 60 fps)     |

**Layer-wise crossover.** Each `(kernel, bias)` pair is taken wholesale from one
parent or the other, rather than mixing individual weights. A layer's weights
are only meaningful in combination — weight-level mixing would shred whatever
feature detectors either parent had learned. The split points are derived from
the model's actual weight shapes, so they stay correct if the architecture
changes.

**Adaptive mutation σ.** Improve on the best fitness and σ decays 10% (floor
0.01); go 5 generations without improving and σ doubles (ceiling 0.5). The idea
is to widen the search out of a local optimum without permanently destabilising
it. In practice this run pinned σ at the 0.5 ceiling almost immediately and
stayed there — see [Known gaps](#known-gaps).

**Elitism detail.** Elites are exempt from mutation (`_mutate` skips indices
below `elite_count`), so the best agents are never degraded by noise.

### Curriculum

Three phases of increasing layout difficulty, drawn from 10 hand-authored
platform templates (`PLATFORM_TEMPLATES` in `icy_tower.py`, 10 floors each,
ordered easiest → hardest).

| Phase             | Templates                                  | Advances when                       |
| ----------------- | ------------------------------------------ | ----------------------------------- |
| 0 — physics       | `[0]` — widest platforms, gentlest spacing | 5-gen trailing avg fitness ≥ 3,000  |
| 1 — chain a tower | `[0, 1, 2]` fixed sequence                 | 5-gen trailing avg fitness ≥ 15,000 |
| 2 — generalise    | all 10, shuffled per generation            | runs to the end                     |

**Per-generation fixed seed.** Every agent within a generation faces the exact
same layout, and the layout changes between generations. Without this, an agent
could top the rankings purely because its randomly drawn platforms happened to
be easy — fitness differences would encode luck rather than weights.

---

## Quickstart

```bash
git clone https://github.com/rondahan04/icy_neural_network.git
cd icy_neural_network

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install fastapi uvicorn        # required by train_dashboard.py — see Known gaps
```

Keras 3 is backend-agnostic; every entry point sets `KERAS_BACKEND=jax` unless
you have already set it. Export a different backend to override.

### Watch the trained agent

```bash
# In the browser — click "Load AI"
python3 -m http.server 8080        # or: npm start
# → http://localhost:8080

# Or in pygame
python3 icy_tower.py --ai
```

Serve over HTTP, not `file://` — AI Mode `fetch`es `best_weights.json`, and the
file protocol blocks it.

### Play it yourself

```bash
python3 icy_tower.py               # pygame
python3 -m http.server 8080        # browser
```

### Train

| Command                                   | What it does                                                                                                                                                |
| ----------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `caffeinate -i python3 train_headless.py` | The real trainer. 200 pop × 2,000 gens, curriculum, warm start, logs to `training.log`, saves on every new best. `caffeinate` stops macOS sleeping mid-run. |
| `python3 train_dashboard.py`              | Dark web dashboard on `http://localhost:7860` (FastAPI + server-sent events). Configure population/generations, toggle warm start, watch live charts.       |
| `python3 train.py`                        | Minimal 50 × 100 run with a live matplotlib window. Good for a quick sanity check.                                                                          |
| `python3 train_gradio.py`                 | The older Gradio UI, superseded by `train_dashboard.py`.                                                                                                    |

Follow a headless run with `tail -f training.log`. `Ctrl-C` is handled — it
finishes the current generation and saves before exiting.

Hyperparameters are module constants at the top of each trainer (`POP_SIZE`,
`NUM_GENS`, `ELITE_COUNT`, `MUTATION_STD`, `GEN_TIMEOUT`, `PHASE1_THRESH`,
`PHASE2_THRESH`) — there is no CLI argument parsing.

### Tests

```bash
python3 -m unittest test_icy_tower -v
```

Four regression tests pinning the Python port to `game.js` behaviour: the
speed-multiplier score, the combo landing bonus, that a run survives past frame
600, and that a platform starts falling after 240 frames of standing.

> `npm test` is **not** wired up — it is still the npm placeholder that exits 1.
> Use the `unittest` command above.

### Regenerate the showcase video

```bash
python3 make_video.py              # → training_showcase.mp4
```

Requires `ffmpeg` on `PATH`. It reads `training.log` for the chart data and
composites it against the recorded gameplay.

---

## Warm start

Both `train_headless.py` and the dashboard can seed from an existing
`best_weights.json` instead of starting cold. Seeding splits the population
into three equal zones:

| Zone         | Contents             | Purpose                                       |
| ------------ | -------------------- | --------------------------------------------- |
| First third  | seed + `N(0, 0.02)`  | Fine local search around known-good weights   |
| Second third | seed + `N(0, 0.15)`  | Coarser exploration nearby                    |
| Final third  | fresh He-init random | Keeps genuinely new material in the gene pool |

Without the third zone a warm start collapses population diversity immediately
and the GA can only polish what it was given.

---

## Weight format

`best_weights.json` is what couples Python to JavaScript:

```jsonc
{
  "architecture": { "input": 14, "hidden1": 16, "hidden2": 8, "output": 3 },
  "weights": [
    [[...]], [...],   // layer 0: kernel (14×16), bias (16)
    [[...]], [...],   // layer 1: kernel (16×8),  bias (8)
    [[...]], [...]    // layer 2: kernel (8×3),   bias (3)
  ]
}
```

Kernel/bias pairs in Keras layer order. `game.js` reads this directly in
`loadAI()` and runs `nnForward()` — a hand-written ReLU/ReLU/sigmoid pass — so
the browser needs no ML library at all.

---

## Repository layout

| Path                                 | Role                                                                                                                                                                        |
| ------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `icy_tower.py`                       | **The sim.** Line-for-line Python port of `game.js`; `render=True` gives a playable pygame window, `render=False` is the headless training env. Holds `PLATFORM_TEMPLATES`. |
| `neural_net.py`                      | Keras model, flat-weight get/set/random helpers, JSON export                                                                                                                |
| `genetic_algorithm.py`               | Population, elitism, layer-wise crossover, adaptive mutation                                                                                                                |
| `train_headless.py`                  | Long-run trainer: curriculum, warm start, fast NumPy inference, logging                                                                                                     |
| `train_dashboard.py`                 | FastAPI + SSE dashboard on `:7860`                                                                                                                                          |
| `train.py`                           | Small matplotlib-window trainer                                                                                                                                             |
| `train_gradio.py`                    | Superseded Gradio UI (still imported by the dashboard for shared helpers)                                                                                                   |
| `make_video.py`                      | Composites `training.log` charts + gameplay into the showcase MP4                                                                                                           |
| `test_icy_tower.py`                  | Port-fidelity regression tests                                                                                                                                              |
| `game.js`, `index.html`, `style.css` | The browser game, plus AI Mode                                                                                                                                              |
| `best_weights.json`                  | Trained weights — read by both the JS game and the pygame sim                                                                                                               |
| `training.log`                       | Full per-generation log of the 2,000-generation run                                                                                                                         |
| `simulation.py`                      | **Dead code** — superseded by `icy_tower.py`, see [Known gaps](#known-gaps)                                                                                                 |
| `docs/`                              | README poster frames extracted from the videos                                                                                                                              |

---

## Troubleshooting

| Symptom                                           | Cause / fix                                                                                                                        |
| ------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| `ModuleNotFoundError: fastapi` (or `uvicorn`)     | Not in `requirements.txt`. `pip install fastapi uvicorn`.                                                                          |
| AI Mode alerts "Could not load best_weights.json" | Page opened over `file://`, or the file is missing. Serve over HTTP.                                                               |
| Browser agent plays worse than the Python one     | Check `aiGameState()` is still passing `wasOnGround`, not the post-reset `onGround`.                                               |
| Training is very slow                             | Each generation simulates 200 agents to termination. `GEN_TIMEOUT` (180 s) caps the worst case; drop `POP_SIZE` to iterate faster. |
| `mut=0.500` on every log line                     | The adaptive σ ceiling. It means nothing has improved on the best for a long time — not a crash.                                   |
| Fitness collapses right after a phase advance     | Expected. Phase 2 shuffles all 10 templates, including the hardest; scores are not comparable across phases.                       |
| Keras tries to use TensorFlow                     | Every entry point defaults `KERAS_BACKEND=jax` only if unset. Unset your own override or install the backend you asked for.        |
| pygame window never opens                         | `IcyTower(render=False)` is the training default — run `python3 icy_tower.py` directly for the windowed mode.                      |

---

## Known gaps

- **`requirements.txt` is missing `fastapi` and `uvicorn`.** `train_dashboard.py`
  imports both, so the documented dashboard command fails on a fresh install
  until you add them by hand.
- **The 2,000-generation run never improved on its warm start.** Generation 1
  scored 179,225 and no later generation beat it — one `★` in the entire log.
  Two things caused this. First, fitness is not comparable across phases: gen 1
  ran on Phase 0's easiest template, and the curriculum advanced to Phase 2 by
  generation 6, so every subsequent generation was scored on a strictly harder
  task while being compared against an easy-task record. Second, `overall_best`
  is a single global maximum, so once the easy-phase score was banked, no
  Phase 2 result could ever displace it. **Best-weight tracking should be
  per-phase**, or fitness should be normalised by phase difficulty.
- **The curriculum collapses under a warm start.** The Phase 0→1 and 1→2
  thresholds (3,000 and 15,000) are trivially cleared by a warm-started
  population — this run advanced through all three phases in 6 generations, so
  the staged curriculum never actually staged anything. The thresholds only make
  sense for a cold start.
- **Adaptive mutation σ pinned at its 0.5 ceiling** for 1,984 of 2,011 log
  lines. σ only decays on an improvement over the global best, which (per above)
  was unreachable — so it doubled to the ceiling and stayed. The population spent
  the run under maximum noise, which is likely why average fitness plateaued
  around 30–45k.
- **`simulation.py` is dead code.** Nothing imports it; `icy_tower.py` replaced
  it. It has also silently diverged — it normalises height as `y / LH` and sorts
  platforms by `|Δy|`, where the live sim uses height-above-ground and
  above-first ordering, and it caps episodes at 600 frames rather than 3,600.
  The comment in `game.js` still says the JS state vector "must mirror
  simulation.py"; it actually mirrors `icy_tower.py`, which is the correct
  behaviour and a stale comment. Delete the file or restore it as the reference
  port.
- **No hyperparameter CLI.** Every trainer hard-codes its constants; changing
  population or thresholds means editing the module.
- **The agent has never been evaluated on the real game's full ruleset.**
  Training uses templated platform layouts with no enemies, coins, springs, or
  stars. AI Mode in the browser runs against the full game, which contains
  hazards the network has literally never seen.
- **Single trained artifact.** `best_weights.json` is one lineage from one run;
  there is no seed sweep, no held-out template set, and no variance estimate
  across runs.

---

## Attribution

Fan project based on [Icy Tower](https://en.wikipedia.org/wiki/Icy_Tower) by
Free Lunch Design, built for learning. Not affiliated with or endorsed by the
original authors; sprites and audio are derived from the original game and are
included for non-commercial, educational use only.

The game itself lives at
[rondahan04/icy_tower](https://github.com/rondahan04/icy_tower) — this repo
vendors a copy of `game.js` with AI Mode added on top.

Built with [Keras 3](https://keras.io/) on [JAX](https://jax.readthedocs.io/),
NumPy, matplotlib, pygame, and FastAPI.
