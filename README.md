# Icy Tower — Neural Network AI

A genetic algorithm that evolves a neural network to play Icy Tower. The AI learns to jump between platforms and climb as high as possible.

## Training Evolution

<video src="training_showcase.mp4" controls width="680" style="display:block;margin:16px 0"></video>

> Chart (left) builds over 2,000 generations. Best agent gameplay (right) shows the final trained result.

## Best Run

<video src="best_score_cropped.mp4" controls width="340" style="display:block;margin:16px 0"></video>

> Floor 179 — trained agent on the fixed template layout it was optimized on.

---

## How It Works

### Neural Network

| Property | Value |
|----------|-------|
| Architecture | 14 → 16 → 8 → 3 |
| Hidden activations | ReLU |
| Output activation | Sigmoid (threshold 0.5 → boolean) |
| Total parameters | 403 |

**Inputs (14):** player x, y, vy, grounded flag, combo timer, wall-jump flag + 3 nearest platforms (x, y, width each).

**Outputs (3):** move left, move right, jump.

---

### Fitness Function

```
fitness = (LH - minY) * 0.5  +  highestFloor * 1000
```

**Why this function?**

The goal is to climb as high as possible, so floor number must dominate — and the `× 1000` factor ensures reaching floor N is always worth more than any amount of sub-floor height credit. Without this dominance, an agent could score highly by hovering near the ground making tiny upward movements without ever landing on a platform.

The `(LH - minY) * 0.5` height-credit term exists specifically to bootstrap learning in the first generations. Before any agent has landed on a platform (floor = 0 for everyone), the GA would have no fitness gradient to select on and mutations would be random walks. The height credit gives a weak signal — agents that jump higher survive slightly longer in selection — which is enough to guide the population toward learning basic jumping mechanics before the floor bonus kicks in.

This two-part design means:
- **Early training**: height credit differentiates agents that barely leave the ground from those that jump well.
- **Later training**: floor count completely dominates, so the GA optimises for actual platform climbing rather than altitude tricks.

---

### Genetic Algorithm

| Parameter | Value |
|-----------|-------|
| Population | 200 agents |
| Elite (unchanged) | 20 (top 10 %) |
| Mutation σ | 0.10 — adaptive |
| Crossover | Layer-wise: swap whole kernel+bias pairs |
| Diversity | Bottom 10 % replaced with random agents each gen |
| Generations | 2,000 |
| Timeout per gen | 180 s hard kill |

**Adaptive mutation:** if the best fitness does not improve for 5 consecutive generations the mutation σ doubles; after any improvement it decays back toward 0.10. This prevents the population from stagnating in a local optimum without permanently widening the search.

**Layer-wise crossover:** rather than mixing individual weights, whole layers are selected from one parent or the other. This preserves learned feature detectors inside each layer, which would be destroyed by weight-level mixing.

---

### Training Process — 3 Phases

The training curriculum progressively increases difficulty so the network builds skills in the right order instead of trying to solve everything at once.

| Phase | Platform Layout | Advancement Trigger |
|-------|----------------|---------------------|
| **0 — Basic physics** | Single easiest template (widest platforms, smallest gaps) | avg fitness ≥ 3,000 |
| **1 — Memorise a tower** | Fixed 3-template sequence [T0 → T1 → T2] | avg fitness ≥ 15,000 |
| **2 — Generalise** | All 10 templates shuffled randomly each generation | runs to end |

**Phase 0** forces agents to master the physics before worrying about layout variation. The easiest template has wide platforms and short gaps so any agent that learns to jump and land gets rewarded quickly.

**Phase 1** introduces a fixed multi-template tower. The agent can still memorise the sequence, but now has to chain platforms of different widths and positions. The fixed sequence means the GA can measure real progress — the same seed is used every generation so fitness differences come from the weights, not from lucky platform draws.

**Phase 2** shuffles the template order per generation using a per-generation fixed seed (same seed within a generation across all agents, different seed between generations). This removes platform luck from selection — every agent in a generation faces exactly the same layout — while still training generalisation across the 10 templates.

**Per-generation fixed seed:** without this, a lucky agent might score highly just because its randomly-generated platforms happened to be easy. The fixed seed means fitness differences are caused by weights, not luck.

---

## Files

| File | Purpose |
|------|---------|
| `game.js` + `index.html` | Playable JS game — human or AI mode |
| `icy_tower.py` | Headless Python sim — exact physics copy of `game.js` |
| `neural_net.py` | Keras model definition + weight serialisation |
| `genetic_algorithm.py` | GA: selection, crossover, mutation, adaptive σ |
| `train_dashboard.py` | Dark training dashboard (FastAPI + SSE) |
| `train_headless.py` | Headless long-run trainer (use with `caffeinate`) |
| `best_weights.json` | Trained weights — loaded by JS game and Python sim |
| `training.log` | Per-generation log from last 2,000-gen run |
| `make_video.py` | Generates cinematic training showcase video |
| `best_score_cropped.mp4` | Best recorded run — browser chrome cropped out |

---

## Running

### Play the Game
Open `index.html` in a browser. Click **AI Mode** to watch the trained agent.

### Training Dashboard
```bash
python3 train_dashboard.py
# Open http://localhost:7860
```
Configure population/generations, tick **Warm Start** to continue from saved weights, hit Start.

### Headless Long-Run Training
```bash
caffeinate -i python3 train_headless.py
tail -f training.log
```

### Generate Presentation Video
```bash
python3 make_video.py
# Outputs training_showcase.mp4
```

---

## Results

| Metric | Value |
|--------|-------|
| Best floor (training template) | 179 |
| Training generations | 2,000 |
| Population size | 200 |
| Elite count | 20 |
| Total training time | ~5 h 50 m |
| Peak best fitness | 179,225 |
| Avg fitness (final gens) | ~30,000–46,000 |
