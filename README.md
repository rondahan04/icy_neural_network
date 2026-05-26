# Icy Tower — Neural Network AI

A genetic algorithm that evolves a neural network to play Icy Tower. The AI learns to jump between platforms and climb as high as possible.

## How It Works

### Neural Network
- **Architecture:** 14 inputs → 16 → 8 → 3 outputs (left, right, jump)
- **Inputs:** Player position, velocity, jump state + 3 nearest platforms (x, y, width)
- **Outputs:** Sigmoid probabilities, threshold at 0.5 for boolean actions

### Genetic Algorithm
- **Population:** 200 agents evaluated in parallel each generation
- **Selection:** Top elite agents preserved unchanged
- **Crossover:** Layer-wise — swaps whole kernel+bias pairs between parents
- **Mutation:** Gaussian noise, adaptive std (doubles after 5 stagnant gens, decays on improvement)
- **Diversity:** Bottom 10% replaced with random agents each generation

### Curriculum Learning (3 phases)
| Phase | Layout | Trigger |
|-------|--------|---------|
| 0 | Single easiest template — learn basic physics | Start |
| 1 | Fixed 3-template tower sequence — memorize a tower | avg fitness ≥ 3,000 |
| 2 | All 10 templates shuffled per gen — generalize | avg fitness ≥ 15,000 |

### Fitness Function
```
fitness = (LH - minY) * 0.5 + highestFloor * 1000
```
Floor reached dominates. Small height credit bootstraps learning before first platform landing.

## Files

| File | Purpose |
|------|---------|
| `game.js` + `index.html` | Playable JS game — human or AI mode |
| `icy_tower.py` | Headless Python sim — exact physics copy of game.js |
| `neural_net.py` | Keras model definition + weight serialization |
| `genetic_algorithm.py` | GA: selection, crossover, mutation, adaptive std |
| `train_dashboard.py` | Custom dark training dashboard (FastAPI + SSE) |
| `train_headless.py` | Headless long-run training (no UI, use with caffeinate) |
| `best_weights.json` | Trained weights — loaded by both JS game and Python sim |
| `training.log` | Per-generation log from last training run |
| `make_video.py` | Generates presentation video from training log + AI gameplay |

## Running

### Play the Game
Open `index.html` in a browser. Press **AI Mode** to watch the trained agent play.

### Training Dashboard
```bash
python3 train_dashboard.py
# Open http://localhost:7860
```
Configure population/generations, enable warm start to continue from current best weights, hit Start.

### Long Headless Training
```bash
caffeinate -i python3 train_headless.py
# tail -f training.log to monitor
```

### Generate Presentation Video
```bash
python3 make_video.py
# Outputs training_video.mp4
```

## Results

Best weights reach **floor 179** consistently on the training template layout. The agent learned to navigate the fixed platform sequence reliably across all 2,000 training generations.

| Metric | Value |
|--------|-------|
| Best floor (training template) | 179 |
| Training generations | 2,000 |
| Population size | 200 |
| Total training time | ~5h 50m |
| Avg fitness (final gens) | ~30,000–46,000 |
