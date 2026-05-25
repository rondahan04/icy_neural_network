"""
train_gradio.py — Live Gradio training dashboard for Icy Tower AI.

Run:  python train_gradio.py
Then open http://localhost:7860

Shows all agents playing simultaneously, colored green→red by fitness rank.
Chart below updates each generation with best/avg fitness.
"""

import os
import io
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageOps

if 'KERAS_BACKEND' not in os.environ:
    os.environ['KERAS_BACKEND'] = 'jax'

import json
import gradio as gr

from genetic_algorithm import GeneticAlgorithm
from neural_net import build_model, set_flat_weights, get_flat_weights, save_best_weights
from icy_tower import (
    IcyTower as IcyTowerSim,
    LW, LH, WALL_WIDTH, PLAYER_W, PLAYER_H,
    PLATFORM_SPRITES, HAROLD_FRAMES, _get_platform_type,
    GROUND_TOP, _ASSET_DIR,
)
from neural_net import INPUT_SIZE, HIDDEN1, HIDDEN2, OUTPUT_SIZE

OUTPUT_PATH = os.path.join(os.path.dirname(__file__), 'best_weights.json')

# ── Fast numpy inference (avoids Keras overhead in tight inner loop) ───────────
# Matches Keras Dense layer weight layout: kernel then bias, repeated per layer.

_SHAPES = [
    (INPUT_SIZE, HIDDEN1),   # w1: (14, 16)
    (HIDDEN1,),              # b1: (16,)
    (HIDDEN1,   HIDDEN2),    # w2: (16, 8)
    (HIDDEN2,),              # b2: (8,)
    (HIDDEN2,   OUTPUT_SIZE),# w3: (8, 3)
    (OUTPUT_SIZE,),          # b3: (3,)
]
_SIZES = [int(np.prod(s)) for s in _SHAPES]
_OFFS  = [0] + list(np.cumsum(_SIZES))   # [0, 224, 240, 368, 376, 400, 403]


def np_forward(w: np.ndarray, state: np.ndarray) -> np.ndarray:
    """Feedforward pass using raw numpy — no Keras overhead."""
    w1 = w[_OFFS[0]:_OFFS[1]].reshape(_SHAPES[0])
    b1 = w[_OFFS[1]:_OFFS[2]]
    w2 = w[_OFFS[2]:_OFFS[3]].reshape(_SHAPES[2])
    b2 = w[_OFFS[3]:_OFFS[4]]
    w3 = w[_OFFS[4]:_OFFS[5]].reshape(_SHAPES[4])
    b3 = w[_OFFS[5]:_OFFS[6]]
    h1 = np.maximum(0.0, state @ w1 + b1)
    h2 = np.maximum(0.0, h1 @ w2 + b2)
    return 1.0 / (1.0 + np.exp(-(h2 @ w3 + b3)))


# ── Parallel generation runner ─────────────────────────────────────────────────

GEN_TIMEOUT_SECS = 120   # hard wall-clock kill per generation


def run_generation_parallel(weights_list, render_every=4, gen_seed=None,
                            template_sequence=None):
    """
    Step all agents simultaneously each physics frame.
    - gen_seed: all agents reset with the same seed so platform layouts are
      identical within a generation — eliminates luck from fitness comparisons.
      Pass a different seed each generation so agents must generalize.
    - template_sequence: list of template IDs for curriculum learning (None = random).
    - Any agent that throws an exception is marked done immediately (no retry).
    - If the generation exceeds GEN_TIMEOUT_SECS wall-clock, all survivors
      are killed and the generation ends — prevents infinite-loop hangs.
    Yields (sims, done_list, is_final) every `render_every` frames.
    Final yield: is_final=True after all agents have terminated.
    """
    n = len(weights_list)
    sims = [IcyTowerSim() for _ in range(n)]
    states = np.array(
        [s.reset(seed=gen_seed, template_sequence=template_sequence) for s in sims],
        dtype=np.float32,
    )

    frame = 0
    deadline = time.monotonic() + GEN_TIMEOUT_SECS

    while not all(s.done for s in sims):
        # Wall-clock timeout — kill all remaining agents, end generation
        if time.monotonic() > deadline:
            for s in sims:
                s.done = True
            break

        for i in range(n):
            if sims[i].done:
                continue
            try:
                out = np_forward(weights_list[i], states[i])
                new_state, _, _ = sims[i].step(
                    bool(out[0] > 0.5),
                    bool(out[1] > 0.5),
                    bool(out[2] > 0.5),
                )
                states[i] = new_state
            except Exception:
                sims[i].done = True   # failed agent dies, generation continues

        frame += 1
        if frame % render_every == 0:
            yield sims, [s.done for s in sims], False

    yield sims, [True] * n, True


# ── PIL sprite asset cache ─────────────────────────────────────────────────────

_PIL_ASSETS: dict = {}


def _pil_assets() -> dict:
    if _PIL_ASSETS:
        return _PIL_ASSETS
    def _load(name):
        path = os.path.join(_ASSET_DIR, name)
        try:
            return Image.open(path).convert('RGBA')
        except Exception:
            return None
    _PIL_ASSETS['bg']        = _load('bg_play_brick.png')
    _PIL_ASSETS['platforms'] = _load('platforms.png')
    _PIL_ASSETS['harold']    = _load('harold.png')
    _PIL_ASSETS['plat_cache']   = {}
    _PIL_ASSETS['harold_cache'] = {}
    return _PIL_ASSETS


def _pil_get_platform(assets: dict, width: int, floor_number: int) -> Image.Image:
    tier = _get_platform_type(floor_number)
    key  = (width, tier)
    cache = assets['plat_cache']
    if key not in cache:
        sy, sh, rh = PLATFORM_SPRITES[tier]
        if assets['platforms']:
            src  = assets['platforms'].crop((0, sy, 48, sy + sh))
            surf = src.resize((max(1, width), max(1, rh)), Image.NEAREST)
        else:
            surf = Image.new('RGBA', (max(1, width), 8), (90, 175, 255, 255))
        cache[key] = surf
    return cache[key]


def _pil_get_harold(assets: dict, frame_idx: int, facing: int) -> Image.Image:
    key = (frame_idx, facing)
    cache = assets['harold_cache']
    if key not in cache:
        sy, sh = HAROLD_FRAMES[frame_idx]
        if assets['harold']:
            src  = assets['harold'].crop((0, sy, 28, sy + sh))
            surf = src.resize((PLAYER_W, PLAYER_H), Image.NEAREST)
        else:
            surf = Image.new('RGBA', (PLAYER_W, PLAYER_H), (255, 200, 50, 255))
        if facing == 1:   # sprites face left — flip for right
            surf = ImageOps.mirror(surf)
        cache[key] = surf
    return cache[key]


def _harold_frame(sim) -> int:
    if sim.touchingLeftWall or sim.touchingRightWall:
        return 19
    if sim.jumping:
        return 4 if sim.velY < 0 else 8
    if abs(sim.velX) > 3:
        return [15, 16, 17, 18][sim.animFrame % 4]
    if abs(sim.velX) > 0.5:
        return [1, 2, 3, 5][sim.animFrame % 4]
    return 0


# ── Game canvas renderer ───────────────────────────────────────────────────────

def render_game(sims, done_flags, scores, gen, total_gen):
    """Return PIL Image showing all agents with full sprites matching icy_tower.py."""
    assets = _pil_assets()
    img    = Image.new('RGBA', (LW, LH), (26, 26, 46, 255))

    # 1. Tiled brick background
    bg = assets['bg']
    if bg:
        tw, th = bg.size
        for r in range(0, LH, th):
            for c in range(0, LW, tw):
                img.paste(bg, (c, r), bg)

    # 2. Viewport — track leading agent
    ref_idx = max(
        range(len(sims)),
        key=lambda i: sims[i].totalScrolled + (LH - sims[i].y),
    )
    ref_scroll = sims[ref_idx].totalScrolled

    # 3. Ground
    gy = int(sims[ref_idx].groundY)
    if gy < LH:
        draw_tmp = ImageDraw.Draw(img)
        draw_tmp.rectangle([0, gy, LW, LH], fill=(20, 60, 20))
        draw_tmp.rectangle([0, gy, LW, gy + 4], fill=(55, 170, 68))

    # 4. Platforms from reference agent
    for p in sims[ref_idx].platforms:
        py_ = int(p['y'])
        px_ = int(p['x'])
        pw_ = int(p['width'])
        if py_ > LH + 20 or py_ + 40 < -5:
            continue
        plat_img = _pil_get_platform(assets, pw_, p['floorNumber'])
        img.paste(plat_img, (px_, py_), plat_img)

    # 5. Alive agents only — dead agents vanish (they fell off)
    for i, sim in enumerate(sims):
        if done_flags[i]:
            continue
        disp_y = int(sim.y + sim.totalScrolled - ref_scroll)
        disp_x = int(sim.x)
        if disp_y > LH + 10 or disp_y + PLAYER_H < -10:
            continue
        harold = _pil_get_harold(assets, _harold_frame(sim), sim.facing)
        cx = max(WALL_WIDTH, min(LW - WALL_WIDTH - PLAYER_W, disp_x))
        cy = max(0, min(LH - PLAYER_H, disp_y))
        img.paste(harold, (cx, cy), harold)

    # 6. HUD bar
    hud = Image.new('RGBA', (LW, 22), (0, 0, 18, 180))
    img.paste(hud, (0, 0), hud)
    draw = ImageDraw.Draw(img)
    alive       = sum(1 for d in done_flags if not d)
    best_scroll = max(s.totalScrolled for s in sims)
    draw.text(
        (4, 3),
        f"Gen {gen}/{total_gen}  |  {alive}/{len(sims)} alive  |  scroll={best_scroll:.0f}",
        fill=(68, 187, 255),
    )

    return img.convert('RGB')


# ── Fitness chart renderer (matplotlib) ───────────────────────────────────────

def render_chart(best_history, avg_history, current_gen, total_gen):
    fig, ax = plt.subplots(figsize=(9, 3), dpi=90)
    fig.patch.set_facecolor('#1a1a2e')
    ax.set_facecolor('#1a1a2e')

    if best_history:
        gens = list(range(1, len(best_history) + 1))
        ax.plot(gens, best_history, color='#5aafff', linewidth=2, label='Best')
        ax.plot(gens, avg_history,  color='#ff7070', linewidth=1.5,
                linestyle='--', label='Average')
        ax.legend(facecolor='#2a2a4a', labelcolor='white', edgecolor='#4a4a6a')

    ax.set_xlim(1, max(total_gen, 2))
    ax.set_title(f'Fitness per Generation  (gen {current_gen}/{total_gen})',
                 color='white', fontsize=12)
    ax.set_xlabel('Generation', color='white')
    ax.set_ylabel('Fitness', color='white')
    ax.tick_params(colors='white')
    for spine in ax.spines.values():
        spine.set_color('#4a4a6a')

    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', facecolor='#1a1a2e')
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).copy()


# ── Warm-start helper ─────────────────────────────────────────────────────────

def _load_best_flat() -> np.ndarray | None:
    """Load best_weights.json → flat numpy array. Returns None if missing/corrupt."""
    if not os.path.exists(OUTPUT_PATH):
        return None
    try:
        with open(OUTPUT_PATH) as f:
            data = json.load(f)
        model = build_model()
        model.set_weights([np.array(w, dtype=np.float32) for w in data['weights']])
        return get_flat_weights(model)
    except Exception:
        return None


# ── Main training generator (drives Gradio streaming) ─────────────────────────

def train_live(pop_size, num_generations, elite_count, mutation_std, render_every,
               warm_start):
    pop_size        = int(pop_size)
    num_generations = int(num_generations)
    elite_count     = int(elite_count)
    render_every    = int(render_every)
    mutation_std    = float(mutation_std)

    ga = GeneticAlgorithm(
        pop_size=pop_size,
        elite_count=elite_count,
        mutation_std=mutation_std,
    )

    if warm_start:
        seed = _load_best_flat()
        if seed is not None:
            n = len(seed)
            third = pop_size // 3
            # Zone A (0..third): exact best + tiny noise — preserve what works
            for i in range(third):
                noise = np.random.randn(n).astype(np.float32) * 0.02
                ga.population[i] = seed + noise
            # Zone B (third..2*third): best + moderate noise — explore nearby
            for i in range(third, 2 * third):
                noise = np.random.randn(n).astype(np.float32) * 0.15
                ga.population[i] = seed + noise
            # Zone C (2*third..end): completely random — maintain gene-pool diversity
            from neural_net import random_flat_weights
            _tmp_model = build_model()
            for i in range(2 * third, pop_size):
                ga.population[i] = random_flat_weights(_tmp_model)
            # Seed adaptive mutation from actual loaded fitness (not inf)
            ga._last_best = -np.inf  # will naturally update after gen 1

    best_history: list[float] = []
    avg_history:  list[float] = []

    # Curriculum phase:
    #   0 → single easiest template (learn basic physics)
    #   1 → fixed 3-template tower [0,1,2] (memorize a tower)
    #   2 → all 10 templates shuffled per gen (generalize)
    # Transitions driven by trailing 5-gen average fitness.
    curriculum_phase = 0
    _PHASE1_THRESH = 3_000.0
    _PHASE2_THRESH = 15_000.0

    def _get_template_sequence(phase: int, rng_seed: int) -> list[int]:
        if phase == 0:
            return [0]
        if phase == 1:
            return [0, 1, 2]
        # Phase 2: shuffle all 10 templates using gen_seed for reproducibility
        rng = np.random.default_rng(rng_seed)
        return rng.permutation(10).tolist()

    chart       = render_chart([], [], 0, num_generations)
    placeholder = Image.new('RGB', (LW, LH), (26, 26, 46))
    yield placeholder, chart, "Initializing... (Phase 0: basic physics)"

    for gen in range(1, num_generations + 1):
        last_sims = None
        last_done = None

        gen_seed = int(np.random.randint(0, 2**31))  # same layout for all agents this gen
        template_sequence = _get_template_sequence(curriculum_phase, gen_seed)

        for sims, done_flags, is_final in run_generation_parallel(
            ga.population, render_every=render_every, gen_seed=gen_seed,
            template_sequence=template_sequence,
        ):
            last_sims = sims
            last_done = done_flags
            scores    = [float((LH - s.minY) * 0.5 + s.highestFloor * 1000) for s in sims]

            if not is_final:
                alive    = sum(1 for d in done_flags if not d)
                game_img = render_game(sims, done_flags, scores, gen, num_generations)
                status   = (
                    f"Gen {gen}/{num_generations} — {alive}/{pop_size} alive  |  "
                    f"best={max(scores):.0f}  |  Phase {curriculum_phase}"
                )
                yield game_img, chart, status

        # ── Generation complete: record fitness, evolve, update chart ──────
        for i, sim in enumerate(last_sims):
            ga.fitness[i] = float((LH - sim.minY) * 0.5 + sim.highestFloor * 1000)

        best_idx = int(np.argmax(ga.fitness))
        best     = float(ga.fitness[best_idx])
        avg      = float(np.mean(ga.fitness))
        best_history.append(best)
        avg_history.append(avg)

        # Save best weights for the JS game
        export_model = build_model()
        set_flat_weights(export_model, ga.population[best_idx])
        save_best_weights(export_model, OUTPUT_PATH)

        # Curriculum phase advancement (trailing 5-gen average)
        if len(avg_history) >= 5:
            trail_avg = float(np.mean(avg_history[-5:]))
            if curriculum_phase == 0 and trail_avg >= _PHASE1_THRESH:
                curriculum_phase = 1
            elif curriculum_phase == 1 and trail_avg >= _PHASE2_THRESH:
                curriculum_phase = 2

        # Evolve population (adaptive mutation runs before crossover/mutate)
        ga._adapt_mutation(best)
        elite         = ga._select_elite()
        new_pop       = ga._crossover(elite)
        ga.population = ga._mutate(new_pop)
        ga.generation += 1

        final_scores = ga.fitness.tolist()
        chart        = render_chart(best_history, avg_history, gen, num_generations)
        game_img     = render_game(last_sims, [True] * pop_size, final_scores,
                                   gen, num_generations)
        yield (
            game_img,
            chart,
            f"Gen {gen}/{num_generations} complete — best={best:.0f}  avg={avg:.0f}  "
            f"mut_std={ga.mutation_std:.3f}  Phase={curriculum_phase}  (weights saved)",
        )

    yield (
        game_img,
        chart,
        f"Training complete!  Best fitness: {max(best_history):.0f}  |  "
        f"Weights → best_weights.json — open index.html → AI Mode to watch it play.",
    )


# ── Gradio UI ─────────────────────────────────────────────────────────────────

_CSS = """
    .gradio-container { background: #12121f !important; }
    h1, h2, h3, label { color: #e0e0ff !important; }
"""


def create_ui() -> gr.Blocks:
    with gr.Blocks(title='Icy Tower AI Training') as demo:
        gr.Markdown("# 🧊 Icy Tower — Neural Network Training Dashboard")
        gr.Markdown(
            "Set params → **Start Training** → watch all agents evolve live. "
            "Green = high fitness, red = low, gray = eliminated."
        )

        with gr.Row():
            # ── Parameter panel ───────────────────────────────────────────────
            with gr.Column(scale=1, min_width=280):
                gr.Markdown("### Parameters")
                pop_size   = gr.Slider(10, 200, value=100,  step=10,   label="Population Size")
                num_gen    = gr.Slider(10, 500, value=300,  step=10,   label="Generations")
                elite_cnt  = gr.Slider(1,  30,  value=10,   step=1,    label="Elite Count")
                mut_std    = gr.Slider(0.01, 0.5, value=0.1, step=0.01, label="Mutation Std")
                rend_every = gr.Slider(1,  30,  value=4,    step=1,
                                       label="Render every N frames (lower = smoother, slower)")
                warm_start = gr.Checkbox(
                    value=True,
                    label="Warm start from best_weights.json (continue previous training)",
                )

                start_btn  = gr.Button("▶ Start Training", variant="primary", size="lg")
                status_box = gr.Textbox(label="Status", interactive=False, lines=2)

            # ── Live game canvas ──────────────────────────────────────────────
            with gr.Column(scale=2):
                game_view = gr.Image(
                    label="Live Game — All Agents",
                    height=600,
                    show_label=True,
                )

        # ── Fitness chart ─────────────────────────────────────────────────────
        chart_view = gr.Image(label="Fitness Progress", height=300)

        start_btn.click(
            fn=train_live,
            inputs=[pop_size, num_gen, elite_cnt, mut_std, rend_every, warm_start],
            outputs=[game_view, chart_view, status_box],
        )

    return demo


if __name__ == '__main__':
    demo = create_ui()
    demo.launch(server_name='0.0.0.0', server_port=7860, show_error=True, css=_CSS)
