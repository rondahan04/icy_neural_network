"""
train_gradio.py — Live Gradio training dashboard for Icy Tower AI.

Run:  python train_gradio.py
Then open http://localhost:7860

Shows all agents playing simultaneously, colored green→red by fitness rank.
Chart below updates each generation with best/avg fitness.
"""

import os
import io
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

if 'KERAS_BACKEND' not in os.environ:
    os.environ['KERAS_BACKEND'] = 'jax'

import gradio as gr

from genetic_algorithm import GeneticAlgorithm
from neural_net import build_model, set_flat_weights, save_best_weights
from icy_tower import (
    IcyTower as IcyTowerSim,
    LW, LH, WALL_WIDTH, PLAYER_W, PLAYER_H,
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

def run_generation_parallel(weights_list, render_every=4):
    """
    Step all agents simultaneously each physics frame.
    Yields (sims, done_list, is_final) every `render_every` frames.
    Final yield: is_final=True after all agents have terminated.
    """
    n = len(weights_list)
    sims = [IcyTowerSim() for _ in range(n)]
    states = np.array([s.reset() for s in sims], dtype=np.float32)

    frame = 0
    while not all(s.done for s in sims):
        for i in range(n):
            if sims[i].done:
                continue
            out = np_forward(weights_list[i], states[i])
            new_state, _, _ = sims[i].step(
                bool(out[0] > 0.5),
                bool(out[1] > 0.5),
                bool(out[2] > 0.5),
            )
            states[i] = new_state

        frame += 1
        if frame % render_every == 0:
            yield sims, [s.done for s in sims], False

    yield sims, [True] * n, True


# ── Game canvas renderer (PIL — fast) ─────────────────────────────────────────

_BG   = (26,  26,  46)
_WALL = (74,  74, 106)
_PLAT = (90, 175, 255)
_GND  = (42,  90,  42)
_DEAD = (80,  80,  80)


def render_game(sims, done_flags, scores, gen, total_gen):
    """Return PIL Image showing all agents in the game world."""
    img  = Image.new('RGB', (LW, LH), _BG)
    draw = ImageDraw.Draw(img)

    # Walls
    draw.rectangle([0, 0, WALL_WIDTH - 1, LH], fill=_WALL)
    draw.rectangle([LW - WALL_WIDTH, 0, LW, LH], fill=_WALL)

    # Viewport tracks the leading agent (highest world height)
    ref_idx = max(
        range(len(sims)),
        key=lambda i: sims[i].total_scrolled + (LH - sims[i].py),
    )
    ref_scroll = sims[ref_idx].total_scrolled

    # Ground
    ground_y = int(sims[ref_idx].ground_y)
    if ground_y < LH:
        draw.rectangle([WALL_WIDTH, ground_y, LW - WALL_WIDTH, LH], fill=_GND)

    # Platforms from reference agent's world
    for p in sims[ref_idx].platforms:
        px, py, pw = int(p['x']), int(p['y']), int(p['width'])
        draw.rectangle([px, py, px + pw, py + 8], fill=_PLAT)

    # All agents — color by relative fitness (green=best, red=worst, gray=dead)
    max_score = max(scores) if max(scores) > 0 else 1.0
    for i, sim in enumerate(sims):
        # Position relative to reference viewport
        disp_y = int(sim.py + sim.total_scrolled - ref_scroll)
        disp_x = int(sim.px)

        if disp_y > LH + 10 or disp_y + PLAYER_H < -10:
            continue  # fully off-screen

        if done_flags[i]:
            color = _DEAD
        else:
            t = float(scores[i]) / max_score
            color = (int(255 * (1.0 - t)), int(200 * t), 50)

        x1 = max(WALL_WIDTH, min(LW - WALL_WIDTH - 1, disp_x))
        y1 = max(0,          min(LH - 1,              disp_y))
        x2 = max(WALL_WIDTH, min(LW - WALL_WIDTH - 1, disp_x + PLAYER_W))
        y2 = max(0,          min(LH - 1,              disp_y + PLAYER_H))
        if x2 > x1 and y2 > y1:
            draw.rectangle([x1, y1, x2, y2], fill=color)

    # HUD overlay
    alive       = sum(1 for d in done_flags if not d)
    best_scroll = max(s.total_scrolled for s in sims)
    draw.rectangle([0, 0, LW, 18], fill=(0, 0, 0))
    draw.text(
        (4, 2),
        f"Gen {gen}/{total_gen}  |  {alive}/{len(sims)} alive  |  scroll={best_scroll:.0f}",
        fill='white',
    )

    return img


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


# ── Main training generator (drives Gradio streaming) ─────────────────────────

def train_live(pop_size, num_generations, elite_count, mutation_std, render_every):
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

    best_history: list[float] = []
    avg_history:  list[float] = []

    chart       = render_chart([], [], 0, num_generations)
    placeholder = Image.new('RGB', (LW, LH), _BG)
    yield placeholder, chart, "Initializing..."

    for gen in range(1, num_generations + 1):
        last_sims = None
        last_done = None

        for sims, done_flags, is_final in run_generation_parallel(
            ga.population, render_every=render_every
        ):
            last_sims = sims
            last_done = done_flags
            scores    = [float(s.total_scrolled * 10 + s.highest_floor * 50) for s in sims]

            if not is_final:
                alive    = sum(1 for d in done_flags if not d)
                game_img = render_game(sims, done_flags, scores, gen, num_generations)
                status   = (
                    f"Gen {gen}/{num_generations} — {alive}/{pop_size} alive  |  "
                    f"best={max(scores):.0f}"
                )
                yield game_img, chart, status

        # ── Generation complete: record fitness, evolve, update chart ──────
        for i, sim in enumerate(last_sims):
            ga.fitness[i] = float(sim.total_scrolled * 10 + sim.highest_floor * 50)

        best_idx = int(np.argmax(ga.fitness))
        best     = float(ga.fitness[best_idx])
        avg      = float(np.mean(ga.fitness))
        best_history.append(best)
        avg_history.append(avg)

        # Save best weights for the JS game
        export_model = build_model()
        set_flat_weights(export_model, ga.population[best_idx])
        save_best_weights(export_model, OUTPUT_PATH)

        # Evolve population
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
            f"(weights saved)",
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
                pop_size   = gr.Slider(10, 200, value=50,   step=10,   label="Population Size")
                num_gen    = gr.Slider(10, 500, value=100,  step=10,   label="Generations")
                elite_cnt  = gr.Slider(1,  30,  value=10,   step=1,    label="Elite Count")
                mut_std    = gr.Slider(0.01, 0.5, value=0.1, step=0.01, label="Mutation Std")
                rend_every = gr.Slider(1,  30,  value=4,    step=1,
                                       label="Render every N frames (lower = smoother, slower)")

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
            inputs=[pop_size, num_gen, elite_cnt, mut_std, rend_every],
            outputs=[game_view, chart_view, status_box],
        )

    return demo


if __name__ == '__main__':
    demo = create_ui()
    demo.launch(server_name='0.0.0.0', server_port=7860, show_error=True, css=_CSS)
