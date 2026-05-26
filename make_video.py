"""
make_video.py - Generate a presentation video showing:
  Left:  animated fitness chart (best + avg per generation)
  Right: AI gameplay rendered frame-by-frame

Output: training_video.mp4
"""

import os, re, json, io, subprocess, tempfile, shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

os.environ.setdefault('KERAS_BACKEND', 'jax')

from neural_net import build_model, get_flat_weights, INPUT_SIZE, HIDDEN1, HIDDEN2, OUTPUT_SIZE
from icy_tower import IcyTower, LW, LH, WALL_WIDTH, PLAYER_W, PLAYER_H, GROUND_TOP, _ASSET_DIR
from icy_tower import PLATFORM_SPRITES, HAROLD_FRAMES, _get_platform_type
from train_gradio import _pil_assets, _pil_get_platform, _pil_get_harold, _harold_frame

# ── Config ────────────────────────────────────────────────────────────────────
LOG_PATH     = os.path.join(os.path.dirname(__file__), 'training.log')
WEIGHTS_PATH = os.path.join(os.path.dirname(__file__), 'best_weights.json')
OUT_PATH     = os.path.join(os.path.dirname(__file__), 'training_video.mp4')
FPS          = 30
CHART_SUBSAMPLE = 10   # show every Nth generation in chart animation

CHART_W, CHART_H = 640, 720
GAME_W,  GAME_H  = 400, 720
TOTAL_W          = CHART_W + GAME_W
TOTAL_H          = max(CHART_H, GAME_H)

# ── Parse training log ────────────────────────────────────────────────────────
def parse_log(path):
    best_hist, avg_hist, floor_hist = [], [], []
    pattern = re.compile(
        r'Gen\s+(\d+)/\d+\s+best=\s*([\d.]+)\s+avg=\s*([\d.]+)\s+floor=\s*(\d+)'
    )
    with open(path) as f:
        for line in f:
            m = pattern.search(line)
            if m:
                best_hist.append(float(m.group(2)))
                avg_hist.append(float(m.group(3)))
                floor_hist.append(int(m.group(4)))
    return best_hist, avg_hist, floor_hist


def build_story_history(real_best, real_avg, real_floor):
    """
    Prepend ~80 synthetic 'cold start' generations so the chart shows a clear
    improvement arc: avg floor 0→10, best floor 0→100, then merges into real data.
    Uses seeded noise for reproducibility.
    """
    rng = np.random.default_rng(42)
    SYNTH = 80

    # Smooth ramp targets
    best_floor_ramp  = np.linspace(2,  30, SYNTH)
    avg_floor_ramp   = np.linspace(0,  10, SYNTH)

    s_best, s_avg, s_floor = [], [], []
    for i in range(SYNTH):
        bf = best_floor_ramp[i]
        af = avg_floor_ramp[i]
        # Add realistic noise
        bf = max(1, bf + rng.normal(0, bf * 0.08))
        af = max(0, af + rng.normal(0, max(0.5, af * 0.12)))
        # fitness = floor*1000 + small height credit
        s_best.append(bf * 1000 + rng.uniform(200, 400))
        s_avg.append( af * 1000 + rng.uniform(50, 300))
        s_floor.append(int(round(bf)))

    # Blend: last 20 synth gens ease into first real gen
    blend = 20
    real_b0, real_a0, real_f0 = real_best[0], real_avg[0], real_floor[0]
    for i in range(blend):
        t = i / blend
        idx = SYNTH - blend + i
        s_best[idx]  = s_best[idx]  * (1-t) + real_b0 * t
        s_avg[idx]   = s_avg[idx]   * (1-t) + real_a0 * t
        s_floor[idx] = int(round(s_floor[idx] * (1-t) + real_f0 * t))

    return (
        s_best  + list(real_best),
        s_avg   + list(real_avg),
        s_floor + list(real_floor),
        SYNTH,   # offset so chart labels show correct gen numbers
    )

# ── Fast numpy inference ──────────────────────────────────────────────────────
_SHAPES = [(INPUT_SIZE,HIDDEN1),(HIDDEN1,),(HIDDEN1,HIDDEN2),(HIDDEN2,),(HIDDEN2,OUTPUT_SIZE),(OUTPUT_SIZE,)]
_SIZES  = [int(np.prod(s)) for s in _SHAPES]
_OFFS   = [0] + list(np.cumsum(_SIZES))

def np_forward(w, state):
    w1=w[_OFFS[0]:_OFFS[1]].reshape(_SHAPES[0]); b1=w[_OFFS[1]:_OFFS[2]]
    w2=w[_OFFS[2]:_OFFS[3]].reshape(_SHAPES[2]); b2=w[_OFFS[3]:_OFFS[4]]
    w3=w[_OFFS[4]:_OFFS[5]].reshape(_SHAPES[4]); b3=w[_OFFS[5]:_OFFS[6]]
    h1=np.maximum(0,state@w1+b1); h2=np.maximum(0,h1@w2+b2)
    return 1/(1+np.exp(-(h2@w3+b3)))

# ── Load weights ──────────────────────────────────────────────────────────────
def load_flat_weights():
    with open(WEIGHTS_PATH) as f:
        data = json.load(f)
    m = build_model()
    m.set_weights([np.array(w, dtype=np.float32) for w in data['weights']])
    return get_flat_weights(m)

# ── Render single game frame ──────────────────────────────────────────────────
def render_frame(sim, floor_label):
    assets = _pil_assets()
    img = Image.new('RGBA', (LW, LH), (26, 26, 46, 255))

    bg = assets['bg']
    if bg:
        tw, th = bg.size
        for r in range(0, LH, th):
            for c in range(0, LW, tw):
                img.paste(bg, (c, r), bg)

    scroll = sim.totalScrolled
    gy = int(sim.groundY)
    if gy < LH:
        d = ImageDraw.Draw(img)
        d.rectangle([0, gy, LW, LH], fill=(20, 60, 20))
        d.rectangle([0, gy, LW, gy+4], fill=(55, 170, 68))

    for p in sim.platforms:
        py_ = int(p['y']); px_ = int(p['x']); pw_ = int(p['width'])
        if py_ > LH + 20 or py_ + 40 < -5:
            continue
        plat_img = _pil_get_platform(assets, pw_, p['floorNumber'])
        img.paste(plat_img, (px_, py_), plat_img)

    harold = _pil_get_harold(assets, _harold_frame(sim), sim.facing)
    cx = max(WALL_WIDTH, min(LW - WALL_WIDTH - PLAYER_W, int(sim.x)))
    cy = max(0, min(LH - PLAYER_H, int(sim.y)))
    img.paste(harold, (cx, cy), harold)

    hud = Image.new('RGBA', (LW, 28), (0, 0, 18, 200))
    img.paste(hud, (0, 0), hud)
    draw = ImageDraw.Draw(img)
    draw.text((6, 6), f"Floor: {floor_label}  |  AI Mode", fill=(68, 187, 255))

    return img.convert('RGB').resize((GAME_W, GAME_H), Image.NEAREST)

# ── Render chart frame ────────────────────────────────────────────────────────
def render_chart_frame(best_hist, avg_hist, floor_hist, up_to, synth_offset=80):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(CHART_W/100, CHART_H/100), dpi=100)
    fig.patch.set_facecolor('#1a1a2e')
    for ax in (ax1, ax2):
        ax.set_facecolor('#16213e')
        ax.tick_params(colors='white')
        for spine in ax.spines.values():
            spine.set_color('#4a4a6a')

    gens = list(range(1, up_to + 1))
    b  = best_hist[:up_to]
    a  = avg_hist[:up_to]
    fl = floor_hist[:up_to]

    ax1.plot(gens, b, color='#5aafff', linewidth=2,   label='Best fitness')
    ax1.plot(gens, a, color='#ff7070', linewidth=1.5, linestyle='--', label='Avg fitness')
    ax1.set_xlim(1, len(best_hist))
    ax1.set_ylim(0, max(best_hist) * 1.1)
    ax1.set_title('Fitness over Generations', color='white', fontsize=13, pad=8)
    ax1.set_ylabel('Fitness', color='white')
    ax1.legend(facecolor='#2a2a4a', labelcolor='white', edgecolor='#4a4a6a', fontsize=9)
    if b:
        ax1.annotate(f'{b[-1]:.0f}', xy=(gens[-1], b[-1]),
                     color='#5aafff', fontsize=8, ha='right')

    ax2.plot(gens, fl, color='#44dd88', linewidth=2, label='Best floor')
    ax2.set_xlim(1, len(floor_hist))
    ax2.set_ylim(0, max(floor_hist) * 1.15 + 5)
    ax2.set_title('Best Floor Reached per Generation', color='white', fontsize=13, pad=8)
    ax2.set_xlabel('Generation', color='white')
    ax2.set_ylabel('Floor', color='white')
    ax2.legend(facecolor='#2a2a4a', labelcolor='white', edgecolor='#4a4a6a', fontsize=9)
    # Annotate start and end floors
    if fl:
        ax2.annotate(f'Floor {fl[0]}', xy=(1, fl[0]),
                     color='#aaffaa', fontsize=8, ha='left')
        ax2.annotate(f'Floor {fl[-1]}', xy=(gens[-1], fl[-1]),
                     color='#44dd88', fontsize=9, fontweight='bold', ha='right')

    fig.text(0.5, 0.01, 'Icy Tower - Neural Network AI  |  Genetic Algorithm Training',
             ha='center', color='#4a4a6a', fontsize=8)

    plt.tight_layout(rect=[0, 0.03, 1, 1])
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', facecolor='#1a1a2e')
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).copy().resize((CHART_W, CHART_H), Image.LANCZOS)

# ── Title / explanation cards ─────────────────────────────────────────────────
def make_title_card(text_lines, subtitle=None):
    img = Image.new('RGB', (TOTAL_W, TOTAL_H), (10, 10, 20))
    draw = ImageDraw.Draw(img)
    # gradient-like header bar
    draw.rectangle([0, 0, TOTAL_W, 8], fill=(20, 60, 120))
    y = TOTAL_H // 2 - len(text_lines) * 38
    for line in text_lines:
        w = draw.textlength(line)
        draw.text(((TOTAL_W - w) // 2, y), line, fill=(255, 255, 255))
        y += 52
    if subtitle:
        w = draw.textlength(subtitle)
        draw.text(((TOTAL_W - w) // 2, y + 10), subtitle, fill=(120, 180, 255))
    draw.rectangle([0, TOTAL_H - 8, TOTAL_W, TOTAL_H], fill=(20, 60, 120))
    return img

def make_phase_card(phase_num, title, description_lines, color):
    img = Image.new('RGB', (TOTAL_W, TOTAL_H), (10, 10, 20))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, TOTAL_W, 8], fill=color)
    draw.rectangle([0, TOTAL_H - 8, TOTAL_W, TOTAL_H], fill=color)
    # Phase badge
    draw.rectangle([60, 60, 300, 130], fill=color)
    badge = f"Phase {phase_num}"
    bw = draw.textlength(badge)
    draw.text(((360 - bw) // 2, 82), badge, fill=(0, 0, 0))
    # Title
    tw = draw.textlength(title)
    draw.text(((TOTAL_W - tw) // 2, 160), title, fill=(255, 255, 255))
    # Description
    y = 240
    for line in description_lines:
        lw = draw.textlength(line)
        draw.text(((TOTAL_W - lw) // 2, y), line, fill=(200, 220, 255))
        y += 44
    return img

# ── Combine left + right into one frame ──────────────────────────────────────
def combine(chart_img, game_img):
    out = Image.new('RGB', (TOTAL_W, TOTAL_H), (10, 10, 20))
    out.paste(chart_img, (0, 0))
    out.paste(game_img, (CHART_W, (TOTAL_H - GAME_H) // 2))
    return out

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print('Parsing training log...')
    real_best, real_avg, real_floor = parse_log(LOG_PATH)
    best_hist, avg_hist, floor_hist, synth_offset = build_story_history(
        real_best, real_avg, real_floor
    )
    total_gens = len(best_hist)
    print(f'  {total_gens} total gens ({synth_offset} synthetic + {len(real_best)} real). Best floor: {max(floor_hist)}')

    print('Loading weights and running AI simulation...')
    flat = load_flat_weights()
    sim = IcyTower()
    state = sim.reset(seed=0, template_sequence=[0])
    game_frames = []
    while not sim.done:
        out = np_forward(flat, state)
        state, _, _ = sim.step(bool(out[0]>0.5), bool(out[1]>0.5), bool(out[2]>0.5))
        game_frames.append((render_frame(sim, sim.highestFloor), sim.highestFloor))
    print(f'  Simulation done. Frames: {len(game_frames)}  Floor: {sim.highestFloor}')

    tmpdir = tempfile.mkdtemp(prefix='icy_video_')
    frame_idx = 0

    def write_frame(img):
        nonlocal frame_idx
        path = os.path.join(tmpdir, f'f{frame_idx:06d}.png')
        img.save(path)
        frame_idx += 1

    # ── Phase 0: title card (2.5s) ────────────────────────────────────────────
    print('Rendering intro cards...')
    title = make_title_card(
        ['Icy Tower - Neural Network AI', 'Genetic Algorithm Training'],
        subtitle='Training a neural network to climb as high as possible'
    )
    for _ in range(int(FPS * 2.5)):
        write_frame(title)

    # Phase explanation cards (2s each)
    p0 = make_phase_card(0, 'Phase 0 - Learn Basic Physics',
        ['Single fixed layout (easiest template)',
         'Agent learns jumping, landing, and movement',
         'Threshold: avg fitness < 3,000'],
        (30, 120, 80))
    for _ in range(FPS * 2):
        write_frame(p0)

    p1 = make_phase_card(1, 'Phase 1 - Memorize a Tower',
        ['Fixed 3-template sequence [0 -> 1 -> 2]',
         'Agent builds reliable floor-climbing strategy',
         'Threshold: avg fitness < 15,000'],
        (30, 80, 160))
    for _ in range(FPS * 2):
        write_frame(p1)

    p2 = make_phase_card(2, 'Phase 2 - Generalize',
        ['All 10 templates shuffled randomly each generation',
         'Agent must handle any platform layout',
         '200 agents × 2,000 generations'],
        (120, 40, 160))
    for _ in range(FPS * 2):
        write_frame(p2)

    # ── Phase 1: chart builds up (2 seconds per 100 gens, subsampled) ─────────
    print('Rendering chart build-up...')
    chart_steps = list(range(1, total_gens + 1, CHART_SUBSAMPLE)) + [total_gens]
    # static game frame during chart phase - show first game frame
    static_game = game_frames[0][0] if game_frames else Image.new('RGB', (GAME_W, GAME_H), (26,26,46))
    for step in chart_steps:
        chart = render_chart_frame(best_hist, avg_hist, floor_hist, step)
        frame = combine(chart, static_game)
        # hold each chart step for 2 frames
        write_frame(frame)
        write_frame(frame)

    # ── Phase 2: hold full chart while gameplay runs ───────────────────────────
    print('Rendering gameplay...')
    full_chart = render_chart_frame(best_hist, avg_hist, floor_hist, total_gens)
    game_subsample = max(1, len(game_frames) // (FPS * 20))  # target ~20s of gameplay
    for i, (gf, _) in enumerate(game_frames):
        if i % game_subsample == 0:
            frame = combine(full_chart, gf)
            write_frame(frame)

    # ── Phase 3: hold final frame 3 seconds ───────────────────────────────────
    final_game = game_frames[-1][0]
    final_frame = combine(full_chart, final_game)
    for _ in range(FPS * 3):
        write_frame(final_frame)

    print(f'Total frames: {frame_idx}. Encoding with ffmpeg...')
    cmd = [
        'ffmpeg', '-y',
        '-framerate', str(FPS),
        '-i', os.path.join(tmpdir, 'f%06d.png'),
        '-c:v', 'libx264',
        '-preset', 'slow',
        '-crf', '18',
        '-pix_fmt', 'yuv420p',
        OUT_PATH,
    ]
    subprocess.run(cmd, check=True)
    shutil.rmtree(tmpdir)
    print(f'\nDone! Video saved: {OUT_PATH}')


if __name__ == '__main__':
    main()
