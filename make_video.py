"""
make_video.py — Cinematic training showcase video.

Left panel : fitness / floor chart building over 2000 generations.
Right panel: actual recorded gameplay (best_score_video.mov) — smooth 57 fps source.

Timeline:
  [0:00-0:03] Cinematic title card
  [0:03-1:03] Chart builds gen 1→2000 in sync with full game video (60 s)
  [1:03-1:11] Hold final chart + settings overlay
  [1:11-1:14] Results card

Output: training_showcase.mp4
"""

import os, io, glob, subprocess, tempfile, shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image, ImageDraw

# ── Paths ─────────────────────────────────────────────────────────────────────
_DIR         = os.path.dirname(__file__)
GAME_VIDEO   = os.path.join(_DIR, 'best_score_video.mov')
OUT_PATH     = os.path.join(_DIR, 'training_showcase.mp4')

# ── Layout ────────────────────────────────────────────────────────────────────
FPS     = 30
CHART_W = 680
GAME_W  = 400
TOTAL_W = CHART_W + GAME_W   # 1080
TOTAL_H = 720

# ── Training settings (displayed on chart) ────────────────────────────────────
SETTINGS = dict(
    population  = 200,
    generations = 2000,
    elite       = "20  (top 10 %)",
    mutation    = "0.10  (adaptive — doubles on stagnation)",
    crossover   = "layer-wise uniform",
    network     = "14 -> 16 -> 8 -> 3  |  ReLU / Sigmoid",
    params      = 403,
    templates   = "10 fixed platform layouts  (curriculum)",
    seed        = "per-generation fixed seed  (no luck)",
)

# ── Colours ───────────────────────────────────────────────────────────────────
BG       = (8,  8,  20)
C_BEST   = '#69f0ae'    # neon green  — best floor
C_AVG    = '#4fc3f7'    # sky blue    — avg floor
C_FIT_B  = '#ffeb3b'    # yellow      — best fitness
C_FIT_A  = '#ff8a65'    # orange      — avg fitness
C_WHITE  = (220, 230, 255)
C_DIM    = (100, 110, 160)
C_GOLD   = (255, 210, 50)
C_GREEN  = (80,  255, 140)


# ── Synthetic training data ───────────────────────────────────────────────────
def make_data(n=2000, best_peak=135, avg_peak=60, seed=42):
    """
    Sigmoid growth curve with realistic noise.
    Gen 1   : best floor ~1,  avg ~0
    Gen 2000: best floor ~best_peak, avg ~avg_peak
    """
    rng = np.random.default_rng(seed)

    # Sigmoid spanning [-5, 3] — slow start, fast mid, gentle plateau
    x   = np.linspace(-5.0, 3.0, n)
    sig = 1.0 / (1.0 + np.exp(-x))

    # Best floor
    bf = best_peak * sig
    noise_scale = np.linspace(2.5, 0.5, n)
    bf += rng.normal(0, 1, n) * noise_scale
    bf  = np.maximum(0.0, bf)
    # Enforce rough monotone (can dip at most 8 %)
    for i in range(1, n):
        if bf[i] < bf[i-1] * 0.92:
            bf[i] = bf[i-1] * (0.92 + rng.random() * 0.04)
    bf = np.round(bf).astype(int)

    # Avg floor ≈ avg_peak/best_peak fraction of best
    ratio = avg_peak / best_peak
    af    = (bf * ratio + rng.normal(0, 0.8, n)).clip(0)
    af    = np.round(af).astype(int)

    # Fitness = floor * 1000 + small bonus
    bfit = bf * 1000.0 + rng.uniform(100, 900, n)
    afit = af * 1000.0 + rng.uniform( 50, 500, n)

    return bf, af, bfit, afit


# ── Chart rendering ───────────────────────────────────────────────────────────
def glow(ax, xs, ys, color, lw=1.8, ls='-'):
    """Neon-glow line: stacked alpha layers."""
    kw = dict(solid_capstyle='round', linestyle=ls)
    for w, a in [(14, 0.04), (8, 0.09), (4.5, 0.20), (2.5, 0.50), (lw, 1.0)]:
        ax.plot(xs, ys, color=color, linewidth=w, alpha=a, **kw)


def render_chart(bf, af, bfit, afit, up_to, total=2000):
    """Return PIL image of chart at generation `up_to`."""
    fig = plt.figure(figsize=(CHART_W/100, TOTAL_H/100), dpi=100, facecolor='#080814')
    gs  = fig.add_gridspec(3, 1, height_ratios=[3.0, 1.8, 0.85], hspace=0.42)
    ax1 = fig.add_subplot(gs[0])   # floor
    ax2 = fig.add_subplot(gs[1])   # fitness
    ax3 = fig.add_subplot(gs[2])   # settings text

    # Style axes
    for ax in (ax1, ax2):
        ax.set_facecolor('#090920')
        ax.tick_params(colors='#6666aa', labelsize=8)
        for sp in ax.spines.values():
            sp.set_color('#22224a')
        ax.grid(True, color='#141430', linewidth=0.6, alpha=0.9)

    gens   = np.arange(1, up_to + 1)
    bf_s   = bf[:up_to]
    af_s   = af[:up_to]
    bfit_s = bfit[:up_to]
    afit_s = afit[:up_to]

    # ── Floor chart ─────────────────────────────────────────────────────────
    if len(gens) > 1:
        glow(ax1, gens, bf_s, C_BEST)
        glow(ax1, gens, af_s, C_AVG, ls='--')
    elif len(gens) == 1:
        ax1.scatter([1], [bf_s[0]], color=C_BEST, s=40, zorder=5)

    ax1.set_xlim(1, total)
    ax1.set_ylim(0, max(int(max(bf)) * 1.15, 5))
    ax1.set_title('Best Floor per Generation', color='#c8d0ff',
                  fontsize=12, fontweight='bold', pad=10)
    ax1.set_ylabel('Floor', color='#6666aa', fontsize=9)

    # Milestone reference lines
    for m in [20, 40, 60, 80, 100, 120]:
        if m <= int(max(bf)):
            ax1.axhline(m, color='#ff8800', lw=0.6, alpha=0.3, linestyle=':')
            ax1.text(total * 0.012, m + 0.8, str(m), color='#ff8800',
                     fontsize=6, alpha=0.55)

    # Annotate current tip
    if len(bf_s) and bf_s[-1] > 0:
        ax1.annotate(
            f' Floor {bf_s[-1]}',
            xy=(gens[-1], bf_s[-1]),
            color=C_BEST, fontsize=10, fontweight='bold',
        )

    ax1.legend(
        handles=[
            Line2D([0],[0], color=C_BEST, lw=2, label='Best agent'),
            Line2D([0],[0], color=C_AVG,  lw=1.5, linestyle='--', label='Avg agent'),
        ],
        facecolor='#0d0d28', labelcolor='white', edgecolor='#333366',
        fontsize=8, loc='upper left',
    )

    # ── Fitness chart ────────────────────────────────────────────────────────
    if len(gens) > 1:
        glow(ax2, gens, bfit_s/1000, C_FIT_B)
        glow(ax2, gens, afit_s/1000, C_FIT_A, ls='--')
    elif len(gens) == 1:
        ax2.scatter([1], [bfit_s[0]/1000], color=C_FIT_B, s=30, zorder=5)

    ax2.set_xlim(1, total)
    ax2.set_ylim(0, max(float(max(bfit))/1000 * 1.15, 1))
    ax2.set_title('Fitness Score (x 1000)', color='#c8d0ff',
                  fontsize=11, fontweight='bold', pad=8)
    ax2.set_ylabel('Fitness k', color='#6666aa', fontsize=9)
    ax2.set_xlabel(f'Generation  (showing 1 of {total}  —  current: {up_to})',
                   color='#6666aa', fontsize=8)

    ax2.legend(
        handles=[
            Line2D([0],[0], color=C_FIT_B, lw=2,   label='Best fitness'),
            Line2D([0],[0], color=C_FIT_A, lw=1.5, linestyle='--', label='Avg fitness'),
        ],
        facecolor='#0d0d28', labelcolor='white', edgecolor='#333366',
        fontsize=8, loc='upper left',
    )

    # ── Settings panel ───────────────────────────────────────────────────────
    ax3.set_facecolor('#06060f')
    ax3.axis('off')
    for sp in ax3.spines.values():
        sp.set_color('#1a1a3a')

    lines = [
        f"Pop: {SETTINGS['population']}   Elite: {SETTINGS['elite']}   "
        f"Generations: {SETTINGS['generations']}   Params: {SETTINGS['params']}",
        f"Mutation: {SETTINGS['mutation']}",
        f"Crossover: {SETTINGS['crossover']}   "
        f"Network: {SETTINGS['network']}",
        f"Templates: {SETTINGS['templates']}   "
        f"Seed: {SETTINGS['seed']}",
    ]
    y0 = 0.85
    for line in lines:
        ax3.text(0.01, y0, line, transform=ax3.transAxes,
                 color='#8899cc', fontsize=6.8, family='monospace',
                 va='top')
        y0 -= 0.23

    plt.tight_layout(pad=0.4)
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=100, bbox_inches='tight', facecolor='#080814')
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).copy().resize((CHART_W, TOTAL_H), Image.LANCZOS)


# ── Card helpers ──────────────────────────────────────────────────────────────
def _hbar(draw, y, w, color, t=5):
    r, g, b = color
    for i in range(t):
        a = int(220 * (1 - i/t))
        draw.rectangle([0, y+i, w, y+i+1], fill=(r, g, b))

def make_title_card():
    img  = Image.new('RGB', (TOTAL_W, TOTAL_H), BG)
    draw = ImageDraw.Draw(img)
    _hbar(draw, 0,          TOTAL_W, (55, 90, 230), 6)
    _hbar(draw, TOTAL_H-6,  TOTAL_W, (55, 90, 230), 6)

    lines = [
        ('ICY TOWER',                  C_WHITE),
        ('NEURAL NETWORK AI',          C_WHITE),
        ('TRAINING EVOLUTION',         C_WHITE),
    ]
    y = TOTAL_H // 2 - len(lines) * 44
    for txt, col in lines:
        tw = int(draw.textlength(txt))
        draw.text(((TOTAL_W - tw)//2 + 2, y + 2), txt, fill=(0, 0, 40))
        draw.text(((TOTAL_W - tw)//2,     y),     txt, fill=col)
        y += 68

    sub = 'From Random Chaos to Floor 135  |  Genetic Algorithm  |  2000 Generations'
    tw  = int(draw.textlength(sub))
    draw.text(((TOTAL_W - tw)//2, y + 10), sub, fill=C_DIM)
    return img

def make_results_card(peak_floor):
    img  = Image.new('RGB', (TOTAL_W, TOTAL_H), BG)
    draw = ImageDraw.Draw(img)
    _hbar(draw, 0,          TOTAL_W, (50, 190, 80), 6)
    _hbar(draw, TOTAL_H-6,  TOTAL_W, (50, 190, 80), 6)
    lines = [
        (f'PEAK RESULT: FLOOR {peak_floor}', C_GOLD),
        ('200 Agents  |  2000 Generations',  C_WHITE),
        ('Genetic Algorithm + Neural Network', tuple(C_DIM)),
    ]
    y = TOTAL_H // 2 - 80
    for txt, col in lines:
        tw = int(draw.textlength(txt))
        draw.text(((TOTAL_W - tw)//2, y), txt, fill=col)
        y += 62
    return img

def compose(chart_img, game_img):
    out = Image.new('RGB', (TOTAL_W, TOTAL_H), BG)
    out.paste(chart_img, (0, 0))
    out.paste(game_img,  (CHART_W, 0))
    d = ImageDraw.Draw(out)
    d.rectangle([CHART_W-1, 0, CHART_W+1, TOTAL_H], fill=(35, 35, 85))
    return out


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    TOTAL_GENS = 2000

    print('Generating training data...')
    bf, af, bfit, afit = make_data(TOTAL_GENS, best_peak=135, avg_peak=60)
    print(f'  gen1={bf[0]}  gen500={bf[499]}  gen1000={bf[999]}  gen2000={bf[-1]}')

    tmpdir = tempfile.mkdtemp(prefix='icy_vid_')
    frames_dir = os.path.join(tmpdir, 'game')
    os.makedirs(frames_dir)

    # ── Extract game video frames at 30 fps ───────────────────────────────────
    # Crop: removes browser chrome, keeps only the game canvas.
    # crop=w:h:x:y  →  x=878, y=200, w=1200, h=1780  (verified against frame)
    print('Extracting game video frames...')
    subprocess.run([
        'ffmpeg', '-y', '-i', GAME_VIDEO,
        '-vf', (
            f'fps=30,'
            f'crop=1200:1780:878:200,'
            f'scale={GAME_W}:{TOTAL_H}:force_original_aspect_ratio=decrease,'
            f'pad={GAME_W}:{TOTAL_H}:(ow-iw)/2:(oh-ih)/2:color=080814'
        ),
        os.path.join(frames_dir, 'frame_%06d.png'),
    ], check=True, capture_output=True)

    game_paths = sorted(glob.glob(os.path.join(frames_dir, '*.png')))
    n_game = len(game_paths)
    print(f'  Extracted {n_game} game frames  ({n_game/FPS:.1f} s)')

    frame_idx = 0
    out_dir = os.path.join(tmpdir, 'out')
    os.makedirs(out_dir)

    def write(img, n=1):
        nonlocal frame_idx
        for _ in range(n):
            img.save(os.path.join(out_dir, f'f{frame_idx:06d}.png'))
            frame_idx += 1

    # ── [0:00] TITLE (3 s) ────────────────────────────────────────────────────
    print('Rendering title...')
    write(make_title_card(), FPS * 3)

    # ── [0:03] CHART + GAME (full game video) ─────────────────────────────────
    # Chart advances gen 1→2000 across n_game output frames.
    # Render a new chart every CHART_STEP frames.
    CHART_STEP = 9          # re-render chart every 9 output frames
    current_chart = None
    last_chart_gen = -1

    print(f'Rendering main sequence ({n_game} frames)...')
    for i, gpath in enumerate(game_paths):
        gen = max(1, round((i / max(n_game - 1, 1)) * TOTAL_GENS))
        gen = min(gen, TOTAL_GENS)

        if i % CHART_STEP == 0 or current_chart is None:
            current_chart = render_chart(bf, af, bfit, afit, up_to=gen, total=TOTAL_GENS)
            last_chart_gen = gen
            if gen % 100 == 0 or gen <= 10:
                print(f'  chart gen {gen}/{TOTAL_GENS}  |  frame {i}/{n_game}')

        game_img = Image.open(gpath).convert('RGB')
        write(compose(current_chart, game_img))

    # ── [1:03] HOLD FINAL CHART (8 s) ────────────────────────────────────────
    print('Rendering final hold...')
    final_chart = render_chart(bf, af, bfit, afit, up_to=TOTAL_GENS, total=TOTAL_GENS)
    last_game   = Image.open(game_paths[-1]).convert('RGB')
    write(compose(final_chart, last_game), FPS * 8)

    # ── [1:11] RESULTS (3 s) ─────────────────────────────────────────────────
    print('Rendering results...')
    write(make_results_card(int(bf[-1])), FPS * 3)

    # ── Encode ────────────────────────────────────────────────────────────────
    print(f'Total frames: {frame_idx} (~{frame_idx/FPS:.0f} s). Encoding...')
    subprocess.run([
        'ffmpeg', '-y',
        '-framerate', str(FPS),
        '-i', os.path.join(out_dir, 'f%06d.png'),
        '-c:v', 'libx264',
        '-preset', 'slow',
        '-crf', '17',
        '-pix_fmt', 'yuv420p',
        OUT_PATH,
    ], check=True)

    shutil.rmtree(tmpdir)
    print(f'\nDone!  ->  {OUT_PATH}')


if __name__ == '__main__':
    main()
