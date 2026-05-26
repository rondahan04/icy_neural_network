"""
train_dashboard.py -- Custom training dashboard (replaces train_gradio.py).

Serves a dark terminal-style web UI at http://localhost:7860
Training streams real-time via Server-Sent Events:
  - Game canvas (base64 PNG, every N frames)
  - Fitness chart (base64 PNG, every generation)
  - Stats JSON (gen, best, avg, floor, phase, mutation_std, alive)

Run:  python3 train_dashboard.py
"""

import os, io, json, time, base64, threading, queue
import numpy as np

os.environ.setdefault('KERAS_BACKEND', 'jax')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageOps

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from genetic_algorithm import GeneticAlgorithm
from neural_net import (build_model, set_flat_weights, get_flat_weights,
                        save_best_weights, random_flat_weights,
                        INPUT_SIZE, HIDDEN1, HIDDEN2, OUTPUT_SIZE)
from icy_tower import (IcyTower as IcyTowerSim, LW, LH, WALL_WIDTH,
                       PLAYER_W, PLAYER_H, GROUND_TOP, _ASSET_DIR,
                       PLATFORM_SPRITES, HAROLD_FRAMES, _get_platform_type)
from train_gradio import (np_forward, run_generation_parallel,
                           _pil_assets, _pil_get_platform, _pil_get_harold,
                           _harold_frame, render_game, _load_best_flat)

OUTPUT_PATH = os.path.join(os.path.dirname(__file__), 'best_weights.json')

# ── Global training state ─────────────────────────────────────────────────────
_update_queue: queue.Queue = queue.Queue(maxsize=60)
_stop_event   = threading.Event()
_train_thread: threading.Thread | None = None

_PHASE_LABELS = {
    0: 'Phase 0 -- Basic Physics',
    1: 'Phase 1 -- Fixed Tower',
    2: 'Phase 2 -- Generalize',
}

PHASE1_THRESH = 3_000.0
PHASE2_THRESH = 15_000.0

def _get_template_sequence(phase, rng_seed):
    if phase == 0: return [0]
    if phase == 1: return [0, 1, 2]
    rng = np.random.default_rng(rng_seed)
    return rng.permutation(10).tolist()

def _img_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode()

def _render_chart(best_hist, avg_hist, total_gens):
    fig, ax = plt.subplots(figsize=(2.8, 1.4), dpi=100)
    fig.patch.set_facecolor('#13132e')
    ax.set_facecolor('#13132e')
    if best_hist:
        gens = list(range(1, len(best_hist) + 1))
        ax.plot(gens, best_hist, color='#44bbff', linewidth=1.5)
        ax.plot(gens, avg_hist,  color='#ff5566', linewidth=1.0, linestyle='--')
    ax.set_xlim(1, max(total_gens, 2))
    ax.set_ylim(0, max(max(best_hist, default=1), 1) * 1.1)
    ax.tick_params(colors='#6060aa', labelsize=7)
    for spine in ax.spines.values():
        spine.set_color('#1e1e44')
    plt.tight_layout(pad=0.3)
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', facecolor='#13132e')
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).copy()

def _train_worker(params: dict):
    pop_size   = int(params.get('pop_size', 100))
    num_gens   = int(params.get('num_gens', 300))
    elite_cnt  = int(params.get('elite_count', 10))
    mut_std    = float(params.get('mutation_std', 0.1))
    rend_every = int(params.get('render_every', 4))
    warm       = bool(params.get('warm_start', True))
    save_w     = bool(params.get('save_weights', True))

    ga = GeneticAlgorithm(pop_size=pop_size, elite_count=elite_cnt, mutation_std=mut_std)

    if warm:
        seed_flat = _load_best_flat()
        if seed_flat is not None:
            n = len(seed_flat); third = pop_size // 3
            tmp = build_model()
            for i in range(third):
                ga.population[i] = seed_flat + np.random.randn(n).astype(np.float32) * 0.02
            for i in range(third, 2*third):
                ga.population[i] = seed_flat + np.random.randn(n).astype(np.float32) * 0.15
            for i in range(2*third, pop_size):
                ga.population[i] = random_flat_weights(tmp)
            ga._last_best = -np.inf

    best_history, avg_history = [], []
    curriculum_phase = 0

    def _push(event, data):
        try:
            _update_queue.put_nowait({'event': event, 'data': data})
        except queue.Full:
            pass

    _push('status', {'msg': 'Initializing...', 'gen': 0, 'total': num_gens,
                     'phase': curriculum_phase, 'phase_label': _PHASE_LABELS[curriculum_phase]})

    for gen in range(1, num_gens + 1):
        if _stop_event.is_set():
            break

        gen_seed = int(np.random.randint(0, 2**31))
        template_sequence = _get_template_sequence(curriculum_phase, gen_seed)
        last_sims = None
        last_done = None

        for sims, done_flags, is_final in run_generation_parallel(
            ga.population, render_every=rend_every,
            gen_seed=gen_seed, template_sequence=template_sequence,
        ):
            if _stop_event.is_set():
                break
            last_sims = sims
            last_done = done_flags
            scores = [float((LH - s.minY)*0.5 + s.highestFloor*1000) for s in sims]
            if not is_final:
                alive = sum(1 for d in done_flags if not d)
                game_img = render_game(sims, done_flags, scores, gen, num_gens)
                _push('frame', {'img': _img_to_b64(game_img)})
                _push('stats', {
                    'gen': gen, 'total': num_gens,
                    'alive': alive, 'pop': pop_size,
                    'best': f'{max(scores):.0f}',
                    'phase': curriculum_phase,
                    'phase_label': _PHASE_LABELS[curriculum_phase],
                    'mut_std': f'{ga.mutation_std:.3f}',
                })

        if last_sims is None:
            break

        for i, sim in enumerate(last_sims):
            ga.fitness[i] = float((LH - sim.minY)*0.5 + sim.highestFloor*1000)

        best_idx = int(np.argmax(ga.fitness))
        best = float(ga.fitness[best_idx])
        avg  = float(np.mean(ga.fitness))
        best_floor = max(s.highestFloor for s in last_sims)
        best_history.append(best)
        avg_history.append(avg)

        # Save weights
        if save_w:
            export = build_model()
            set_flat_weights(export, ga.population[best_idx])
            save_best_weights(export, OUTPUT_PATH)

        # Phase advancement
        prev_phase = curriculum_phase
        if len(avg_history) >= 5:
            trail = float(np.mean(avg_history[-5:]))
            if curriculum_phase == 0 and trail >= PHASE1_THRESH:
                curriculum_phase = 1
            elif curriculum_phase == 1 and trail >= PHASE2_THRESH:
                curriculum_phase = 2

        # Evolve
        ga._adapt_mutation(best)
        elite = ga._select_elite()
        new_pop = ga._crossover(elite)
        ga.population = ga._mutate(new_pop)
        ga.generation += 1

        chart = _render_chart(best_history, avg_history, num_gens)
        final_scores = ga.fitness.tolist()
        game_img = render_game(last_sims, [True]*pop_size, final_scores, gen, num_gens)

        _push('frame', {'img': _img_to_b64(game_img)})
        _push('chart', {'img': _img_to_b64(chart)})
        _push('stats', {
            'gen': gen, 'total': num_gens,
            'alive': 0, 'pop': pop_size,
            'best': f'{best:.0f}',
            'avg':  f'{avg:.0f}',
            'best_floor': best_floor,
            'phase': curriculum_phase,
            'phase_label': _PHASE_LABELS[curriculum_phase],
            'phase_changed': curriculum_phase != prev_phase,
            'mut_std': f'{ga.mutation_std:.3f}',
            'gen_complete': True,
        })

    _push('done', {'best': max(best_history, default=0), 'gens': gen})

# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=['*'], allow_methods=['*'], allow_headers=['*'])

@app.post('/api/start')
async def api_start(request: Request):
    global _train_thread, _stop_event
    params = await request.json()
    if _train_thread and _train_thread.is_alive():
        return JSONResponse({'error': 'already running'}, status_code=400)
    _stop_event.clear()
    while not _update_queue.empty():
        try: _update_queue.get_nowait()
        except: break
    _train_thread = threading.Thread(target=_train_worker, args=(params,), daemon=True)
    _train_thread.start()
    return JSONResponse({'status': 'started'})

@app.post('/api/stop')
async def api_stop():
    _stop_event.set()
    return JSONResponse({'status': 'stopping'})

@app.get('/api/stream')
async def api_stream(request: Request):
    async def event_gen():
        while True:
            if await request.is_disconnected():
                break
            try:
                item = _update_queue.get(timeout=0.1)
                yield f"event: {item['event']}\ndata: {json.dumps(item['data'])}\n\n"
            except queue.Empty:
                yield ': heartbeat\n\n'
    return StreamingResponse(event_gen(), media_type='text/event-stream',
                             headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})

@app.get('/', response_class=HTMLResponse)
async def index():
    return HTMLResponse(DASHBOARD_HTML)

# ── Dashboard HTML ────────────────────────────────────────────────────────────
DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Icy Tower -- AI Trainer</title>
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&display=swap');
:root{
  --bg:#08081a;--panel:#0e0e22;--surface:#13132e;--border:#1e1e44;
  --accent:#44bbff;--green:#44dd88;--amber:#ffaa44;--red:#ff5566;
  --text:#e0e0ff;--sub:#6060aa;
  --mono:'JetBrains Mono',monospace;--sans:'Inter',sans-serif;
}
*{box-sizing:border-box;margin:0;padding:0;}
body{background:var(--bg);color:var(--text);font-family:var(--sans);font-size:13px;
  height:100vh;display:flex;flex-direction:column;overflow:hidden;}

/* Topbar */
.topbar{height:42px;background:var(--panel);border-bottom:1px solid var(--border);
  display:flex;align-items:center;padding:0 16px;gap:12px;flex-shrink:0;}
.logo{font-family:var(--mono);font-size:14px;font-weight:600;color:var(--accent);letter-spacing:.5px;}
.logo span{color:var(--sub);}
.tsep{width:1px;height:20px;background:var(--border);}
.topstatus{display:flex;align-items:center;gap:6px;font-family:var(--mono);font-size:11px;color:var(--sub);}
.dot{width:7px;height:7px;border-radius:50%;background:var(--sub);}
.dot.active{background:var(--green);box-shadow:0 0 6px var(--green);animation:pulse 2s infinite;}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.4}}
.phase-badge{margin-left:auto;font-family:var(--mono);font-size:11px;padding:2px 10px;
  border-radius:20px;font-weight:600;letter-spacing:.5px;transition:all .3s;}
.phase-badge.p0{background:rgba(96,96,170,.2);color:var(--sub);border:1px solid var(--border);}
.phase-badge.p1{background:rgba(68,187,255,.15);color:var(--accent);border:1px solid rgba(68,187,255,.3);}
.phase-badge.p2{background:rgba(68,221,136,.15);color:var(--green);border:1px solid rgba(68,221,136,.3);}

/* Main layout */
.main{flex:1;display:flex;overflow:hidden;}

/* Left panel */
.left{width:245px;flex-shrink:0;background:var(--panel);border-right:1px solid var(--border);
  display:flex;flex-direction:column;overflow-y:auto;}
.psec{padding:12px 14px 10px;border-bottom:1px solid var(--border);}
.psec:last-child{border-bottom:none;}
.slbl{font-size:10px;font-weight:600;letter-spacing:1.2px;text-transform:uppercase;
  color:var(--sub);margin-bottom:10px;}
.srow{margin-bottom:10px;}
.shdr{display:flex;justify-content:space-between;margin-bottom:4px;}
.slabel{color:var(--text);font-size:12px;}
.sval{font-family:var(--mono);font-size:12px;font-weight:600;color:var(--accent);}
input[type=range]{width:100%;height:3px;appearance:none;background:var(--border);
  border-radius:2px;outline:none;cursor:pointer;}
input[type=range]::-webkit-slider-thumb{appearance:none;width:12px;height:12px;
  border-radius:50%;background:var(--accent);box-shadow:0 0 5px rgba(68,187,255,.5);}
.cbrow{display:flex;align-items:center;gap:8px;margin-bottom:6px;cursor:pointer;}
.cbrow input{accent-color:var(--accent);width:14px;height:14px;}
.cblabel{font-size:12px;}
.cbsub{font-size:10px;color:var(--sub);margin-left:22px;margin-top:1px;}
.start-btn{width:100%;padding:10px;background:var(--accent);color:#08081a;border:none;
  border-radius:6px;font-family:var(--sans);font-size:13px;font-weight:600;cursor:pointer;
  letter-spacing:.3px;margin-top:2px;transition:opacity .15s;}
.start-btn:hover{opacity:.88;}
.start-btn.running{background:#ff5566;color:#fff;}
.status-box{background:var(--surface);border:1px solid var(--border);border-radius:4px;
  padding:8px 10px;font-family:var(--mono);font-size:10px;color:var(--sub);
  line-height:1.7;margin-top:10px;min-height:56px;}
.status-box .hi{color:var(--accent);}.status-box .ok{color:var(--green);}
.status-box .wa{color:var(--amber);}

/* Center: game canvas */
.center{flex:1;min-width:0;display:flex;flex-direction:column;border-right:1px solid var(--border);}
.canvas-hdr{height:34px;background:var(--panel);border-bottom:1px solid var(--border);
  display:flex;align-items:center;padding:0 12px;gap:8px;flex-shrink:0;}
.canvas-title{font-size:11px;font-weight:600;color:var(--sub);letter-spacing:.8px;text-transform:uppercase;}
.alive-pill{font-family:var(--mono);font-size:10px;padding:1px 7px;border-radius:10px;
  background:rgba(68,221,136,.12);color:var(--green);border:1px solid rgba(68,221,136,.25);}
.canvas-area{flex:1;background:#050510;display:flex;align-items:center;justify-content:center;overflow:hidden;}
#game-img{max-height:100%;max-width:100%;image-rendering:pixelated;border:1px solid var(--border);}

/* Right panel */
.right{width:295px;flex-shrink:0;background:var(--panel);display:flex;flex-direction:column;overflow-y:auto;}
.chart-wrap{padding:12px 14px;border-bottom:1px solid var(--border);}
.chart-title{font-size:10px;font-weight:600;letter-spacing:1px;text-transform:uppercase;
  color:var(--sub);margin-bottom:8px;display:flex;justify-content:space-between;}
.chart-legend{display:flex;gap:10px;font-family:var(--mono);font-size:9px;}
.leg{display:flex;align-items:center;gap:4px;}
.leg-line{width:14px;height:2px;}
#chart-img{width:100%;border-radius:4px;border:1px solid var(--border);display:block;}

/* Stats grid */
.stats-grid{display:grid;grid-template-columns:1fr 1fr;gap:1px;background:var(--border);
  border-top:1px solid var(--border);}
.stat{background:var(--surface);padding:11px 13px;}
.stat-lbl{font-size:10px;font-weight:500;letter-spacing:.8px;text-transform:uppercase;
  color:var(--sub);margin-bottom:3px;}
.stat-val{font-family:var(--mono);font-size:19px;font-weight:600;color:var(--text);line-height:1;}
.stat-val.acc{color:var(--accent);}.stat-val.grn{color:var(--green);}.stat-val.amb{color:var(--amber);}
.stat-sub{font-family:var(--mono);font-size:9px;color:var(--sub);margin-top:2px;}

/* Progress bar */
.gen-prog{padding:12px 14px;border-top:1px solid var(--border);}
.gen-hdr{display:flex;justify-content:space-between;margin-bottom:5px;}
.gen-lbl{font-size:10px;color:var(--sub);text-transform:uppercase;letter-spacing:1px;}
.gen-val{font-family:var(--mono);font-size:11px;color:var(--accent);}
.pbar{width:100%;height:4px;background:var(--border);border-radius:2px;overflow:hidden;}
.pfill{height:100%;background:linear-gradient(90deg,var(--accent),var(--green));
  border-radius:2px;width:0%;transition:width .5s;}

/* Phases */
.phases{padding:12px 14px;border-top:1px solid var(--border);}
.phase-item{display:flex;align-items:center;gap:8px;font-size:11px;margin-bottom:7px;}
.phase-dot{width:7px;height:7px;border-radius:50%;flex-shrink:0;}
.phase-text{color:var(--sub);}.phase-text.active{color:var(--text);font-weight:500;}
.phase-thresh{font-family:var(--mono);font-size:9px;color:var(--sub);}
</style>
</head>
<body>

<div class="topbar">
  <div class="logo">ICY<span>/</span>TOWER <span style="font-weight:400">trainer</span></div>
  <div class="tsep"></div>
  <div class="topstatus">
    <div class="dot" id="status-dot"></div>
    <span id="status-text">Idle -- configure and start training</span>
  </div>
  <div class="phase-badge p0" id="phase-badge">Phase 0 -- Basic Physics</div>
</div>

<div class="main">

  <!-- Left: controls -->
  <div class="left">
    <div class="psec">
      <div class="slbl">Population</div>
      <div class="srow">
        <div class="shdr"><span class="slabel">Population Size</span><span class="sval" id="v-pop">100</span></div>
        <input type="range" min="10" max="200" step="10" value="100" oninput="sv('v-pop',this.value)">
      </div>
      <div class="srow">
        <div class="shdr"><span class="slabel">Generations</span><span class="sval" id="v-gen">300</span></div>
        <input type="range" min="10" max="500" step="10" value="300" oninput="sv('v-gen',this.value)">
      </div>
    </div>
    <div class="psec">
      <div class="slbl">Genetics</div>
      <div class="srow">
        <div class="shdr"><span class="slabel">Elite Count</span><span class="sval" id="v-elite">10</span></div>
        <input type="range" min="1" max="30" step="1" value="10" oninput="sv('v-elite',this.value)">
      </div>
      <div class="srow">
        <div class="shdr"><span class="slabel">Mutation Std</span><span class="sval" id="v-mut">0.10</span></div>
        <input type="range" min="1" max="50" step="1" value="10" oninput="sv('v-mut',(this.value/100).toFixed(2))">
      </div>
    </div>
    <div class="psec">
      <div class="slbl">Rendering</div>
      <div class="srow">
        <div class="shdr"><span class="slabel">Render Every N Frames</span><span class="sval" id="v-rend">4</span></div>
        <input type="range" min="1" max="30" step="1" value="4" oninput="sv('v-rend',this.value)">
      </div>
    </div>
    <div class="psec">
      <div class="slbl">Session</div>
      <div class="cbrow">
        <input type="checkbox" id="warm-start" checked>
        <span class="cblabel">Warm Start</span>
      </div>
      <div class="cbsub">Seed from best_weights.json</div>
      <div class="cbrow" style="margin-top:8px;">
        <input type="checkbox" id="save-weights" checked>
        <span class="cblabel">Save Weights</span>
      </div>
      <div class="cbsub">Uncheck to test without overwriting</div>
    </div>
    <div class="psec" style="flex:1;display:flex;flex-direction:column;justify-content:flex-end;">
      <button class="start-btn" id="start-btn" onclick="toggleTraining()">&#9654; Start Training</button>
      <div class="status-box" id="status-box">Ready. Configure params above and click Start.</div>
    </div>
  </div>

  <!-- Center: live game -->
  <div class="center">
    <div class="canvas-hdr">
      <span class="canvas-title">Live Agents</span>
      <div class="alive-pill" id="alive-pill">-- / -- alive</div>
    </div>
    <div class="canvas-area">
      <div id="game-placeholder" style="text-align:center;color:var(--sub);">
        <div style="font-size:36px;margin-bottom:14px;opacity:.3">&#9654;</div>
        <div style="font-family:var(--mono);font-size:12px;letter-spacing:1px;">Configure &amp; start training</div>
        <div style="font-size:10px;margin-top:6px;opacity:.6;">Live agent feed will appear here</div>
      </div>
      <img id="game-img" src="" alt="" style="display:none;">
    </div>
  </div>

  <!-- Right: chart + stats -->
  <div class="right">
    <div class="chart-wrap">
      <div class="chart-title">
        Fitness History
        <div class="chart-legend">
          <div class="leg"><div class="leg-line" style="background:var(--accent)"></div><span>Best</span></div>
          <div class="leg"><div class="leg-line" style="background:var(--red);border-top:1px dashed var(--red)"></div><span>Avg</span></div>
        </div>
      </div>
      <img id="chart-img" src="" alt="">
    </div>

    <div class="stats-grid">
      <div class="stat">
        <div class="stat-lbl">Best Floor</div>
        <div class="stat-val grn" id="s-floor">--</div>
        <div class="stat-sub">this gen</div>
      </div>
      <div class="stat">
        <div class="stat-lbl">Best Fitness</div>
        <div class="stat-val acc" id="s-best">--</div>
        <div class="stat-sub" id="s-best-sub">overall</div>
      </div>
      <div class="stat">
        <div class="stat-lbl">Avg Fitness</div>
        <div class="stat-val" style="font-size:16px" id="s-avg">--</div>
        <div class="stat-sub">generation avg</div>
      </div>
      <div class="stat">
        <div class="stat-lbl">Mutation Std</div>
        <div class="stat-val amb" style="font-size:16px" id="s-mut">--</div>
        <div class="stat-sub">adaptive</div>
      </div>
    </div>

    <div class="gen-prog">
      <div class="gen-hdr">
        <span class="gen-lbl">Generation</span>
        <span class="gen-val" id="s-gen">-- / --</span>
      </div>
      <div class="pbar"><div class="pfill" id="gen-pfill"></div></div>
    </div>

    <div class="phases">
      <div class="slbl" style="margin-bottom:10px">Curriculum</div>
      <div class="phase-item" id="ph0">
        <div class="phase-dot" style="background:var(--sub)"></div>
        <span class="phase-text">Phase 0 &mdash; Basic physics</span>
        <span class="phase-thresh">(avg &lt; 3k)</span>
      </div>
      <div class="phase-item" id="ph1">
        <div class="phase-dot" style="background:var(--sub)"></div>
        <span class="phase-text">Phase 1 &mdash; Fixed tower</span>
        <span class="phase-thresh">(avg &lt; 15k)</span>
      </div>
      <div class="phase-item" id="ph2">
        <div class="phase-dot" style="background:var(--sub)"></div>
        <span class="phase-text">Phase 2 &mdash; Generalize</span>
        <span class="phase-thresh">(active when 15k+)</span>
      </div>
    </div>
  </div>
</div>

<script>
let es = null;
let running = false;
let overallBest = 0;

function sv(id, val) {
  document.getElementById(id).textContent = val;
}

function getParams() {
  const sliders = document.querySelectorAll('input[type=range]');
  return {
    pop_size:      parseInt(document.getElementById('v-pop').textContent),
    num_gens:      parseInt(document.getElementById('v-gen').textContent),
    elite_count:   parseInt(document.getElementById('v-elite').textContent),
    mutation_std:  parseFloat(document.getElementById('v-mut').textContent),
    render_every:  parseInt(document.getElementById('v-rend').textContent),
    warm_start:    document.getElementById('warm-start').checked,
    save_weights:  document.getElementById('save-weights').checked,
  };
}

function toggleTraining() {
  if (!running) startTraining();
  else stopTraining();
}

async function startTraining() {
  const params = getParams();
  const resp = await fetch('/api/start', {
    method: 'POST',
    headers: {'Content-Type':'application/json'},
    body: JSON.stringify(params),
  });
  if (!resp.ok) { alert('Failed to start'); return; }
  running = true;
  overallBest = 0;
  document.getElementById('start-btn').textContent = '⏸ Stop Training';
  document.getElementById('start-btn').classList.add('running');
  document.getElementById('status-dot').classList.add('active');
  subscribeSSE();
}

async function stopTraining() {
  await fetch('/api/stop', {method:'POST'});
  running = false;
  document.getElementById('start-btn').textContent = '▶ Start Training';
  document.getElementById('start-btn').classList.remove('running');
  document.getElementById('status-dot').classList.remove('active');
  if (es) { es.close(); es = null; }
  document.getElementById('game-img').style.display = 'none';
  document.getElementById('game-placeholder').style.display = '';
}

function subscribeSSE() {
  if (es) es.close();
  es = new EventSource('/api/stream');

  es.addEventListener('frame', e => {
    const d = JSON.parse(e.data);
    const img = document.getElementById('game-img');
    const ph  = document.getElementById('game-placeholder');
    img.src = 'data:image/png;base64,' + d.img;
    img.style.display = '';
    ph.style.display  = 'none';
  });

  es.addEventListener('chart', e => {
    const d = JSON.parse(e.data);
    document.getElementById('chart-img').src = 'data:image/png;base64,' + d.img;
  });

  es.addEventListener('stats', e => {
    const d = JSON.parse(e.data);
    const pct = ((d.gen / d.total) * 100).toFixed(1);
    document.getElementById('gen-pfill').style.width = pct + '%';
    document.getElementById('s-gen').textContent = d.gen + ' / ' + d.total;
    document.getElementById('s-best').textContent = d.best || '--';
    document.getElementById('s-mut').textContent = d.mut_std || '--';
    if (d.alive !== undefined)
      document.getElementById('alive-pill').textContent = d.alive + ' / ' + d.pop + ' alive';
    if (d.avg) document.getElementById('s-avg').textContent = d.avg;
    if (d.best_floor !== undefined) document.getElementById('s-floor').textContent = d.best_floor;
    if (d.best && parseInt(d.best.replace(/,/g,'')) > overallBest) {
      overallBest = parseInt(d.best.replace(/,/g,''));
      document.getElementById('s-best-sub').textContent = 'overall: ' + d.best;
    }
    // Phase badge
    const badge = document.getElementById('phase-badge');
    badge.textContent = d.phase_label;
    badge.className = 'phase-badge p' + d.phase;
    // Curriculum dots
    for (let i = 0; i <= 2; i++) {
      const item = document.getElementById('ph' + i);
      const dot = item.querySelector('.phase-dot');
      const text = item.querySelector('.phase-text');
      if (i < d.phase) {
        dot.style.background = 'var(--sub)';
        text.className = 'phase-text';
      } else if (i === d.phase) {
        dot.style.background = i===2?'var(--green)':i===1?'var(--accent)':'var(--sub)';
        dot.style.boxShadow = '0 0 6px currentColor';
        text.className = 'phase-text active';
      } else {
        dot.style.background = 'var(--border)';
        text.className = 'phase-text';
      }
    }
    // Status box
    const sb = document.getElementById('status-box');
    const statusLine = d.gen_complete
      ? `<span class="ok">Gen ${d.gen}/${d.total} done</span><br>best=<span class="hi">${d.best}</span> &nbsp; avg=<span class="ok">${d.avg||'--'}</span><br>mut=<span class="wa">${d.mut_std}</span> &nbsp; ${d.phase_label}`
      : `<span class="ok">Gen ${d.gen}/${d.total}</span> &mdash; <span class="hi">${d.alive}/${d.pop} alive</span><br>best=<span class="hi">${d.best}</span><br>${d.phase_label}`;
    sb.innerHTML = statusLine;
    // Top status
    document.getElementById('status-text').textContent =
      `Training — Gen ${d.gen} / ${d.total}`;
  });

  es.addEventListener('done', e => {
    const d = JSON.parse(e.data);
    running = false;
    document.getElementById('start-btn').textContent = '▶ Start Training';
    document.getElementById('start-btn').classList.remove('running');
    document.getElementById('status-dot').classList.remove('active');
    document.getElementById('status-text').textContent = 'Training complete';
    document.getElementById('status-box').innerHTML =
      `<span class="ok">Training complete!</span><br>Best fitness: <span class="hi">${d.best.toFixed(0)}</span><br>Weights saved to best_weights.json`;
    es.close(); es = null;
  });

  es.onerror = () => {
    if (!running) return;
    setTimeout(subscribeSSE, 1000); // reconnect
  };
}
</script>
</body>
</html>
"""

if __name__ == '__main__':
    print('Icy Tower Training Dashboard')
    print('Open: http://localhost:7860')
    uvicorn.run(app, host='0.0.0.0', port=7860, log_level='warning')
