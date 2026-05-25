"""
icy_tower.py — Python port of game.js.

One file, two modes:
  • render=True  → pygame window, playable by human or AI
  • render=False → headless, used by training pipeline (no pygame overhead)

Standalone (human):  python icy_tower.py
AI watch mode:       python icy_tower.py --ai
Training:            from icy_tower import IcyTower; g = IcyTower()

Physics and constants are line-for-line copies of game.js — zero sim gap.
"""

import sys
import random
import numpy as np

# ── Constants — exact copy from game.js ──────────────────────────────────────
LW           = 400
LH           = 600
WALL_WIDTH   = 38
PLAY_WIDTH   = LW - WALL_WIDTH * 2   # 324 (kept for state normalisation)
GROUND_TOP   = LH - 22               # 578

gravity      = 0.5
friction     = 0.8
baseJump     = -10
PLAYER_SPEED = 5      # player.speed

PLAYER_W   = 22       # player.width
PLAYER_H   = 30       # player.height
PLATFORM_H = 14       # platform.height

STANDARD_WIDTH = round(LW * 0.27)   # 108
NARROW_WIDTH   = round(LW * 0.12)   #  48
VERTICAL_GAP   = 90

NUM_PLATFORMS = 10
NUM_NEARBY    = 3     # platforms fed to NN state vector
MAX_FRAMES    = 600   # 10 s at 60 fps

# ── Colours (pygame RGB) ──────────────────────────────────────────────────────
_C_BG       = (26,  26,  46)
_C_WALL     = (74,  74, 106)
_C_GROUND   = (42,  90,  42)
_C_PLATFORM = (90, 175, 255)
_C_PLAYER   = (255, 200,  50)
_C_WHITE    = (255, 255, 255)
_C_GREY     = (160, 160, 160)


class IcyTower:
    """
    Icy Tower game — physics port of game.js.

    API (same as old IcyTowerSim):
        state = game.reset()
        state, reward, done = game.step(left, right, jump)

    For training use render=False (default).
    For watching use render=True.
    """

    def __init__(self, render: bool = False, fps: int = 60):
        self._render = render
        self._fps    = fps
        self._screen = None
        self._clock  = None
        self._font_sm = None
        self._font_lg = None

        if render:
            import pygame as _pg
            self._pg = _pg
            _pg.init()
            self._screen   = _pg.display.set_mode((LW, LH))
            _pg.display.set_caption('Icy Tower — Python')
            self._clock    = _pg.time.Clock()
            self._font_sm  = _pg.font.SysFont(None, 22)
            self._font_lg  = _pg.font.SysFont(None, 36)
        else:
            self._pg = None

    # ── Initialisation ────────────────────────────────────────────────────────

    def reset(self, seed=None):
        if seed is not None:
            random.seed(seed)

        # Player  (mirrors player object literal in game.js)
        self.x        = float(LW / 2 - PLAYER_W / 2)
        self.y        = float(GROUND_TOP - PLAYER_H)
        self.velX     = 0.0
        self.velY     = 0.0
        self.jumping  = False
        self.onGround = True
        self.touchingLeftWall  = False
        self.touchingRightWall = False
        self.wallJumpUsed      = False

        # World
        self.groundY       = float(GROUND_TOP)
        self.totalScrolled = 0.0
        self.frame         = 0
        self.done          = False
        self.floorCounter  = 10      # let floorCounter = 10 in game.js
        self.highestFloor  = 0
        self.score         = 0

        # Platforms  (mirrors game.js for-loop, i = 0..9)
        pw = float(STANDARD_WIDTH)
        self.platforms = []
        for i in range(NUM_PLATFORMS):
            self.platforms.append({
                'x':           float(4 + random.random() * (LW - 8 - pw)),
                'y':           float(LH - VERTICAL_GAP * (i + 1)),
                'width':       pw,
                'height':      float(PLATFORM_H),
                'floorNumber': i + 1,
                'falling':     False,
                'fallVelY':    0.0,
            })

        return self._state()

    # ── Platform recycling — mirrors recyclePlatform() ────────────────────────

    def _recycle(self, p: dict):
        # JS: reduce(..., 0)  → effectively min(0, min_of_others)
        others_min = min((q['y'] for q in self.platforms if q is not p), default=0.0)
        top_y      = min(0.0, others_min)
        p['y']     = top_y - VERTICAL_GAP

        self.floorCounter   += 1
        p['floorNumber']     = self.floorCounter

        narrow_chance = min(0.7, max(0.0, (p['floorNumber'] - 15) * 0.02))
        pw        = float(NARROW_WIDTH if random.random() < narrow_chance else STANDARD_WIDTH)
        p['width']    = pw
        p['x']        = float(4 + random.random() * (LW - 8 - pw))
        p['falling']  = False
        p['fallVelY'] = 0.0

    # ── Physics step — mirrors updateGame() ──────────────────────────────────

    def step(self, left: bool, right: bool, jump: bool):
        """
        Advance one physics frame.
        Returns (state, totalScrolled, done) — same signature as old sim.
        """
        if self.done:
            return self._state(), self.totalScrolled, True

        # 1. Save wasOnGround, reset per-frame flags  (JS lines 1811-1814)
        wasOnGround            = self.onGround
        self.onGround          = False
        self.touchingLeftWall  = False
        self.touchingRightWall = False

        # 2. AI / keyboard inputs  (JS lines 1819-1821)
        if right and self.velX < PLAYER_SPEED:
            self.velX += 1.0
        if left and self.velX > -PLAYER_SPEED:
            self.velX -= 1.0
        if jump and not self.jumping:        # _doJump() normal branch
            self.jumping = True
            self.velY    = baseJump - abs(self.velX)

        # 3. Physics  (JS lines 1852-1855)
        self.velX *= friction
        self.velY += gravity
        self.x    += self.velX
        self.y    += self.velY

        # 4. Screen scroll  (JS lines 1895-1921)
        if self.y < LH / 4:
            scroll              = abs(self.velY)
            self.y             += scroll
            self.totalScrolled += scroll
            self.groundY       += scroll
            for p in self.platforms:
                p['y'] += scroll
                if p['y'] > LH + 20:
                    self._recycle(p)

        # 5. Fell off screen → done  (JS line 1925)
        if self.y > LH + PLAYER_H:
            self.done = True
            return self._state(), self.totalScrolled, True

        # 6. Wall collision  (JS lines 1932-1948)
        if self.x >= LW - WALL_WIDTH - PLAYER_W:
            self.x                 = float(LW - WALL_WIDTH - PLAYER_W)
            self.touchingRightWall = True
            self.velX             *= -0.2
        elif self.x <= WALL_WIDTH:
            self.x                = float(WALL_WIDTH)
            self.touchingLeftWall = True
            self.velX            *= -0.2

        # 7. Ground collision  (JS lines 1956-1963)
        if self.groundY <= LH and self.y >= self.groundY - PLAYER_H:
            self.y            = self.groundY - PLAYER_H
            self.jumping      = False
            self.velY         = 0.0
            self.onGround     = True
            self.wallJumpUsed = False

        # 8. Platform collision  (JS lines 1972-1997)
        for p in self.platforms:
            if p['falling']:
                p['fallVelY'] += 0.5
                p['y']        += p['fallVelY']
                if p['y'] > LH + 20:
                    self._recycle(p)
                continue

            player_on_this = (
                self.x            <  p['x'] + p['width']       and
                self.x + PLAYER_W >  p['x']                    and
                self.y + PLAYER_H >  p['y']                    and
                self.y + PLAYER_H <  p['y'] + p['height'] + 2  and
                self.velY         >= 0
            )

            if player_on_this:
                self.jumping      = False
                self.velY         = 0.0
                self.y            = p['y'] - PLAYER_H
                self.onGround     = True
                self.wallJumpUsed = False
                if p['floorNumber'] > self.highestFloor:
                    self.highestFloor = p['floorNumber']

        self.frame += 1
        if self.frame >= MAX_FRAMES:
            self.done = True

        return self._state(), self.totalScrolled, self.done

    # ── State vector — mirrors aiGameState() in game.js ──────────────────────

    def _state(self) -> np.ndarray:
        """14-dim normalised state vector, identical to aiGameState()."""
        px_n = (self.x - WALL_WIDTH) / PLAY_WIDTH
        py_n = self.y / LH
        vx_n = float(np.clip(self.velX / PLAYER_SPEED, -1.0, 1.0))
        vy_n = float(np.clip(self.velY / 20.0,         -1.0, 1.0))
        on_g = 1.0 if self.onGround else 0.0

        cx       = self.x + PLAYER_W / 2
        sorted_p = sorted(self.platforms, key=lambda p: abs(p['y'] - self.y))

        feats = []
        for i in range(NUM_NEARBY):
            if i < len(sorted_p):
                p  = sorted_p[i]
                dx = float(np.clip((p['x'] + p['width'] / 2 - cx) / LW, -1.0, 1.0))
                dy = float(np.clip((p['y'] - self.y)               / LH, -1.0, 1.0))
                dw = p['width'] / LW
                feats.extend([dx, dy, dw])
            else:
                feats.extend([0.0, 0.0, 0.0])

        return np.array([px_n, py_n, vx_n, vy_n, on_g] + feats, dtype=np.float32)

    # ── Rendering ─────────────────────────────────────────────────────────────

    def draw(self):
        """Draw one frame. No-op when render=False."""
        if not self._render:
            return
        pg = self._pg

        self._screen.fill(_C_BG)

        # Walls
        pg.draw.rect(self._screen, _C_WALL, (0, 0, WALL_WIDTH, LH))
        pg.draw.rect(self._screen, _C_WALL, (LW - WALL_WIDTH, 0, WALL_WIDTH, LH))

        # Ground
        gy = int(self.groundY)
        if gy < LH:
            pg.draw.rect(self._screen, _C_GROUND,
                         (WALL_WIDTH, gy, PLAY_WIDTH, LH - gy))

        # Platforms
        for p in self.platforms:
            py_, px_ = int(p['y']), int(p['x'])
            pw_, ph_ = int(p['width']), int(p['height'])
            if -20 < py_ < LH + 20:
                pg.draw.rect(self._screen, _C_PLATFORM, (px_, py_, pw_, ph_))
                # Ice shine strip
                pg.draw.rect(self._screen, (180, 220, 255),
                             (px_ + 2, py_ + 1, pw_ - 4, 3))

        # Player (simple rectangle; swap with sprite sheet if desired)
        pg.draw.rect(self._screen, _C_PLAYER,
                     (int(self.x), int(self.y), PLAYER_W, PLAYER_H))
        # Face dot
        face_x = int(self.x) + PLAYER_W - 6
        pg.draw.circle(self._screen, (80, 40, 0), (face_x, int(self.y) + 8), 3)

        # HUD
        floor_surf  = self._font_lg.render(str(self.highestFloor), True, _C_WHITE)
        label_surf  = self._font_sm.render('FLOOR', True, _C_GREY)
        scroll_surf = self._font_sm.render(f'scroll {self.totalScrolled:.0f}', True, _C_GREY)
        self._screen.blit(floor_surf,  (WALL_WIDTH + 6, 6))
        self._screen.blit(label_surf,  (WALL_WIDTH + 6, 34))
        self._screen.blit(scroll_surf, (WALL_WIDTH + 6, 52))

        pg.display.flip()

    def tick(self):
        """Cap frame rate. Call after draw() in interactive mode."""
        if self._render and self._clock:
            self._clock.tick(self._fps)

    def poll_events(self):
        """
        Process pygame events.
        Returns (left, right, jump, quit) from keyboard state.
        """
        if not self._render:
            return False, False, False, False
        pg  = self._pg
        quit_ = False
        for ev in pg.event.get():
            if ev.type == pg.QUIT:
                quit_ = True
            if ev.type == pg.KEYDOWN and ev.key == pg.K_ESCAPE:
                quit_ = True
        keys  = pg.key.get_pressed()
        left  = bool(keys[pg.K_LEFT]  or keys[pg.K_a])
        right = bool(keys[pg.K_RIGHT] or keys[pg.K_d])
        jump  = bool(keys[pg.K_SPACE] or keys[pg.K_UP] or keys[pg.K_w])
        return left, right, jump, quit_

    def close(self):
        if self._render and self._pg:
            self._pg.quit()


# ── AI watch mode helper ──────────────────────────────────────────────────────

def _nn_forward(flat_w: np.ndarray, state: np.ndarray) -> np.ndarray:
    """Numpy forward pass (no Keras) — matches neural_net.py architecture."""
    from neural_net import INPUT_SIZE, HIDDEN1, HIDDEN2, OUTPUT_SIZE
    shapes = [
        (INPUT_SIZE, HIDDEN1), (HIDDEN1,),
        (HIDDEN1,   HIDDEN2),  (HIDDEN2,),
        (HIDDEN2, OUTPUT_SIZE),(OUTPUT_SIZE,),
    ]
    sizes = [int(np.prod(s)) for s in shapes]
    offs  = [0] + list(np.cumsum(sizes))
    w1 = flat_w[offs[0]:offs[1]].reshape(shapes[0])
    b1 = flat_w[offs[1]:offs[2]]
    w2 = flat_w[offs[2]:offs[3]].reshape(shapes[2])
    b2 = flat_w[offs[3]:offs[4]]
    w3 = flat_w[offs[4]:offs[5]].reshape(shapes[4])
    b3 = flat_w[offs[5]:offs[6]]
    h1 = np.maximum(0.0, state @ w1 + b1)
    h2 = np.maximum(0.0, h1   @ w2 + b2)
    return 1.0 / (1.0 + np.exp(-(h2 @ w3 + b3)))


# ── Entry points ──────────────────────────────────────────────────────────────

def play_human():
    """Human-controlled game at 60 fps."""
    game  = IcyTower(render=True, fps=60)
    state = game.reset()
    while True:
        left, right, jump, quit_ = game.poll_events()
        if quit_:
            break
        state, _, done = game.step(left, right, jump)
        game.draw()
        game.tick()
        if done:
            state = game.reset()
    game.close()


def play_ai(weights_path: str = 'best_weights.json'):
    """Watch the trained AI agent play at 60 fps."""
    import json, os
    if not os.path.exists(weights_path):
        print(f'No weights at {weights_path} — run train.py first.')
        return

    import os as _os
    if 'KERAS_BACKEND' not in _os.environ:
        _os.environ['KERAS_BACKEND'] = 'jax'
    from neural_net import build_model, set_flat_weights, get_flat_weights

    model = build_model()
    with open(weights_path) as f:
        data = json.load(f)
    ws = [np.array(w, dtype=np.float32) for w in data['weights']]
    model.set_weights(ws)
    flat_w = get_flat_weights(model)

    game  = IcyTower(render=True, fps=60)
    state = game.reset()
    while True:
        _, _, _, quit_ = game.poll_events()
        if quit_:
            break
        out   = _nn_forward(flat_w, state)
        left  = bool(out[0] > 0.5)
        right = bool(out[1] > 0.5)
        jump  = bool(out[2] > 0.5)
        state, _, done = game.step(left, right, jump)
        game.draw()
        game.tick()
        if done:
            print(f'Episode end — floor {game.highestFloor}  scroll {game.totalScrolled:.0f}')
            state = game.reset()
    game.close()


if __name__ == '__main__':
    if '--ai' in sys.argv:
        play_ai()
    else:
        play_human()
