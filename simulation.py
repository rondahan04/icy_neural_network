import numpy as np
import random

# ── Constants mirrored exactly from game.js ───────────────────────────────────
LW = 400
LH = 600
WALL_WIDTH = 38
GRAVITY = 0.5
FRICTION = 0.8
BASE_JUMP = -10
PLAYER_SPEED = 5
PLAYER_W = 22
PLAYER_H = 30
STANDARD_WIDTH = round(LW * 0.27)  # 108
NARROW_WIDTH = round(LW * 0.12)    # 48
VERTICAL_GAP = 90
GROUND_TOP = LH - 22               # 578
PLAY_WIDTH = LW - WALL_WIDTH * 2   # 324
PLATFORM_H = 14                    # matches game.js p.height

NUM_PLATFORMS = 10                 # game.js spawns 10, not 7
NUM_NEARBY = 3   # platforms fed to the NN as inputs

# 10 seconds max per agent; enough to show learning but not too slow in gen 1
MAX_FRAMES = 10 * 60  # 600 frames


class IcyTowerSim:
    """
    Deterministic physics simulation of Icy Tower.
    Mirrors game.js updateGame() exactly: gravity, friction, momentum-jump,
    AABB platform collision (top-only), world scroll at y < LH/4.
    Enemies, springs, coins stripped — pure climbing.
    """

    def reset(self, seed: int | None = None):
        if seed is not None:
            random.seed(seed)
        self.px = float(LW / 2 - PLAYER_W / 2)
        self.py = float(GROUND_TOP - PLAYER_H)
        self.vx = 0.0
        self.vy = 0.0
        self.jumping = False
        self.on_ground = True
        self.touch_left = False
        self.touch_right = False
        self.wall_jump_used = False
        self.total_scrolled = 0.0
        self.ground_y = float(GROUND_TOP)
        self.frame = 0
        self.floor_counter = 0
        self.highest_floor = 0
        self.done = False

        pw = STANDARD_WIDTH
        self.platforms = []
        for i in range(NUM_PLATFORMS):
            x = float(4 + random.random() * (LW - 8 - pw))
            y = float(LH - VERTICAL_GAP * (i + 1))
            self.platforms.append({'x': x, 'y': y, 'width': float(pw),
                                   'height': float(PLATFORM_H), 'floor': i + 1})

        return self._state()

    def _recycle(self, p: dict):
        top_y = min(q['y'] for q in self.platforms if q is not p)
        p['y'] = top_y - VERTICAL_GAP
        self.floor_counter += 1
        p['floor'] = self.floor_counter
        narrow_p = min(0.7, max(0.0, (p['floor'] - 15) * 0.02))
        pw = float(NARROW_WIDTH if random.random() < narrow_p else STANDARD_WIDTH)
        p['width'] = pw
        p['x'] = float(4 + random.random() * (LW - 8 - pw))

    def _state(self) -> np.ndarray:
        # Player (normalized)
        px_n = (self.px - WALL_WIDTH) / PLAY_WIDTH
        py_n = self.py / LH
        vx_n = float(np.clip(self.vx / PLAYER_SPEED, -1, 1))
        vy_n = float(np.clip(self.vy / 20.0, -1, 1))
        on_g = 1.0 if self.on_ground else 0.0

        # 3 nearest platforms (by absolute y distance to player)
        sorted_p = sorted(self.platforms, key=lambda p: abs(p['y'] - self.py))
        feats = []
        cx = self.px + PLAYER_W / 2
        for i in range(NUM_NEARBY):
            if i < len(sorted_p):
                p = sorted_p[i]
                dx = float(np.clip((p['x'] + p['width'] / 2 - cx) / LW, -1, 1))
                dy = float(np.clip((p['y'] - self.py) / LH, -1, 1))
                dw = p['width'] / LW
                feats.extend([dx, dy, dw])
            else:
                feats.extend([0.0, 0.0, 0.0])

        return np.array([px_n, py_n, vx_n, vy_n, on_g] + feats, dtype=np.float32)

    def step(self, left: bool, right: bool, jump: bool):
        if self.done:
            return self._state(), self.total_scrolled, True

        was_on_ground = self.on_ground
        self.on_ground = False
        self.touch_left = False
        self.touch_right = False

        # Horizontal input (same as game.js key handling)
        if right and self.vx < PLAYER_SPEED:
            self.vx += 1.0
        if left and self.vx > -PLAYER_SPEED:
            self.vx -= 1.0

        # Momentum-based jump: velY = baseJump - abs(velX)
        if jump and not self.jumping:
            self.vy = BASE_JUMP - abs(self.vx)
            self.jumping = True

        # Physics
        self.vx *= FRICTION
        self.vy += GRAVITY
        self.px += self.vx
        self.py += self.vy

        # World scroll when player reaches top quarter
        if self.py < LH / 4:
            scroll = abs(self.vy)
            self.py += scroll
            self.total_scrolled += scroll
            self.ground_y += scroll
            for p in self.platforms:
                p['y'] += scroll
                if p['y'] > LH + 20:
                    self._recycle(p)

        # Fell below screen → episode over
        if self.py > LH + PLAYER_H:
            self.done = True
            return self._state(), self.total_scrolled, True

        # Wall collision (velX *= -0.2 mirrors the JS wall bounce)
        if self.px >= LW - WALL_WIDTH - PLAYER_W:
            self.px = float(LW - WALL_WIDTH - PLAYER_W)
            self.touch_right = True
            self.vx *= -0.2
        elif self.px <= WALL_WIDTH:
            self.px = float(WALL_WIDTH)
            self.touch_left = True
            self.vx *= -0.2

        # Ground collision
        if self.ground_y <= LH and self.py >= self.ground_y - PLAYER_H:
            self.py = self.ground_y - PLAYER_H
            self.vy = 0.0
            self.jumping = False
            self.on_ground = True
            self.wall_jump_used = False

        # Platform AABB collision (top-only, player must be falling: vy >= 0)
        for p in self.platforms:
            bot = self.py + PLAYER_H
            plat_top = p['y']
            if (self.px + PLAYER_W > p['x'] and
                    self.px < p['x'] + p['width'] and
                    bot > plat_top and
                    bot < plat_top + p['height'] + 2 and
                    self.vy >= 0):
                self.py = plat_top - PLAYER_H
                self.vy = 0.0
                self.jumping = False
                self.on_ground = True
                self.wall_jump_used = False
                if p['floor'] > self.highest_floor:
                    self.highest_floor = p['floor']

        self.frame += 1
        if self.frame >= MAX_FRAMES:
            self.done = True

        return self._state(), self.total_scrolled, self.done
