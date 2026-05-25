"""
simulation.py — Faithful Python port of game.js.

updateGame(), recyclePlatform(), and aiGameState() are translated
line-for-line from the JS source. Variable names, formulas, and
order-of-operations are kept identical so there is zero sim-to-real gap.

Do NOT optimise this file without verifying against game.js first.
"""

import numpy as np
import random

# ── Constants — exact copy from game.js ──────────────────────────────────────
LW           = 400
LH           = 600
WALL_WIDTH   = 38
PLAY_WIDTH   = LW - WALL_WIDTH * 2   # 324  (kept for state normalisation)
GROUND_TOP   = LH - 22               # 578

gravity      = 0.5
friction     = 0.8
baseJump     = -10
PLAYER_SPEED = 5      # == player.speed

PLAYER_W  = 22        # == player.width
PLAYER_H  = 30        # == player.height
PLATFORM_H = 14       # == platform.height (fixed in JS)

STANDARD_WIDTH = round(LW * 0.27)   # 108
NARROW_WIDTH   = round(LW * 0.12)   #  48
VERTICAL_GAP   = 90

NUM_PLATFORMS = 10    # game.js spawns 10 initial platforms
NUM_NEARBY    = 3     # platforms fed to NN (matches aiGameState)
MAX_FRAMES    = 600   # 10 s at 60 fps


class IcyTowerSim:
    """
    Python port of game.js.

    Physics order per step (mirrors updateGame):
      1. save wasOnGround, reset flags
      2. apply AI inputs (velX, jump)
      3. friction → gravity → position
      4. scroll  (if y < LH/4)
      5. fall check
      6. wall collision
      7. ground collision
      8. platform collision
    """

    # ── Initialisation ────────────────────────────────────────────────────────

    def reset(self, seed=None):
        if seed is not None:
            random.seed(seed)

        # Player state — mirrors the player object literal in game.js
        self.x        = float(LW / 2 - PLAYER_W / 2)   # 189
        self.y        = float(GROUND_TOP - PLAYER_H)    # 548
        self.velX     = 0.0
        self.velY     = 0.0
        self.jumping  = False
        self.onGround = True
        self.touchingLeftWall  = False
        self.touchingRightWall = False
        self.wallJumpUsed      = False

        # World state
        self.groundY       = float(GROUND_TOP)
        self.totalScrolled = 0.0
        self.frame         = 0
        self.done          = False

        # floorCounter starts at 10 — same as `let floorCounter = 10` in game.js
        self.floorCounter  = 10
        self.highestFloor  = 0

        # Platforms — mirrors game.js initialisation loop (i = 0..9)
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

    # ── Platform recycling — mirrors recyclePlatform() in game.js ─────────────

    def _recycle(self, p):
        # JS: platforms.reduce((min, other) => other !== p ? Math.min(min, other.y) : min, 0)
        # Equivalent: min(0, min_y_of_all_others)
        others_min = min((q['y'] for q in self.platforms if q is not p), default=0.0)
        top_y = min(0.0, others_min)
        p['y'] = top_y - VERTICAL_GAP

        self.floorCounter  += 1
        p['floorNumber']    = self.floorCounter

        narrow_chance = min(0.7, max(0.0, (p['floorNumber'] - 15) * 0.02))
        pw = float(NARROW_WIDTH if random.random() < narrow_chance else STANDARD_WIDTH)
        p['width']    = pw
        p['x']        = float(4 + random.random() * (LW - 8 - pw))
        p['falling']  = False
        p['fallVelY'] = 0.0

    # ── Main step — mirrors updateGame() ─────────────────────────────────────

    def step(self, left: bool, right: bool, jump: bool):
        if self.done:
            return self._state(), self.totalScrolled, True

        # 1. Save wasOnGround, reset per-frame flags (JS lines 1811-1814)
        wasOnGround = self.onGround
        self.onGround          = False
        self.touchingLeftWall  = False
        self.touchingRightWall = False

        # 2. AI inputs (JS lines 1819-1821)
        if right and self.velX < PLAYER_SPEED:
            self.velX += 1.0
        if left and self.velX > -PLAYER_SPEED:
            self.velX -= 1.0
        if jump and not self.jumping:
            # _doJump() normal-jump branch (JS lines 920-923)
            self.jumping = True
            self.velY    = baseJump - abs(self.velX)

        # 3. Physics (JS lines 1852-1855)
        self.velX *= friction
        self.velY += gravity
        self.x    += self.velX
        self.y    += self.velY

        # 4. Screen scroll (JS lines 1895-1921)
        if self.y < LH / 4:
            scroll = abs(self.velY)
            self.y            += scroll
            self.totalScrolled += scroll
            self.groundY       += scroll
            for p in self.platforms:
                p['y'] += scroll
                if p['y'] > LH + 20:
                    self._recycle(p)

        # 5. Fell off screen → episode over (JS line 1925)
        if self.y > LH + PLAYER_H:
            self.done = True
            return self._state(), self.totalScrolled, True

        # 6. Wall collision (JS lines 1932-1948)
        if self.x >= LW - WALL_WIDTH - PLAYER_W:
            self.x = float(LW - WALL_WIDTH - PLAYER_W)
            self.touchingRightWall = True
            self.velX *= -0.2
        elif self.x <= WALL_WIDTH:
            self.x = float(WALL_WIDTH)
            self.touchingLeftWall = True
            self.velX *= -0.2

        # 7. Ground collision (JS lines 1956-1963)
        if self.groundY <= LH and self.y >= self.groundY - PLAYER_H:
            self.y        = self.groundY - PLAYER_H
            self.jumping  = False
            self.velY     = 0.0
            self.onGround = True
            self.wallJumpUsed = False

        # 8. Platform collision (JS lines 1972-1997)
        for p in self.platforms:
            # Falling platforms advance and recycle (JS lines 1974-1981)
            if p['falling']:
                p['fallVelY'] += 0.5
                p['y']        += p['fallVelY']
                if p['y'] > LH + 20:
                    self._recycle(p)
                continue

            # Collision check (JS lines 1983-1988)
            player_on_this = (
                self.x              <  p['x'] + p['width'] and
                self.x + PLAYER_W   >  p['x']              and
                self.y + PLAYER_H   >  p['y']              and
                self.y + PLAYER_H   <  p['y'] + p['height'] + 2 and
                self.velY           >= 0
            )

            if player_on_this:
                self.jumping  = False
                self.velY     = 0.0
                self.y        = p['y'] - PLAYER_H
                self.onGround = True
                self.wallJumpUsed = False
                if p['floorNumber'] > self.highestFloor:
                    self.highestFloor = p['floorNumber']

        self.frame += 1
        if self.frame >= MAX_FRAMES:
            self.done = True

        # State reflects end-of-frame onGround — matches wasOnGround on next call
        return self._state(), self.totalScrolled, self.done

    # ── State vector — mirrors aiGameState() in game.js ──────────────────────

    def _state(self) -> np.ndarray:
        px_n = (self.x - WALL_WIDTH) / PLAY_WIDTH
        py_n = self.y / LH
        vx_n = float(np.clip(self.velX / PLAYER_SPEED, -1.0, 1.0))
        vy_n = float(np.clip(self.velY / 20.0,         -1.0, 1.0))
        on_g = 1.0 if self.onGround else 0.0

        cx = self.x + PLAYER_W / 2
        sorted_p = sorted(self.platforms, key=lambda p: abs(p['y'] - self.y))

        feats = []
        for i in range(NUM_NEARBY):
            if i < len(sorted_p):
                p  = sorted_p[i]
                dx = float(np.clip((p['x'] + p['width'] / 2 - cx) / LW, -1.0, 1.0))
                dy = float(np.clip((p['y'] - self.y)              / LH, -1.0, 1.0))
                dw = p['width'] / LW
                feats.extend([dx, dy, dw])
            else:
                feats.extend([0.0, 0.0, 0.0])

        return np.array([px_n, py_n, vx_n, vy_n, on_g] + feats, dtype=np.float32)
