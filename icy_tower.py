"""
icy_tower.py — Python port of game.js.

One file, two modes:
  • render=True  → pygame window with full sprites, playable by human or AI
  • render=False → headless, used by training pipeline (no pygame overhead)

Standalone (human):  python icy_tower.py
AI watch mode:       python icy_tower.py --ai
Training:            from icy_tower import IcyTower; g = IcyTower()

Physics and constants are line-for-line copies of game.js — zero sim gap.
Sprites, platform sheet, and HUD match the JS game exactly.
"""

import os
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
PLAYER_SPEED = 5

PLAYER_W   = 22
PLAYER_H   = 30
PLATFORM_H = 14

STANDARD_WIDTH = round(LW * 0.27)   # 108
NARROW_WIDTH   = round(LW * 0.12)   #  48
VERTICAL_GAP   = 90

NUM_PLATFORMS = 10
NUM_NEARBY    = 3
MAX_FRAMES    = 3600

# ── Platform templates — 10 fixed layouts × 10 floors each ───────────────────
# Each entry: (x_norm, is_narrow)
# x_norm: fractional position within playable span [0, 1]
# actual x = 4 + x_norm * (LW - 8 - platform_width)
PLATFORM_TEMPLATES = [
    # 0 – easiest: wide, clustered center
    [(0.35,False),(0.50,False),(0.25,False),(0.60,False),(0.42,False),
     (0.32,False),(0.55,False),(0.22,False),(0.62,False),(0.45,False)],
    # 1 – easy: wide, gentle left/right alternation
    [(0.15,False),(0.65,False),(0.20,False),(0.60,False),(0.18,False),
     (0.68,False),(0.22,False),(0.58,False),(0.16,False),(0.64,False)],
    # 2 – easy-medium: wide, staircase right
    [(0.55,False),(0.40,False),(0.62,False),(0.30,False),(0.58,False),
     (0.38,False),(0.65,False),(0.28,False),(0.60,False),(0.42,False)],
    # 3 – medium: wide, larger swings
    [(0.10,False),(0.72,False),(0.15,False),(0.68,False),(0.12,False),
     (0.75,False),(0.08,False),(0.70,False),(0.14,False),(0.66,False)],
    # 4 – medium: mixed wide/narrow, center
    [(0.38,False),(0.52,True),(0.28,False),(0.60,True),(0.42,False),
     (0.30,True),(0.55,False),(0.24,True),(0.58,False),(0.35,True)],
    # 5 – medium-hard: all narrow, center cluster
    [(0.35,True),(0.50,True),(0.25,True),(0.62,True),(0.40,True),
     (0.28,True),(0.55,True),(0.20,True),(0.65,True),(0.38,True)],
    # 6 – medium-hard: narrow, left-leaning
    [(0.12,True),(0.55,True),(0.08,True),(0.60,True),(0.15,True),
     (0.50,True),(0.10,True),(0.58,True),(0.14,True),(0.52,True)],
    # 7 – hard: narrow, wide swings
    [(0.10,True),(0.70,True),(0.08,True),(0.72,True),(0.12,True),
     (0.68,True),(0.06,True),(0.74,True),(0.10,True),(0.66,True)],
    # 8 – hard: narrow, zigzag extremes
    [(0.15,True),(0.68,True),(0.05,True),(0.78,True),(0.18,True),
     (0.65,True),(0.08,True),(0.75,True),(0.12,True),(0.70,True)],
    # 9 – hardest: narrow, far extremes
    [(0.05,True),(0.80,True),(0.08,True),(0.75,True),(0.04,True),
     (0.82,True),(0.06,True),(0.78,True),(0.05,True),(0.76,True)],
]

_ASSET_DIR = os.path.join(os.path.dirname(__file__), 'assets', 'photos')

# ── Sprite data — mirrors game.js constants exactly ───────────────────────────

# PLATFORM_SPRITES: [source_y, source_h, render_h] per tier (floor//10, capped at 9)
PLATFORM_SPRITES = [
    (0,   18, 12),   # tier 0: floors  1-10
    (0,   38, 20),   # tier 1: floors 11-20
    (112, 10, 10),   # tier 2: floors 21-30
    (48,   7,  7),   # tier 3: floors 31-40
    (64,  12, 12),   # tier 4: floors 41-50
    (80,  11, 11),   # tier 5: floors 51-60
    (96,  11, 11),   # tier 6: floors 61-70
    (128, 13, 13),   # tier 7: floors 71-80
    (144,  7,  7),   # tier 8: floors 81-90
    (160,  9,  9),   # tier 9: floors 91+
]

# HAROLD_FRAMES: (source_y, source_h) per frame index (sheet width = 28px)
HAROLD_FRAMES = [
    (5,   31),  # 0  idle
    (41,  30),  # 1  walk-a
    (77,  31),  # 2  walk-b
    (113, 30),  # 3  walk-c
    (147, 31),  # 4  jump-up
    (185, 31),  # 5  walk-d
    (221, 30),  # 6
    (257, 31),  # 7
    (293, 30),  # 8  fall
    (327, 31),  # 9
    (361, 35),  # 10
    (402, 30),  # 11
    (437, 31),  # 12
    (474, 30),  # 13
    (509, 31),  # 14
    (545, 31),  # 15 run-a
    (581, 31),  # 16 run-b
    (617, 31),  # 17 run-c
    (653, 31),  # 18 run-d
    (689, 31),  # 19 wall-touch
]


def _get_platform_type(floor_number: int) -> int:
    return min(floor_number // 10, len(PLATFORM_SPRITES) - 1)


class IcyTower:
    """
    Icy Tower game — physics port of game.js.

    API:
        state = game.reset()
        state, reward, done = game.step(left, right, jump)
        game.draw()   # no-op when render=False
    """

    def __init__(self, render: bool = False, fps: int = 60):
        self._render = render
        self._fps    = fps
        self._pg     = None
        self._screen = None
        self._clock  = None
        # sprites loaded lazily
        self._img_bg        = None
        self._img_platforms = None
        self._img_harold    = None
        self._font_num      = None
        self._font_label    = None
        self._plat_cache: dict = {}   # (width, tier) → scaled surface
        self._harold_cache: dict = {}  # (frame_idx, facing) → scaled surface

        if render:
            import pygame as _pg
            self._pg = _pg
            _pg.init()
            self._screen = _pg.display.set_mode((LW, LH))
            _pg.display.set_caption('Icy Tower — Python')
            self._clock  = _pg.time.Clock()
            self._load_assets()

    # ── Asset loading ─────────────────────────────────────────────────────────

    def _load_assets(self):
        pg = self._pg

        def _load(name):
            path = os.path.join(_ASSET_DIR, name)
            try:
                return pg.image.load(path).convert_alpha()
            except Exception:
                return None

        self._img_bg        = _load('bg_play_brick.png')
        self._img_platforms = _load('platforms.png')
        self._img_harold    = _load('harold.png')

        # Fonts — Bangers-style: try Impact, fall back to bold default
        for name in ('impact', 'arial', None):
            try:
                self._font_num   = pg.font.SysFont(name, 36, bold=True)
                self._font_label = pg.font.SysFont(name, 16, bold=True)
                break
            except Exception:
                pass

    # ── Sprite helpers ────────────────────────────────────────────────────────

    def _get_platform_surf(self, width: int, floor_number: int):
        tier = _get_platform_type(floor_number)
        key  = (width, tier)
        if key not in self._plat_cache:
            sy, sh, rh = PLATFORM_SPRITES[tier]
            if self._img_platforms:
                src  = self._img_platforms.subsurface((0, sy, 48, sh))
                surf = self._pg.transform.scale(src, (width, rh))
            else:
                surf = self._pg.Surface((width, rh))
                surf.fill((90, 175, 255))
            self._plat_cache[key] = surf
        return self._plat_cache[key]

    def _get_harold_surf(self, frame_idx: int, facing: int):
        key = (frame_idx, facing)
        if key not in self._harold_cache:
            sy, sh = HAROLD_FRAMES[frame_idx]
            if self._img_harold:
                src  = self._img_harold.subsurface((0, sy, 28, sh))
                surf = self._pg.transform.scale(src, (PLAYER_W, PLAYER_H))
            else:
                surf = self._pg.Surface((PLAYER_W, PLAYER_H), self._pg.SRCALPHA)
                surf.fill((255, 200, 50))
            # JS: sprites face LEFT — flip horizontally when facing RIGHT (facing=1)
            if facing == 1:
                surf = self._pg.transform.flip(surf, True, False)
            self._harold_cache[key] = surf
        return self._harold_cache[key]

    # ── Template helpers ──────────────────────────────────────────────────────

    def _template_entry(self, floor_num: int):
        """Return (x_norm, is_narrow) for floor_num, or (None, False) if random."""
        if not self.template_sequence:
            return None, False
        block = (floor_num - 1) // 10
        tmpl_id = self.template_sequence[block % len(self.template_sequence)]
        entry_idx = (floor_num - 1) % 10
        return PLATFORM_TEMPLATES[tmpl_id][entry_idx]

    # ── Initialisation ────────────────────────────────────────────────────────

    def reset(self, seed=None, template_sequence=None):
        """
        template_sequence: list of template IDs (0-9). Platforms for floor N use
        template template_sequence[(N-1)//10 % len(template_sequence)].
        None = original random behavior.
        """
        if seed is not None:
            random.seed(seed)
        self.template_sequence = template_sequence

        self.x        = float(LW / 2 - PLAYER_W / 2)
        self.y        = float(GROUND_TOP - PLAYER_H)
        self.velX     = 0.0
        self.velY     = 0.0
        self.jumping  = False
        self.onGround = True
        self.touchingLeftWall  = False
        self.touchingRightWall = False
        self.wallJumpUsed      = False

        # Animation state (render-only, no physics effect)
        self.facing    = -1   # -1=left, 1=right  (JS default is 1 but sprites face left)
        self.animFrame = 0
        self.stepTimer = 0

        self.groundY       = float(GROUND_TOP)
        self.totalScrolled = 0.0
        self.frame         = 0
        self.done          = False
        self.floorCounter  = 10
        self.highestFloor  = 0
        self.minY          = float(GROUND_TOP - PLAYER_H)  # tracks highest point reached
        self.score         = 0
        self.combo         = 0
        self.bestCombo     = 0
        self.lastLandedWorldHeight = 22.0

        self.platforms = []
        for i in range(NUM_PLATFORMS):
            floor_num = i + 1
            x_norm, is_narrow = self._template_entry(floor_num)
            pw = float(NARROW_WIDTH if is_narrow else STANDARD_WIDTH)
            px = float(4 + x_norm * (LW - 8 - pw)) if x_norm is not None else float(4 + random.random() * (LW - 8 - pw))
            self.platforms.append({
                'x':           px,
                'y':           float(LH - VERTICAL_GAP * (i + 1)),
                'width':       pw,
                'height':      float(PLATFORM_H),
                'floorNumber': floor_num,
                'standTimer':  0,
                'falling':     False,
                'fallVelY':    0.0,
            })

        return self._state()

    # ── Platform recycling — mirrors recyclePlatform() ────────────────────────

    def _recycle(self, p: dict):
        others_min = min((q['y'] for q in self.platforms if q is not p), default=0.0)
        top_y      = min(0.0, others_min)
        p['y']     = top_y - VERTICAL_GAP

        self.floorCounter   += 1
        p['floorNumber']     = self.floorCounter

        x_norm, is_narrow = self._template_entry(p['floorNumber'])
        if x_norm is not None:
            pw = float(NARROW_WIDTH if is_narrow else STANDARD_WIDTH)
            px = float(4 + x_norm * (LW - 8 - pw))
        else:
            narrow_chance = min(0.7, max(0.0, (p['floorNumber'] - 15) * 0.02))
            pw = float(NARROW_WIDTH if random.random() < narrow_chance else STANDARD_WIDTH)
            px = float(4 + random.random() * (LW - 8 - pw))
        p['width']    = pw
        p['x']        = px
        p['standTimer'] = 0
        p['falling']  = False
        p['fallVelY'] = 0.0

    # ── Physics step — mirrors updateGame() ──────────────────────────────────

    def step(self, left: bool, right: bool, jump: bool):
        if self.done:
            return self._state(), self.totalScrolled, True

        wasOnGround            = self.onGround
        wasOnLeftWall          = self.touchingLeftWall
        wasOnRightWall         = self.touchingRightWall
        self.onGround          = False
        self.touchingLeftWall  = False
        self.touchingRightWall = False

        # Inputs + facing (mirrors JS lines 1819-1821)
        if right and self.velX < PLAYER_SPEED:
            self.velX  += 1.0
            self.facing = 1
        if left and self.velX > -PLAYER_SPEED:
            self.velX  -= 1.0
            self.facing = -1
        if jump and not self.jumping:
            # Normal ground jump — matches JS _doJump() first branch
            self.jumping = True
            self.velY    = baseJump - abs(self.velX)
        elif jump and (wasOnLeftWall or wasOnRightWall) and not self.wallJumpUsed:
            # Wall jump — uses previous-frame wall state, mirrors JS _doJump() else-if branch
            self.velY = baseJump
            if wasOnLeftWall:
                self.velX   = float(PLAYER_SPEED)
                self.facing = 1
            else:
                self.velX   = float(-PLAYER_SPEED)
                self.facing = -1
            self.wallJumpUsed = True

        # Physics
        self.velX *= friction
        self.velY += gravity
        self.x    += self.velX
        self.y    += self.velY

        # Walk animation (mirrors JS lines 1882-1892)
        if not self.jumping and abs(self.velX) > 0.5:
            self.stepTimer += 1
            threshold = 3 if abs(self.velX) > 3 else 5
            if self.stepTimer >= threshold:
                self.animFrame = (self.animFrame + 1) % 4
                self.stepTimer = 0
        else:
            self.animFrame = 0
            self.stepTimer = 0

        # Scroll
        if self.y < LH / 4:
            scroll              = abs(self.velY)
            speed_multiplier    = 4 if scroll >= 9 else 3 if scroll >= 6 else 2 if scroll >= 3 else 1
            self.y             += scroll
            self.totalScrolled += scroll
            self.groundY       += scroll
            self.score         += int(np.ceil(scroll * speed_multiplier))
            for p in self.platforms:
                p['y'] += scroll
                if p['y'] > LH + 20:
                    self._recycle(p)

        # Fall
        if self.y > LH + PLAYER_H:
            self.done = True
            return self._state(), self.totalScrolled, True

        # Walls
        if self.x >= LW - WALL_WIDTH - PLAYER_W:
            self.x                 = float(LW - WALL_WIDTH - PLAYER_W)
            self.touchingRightWall = True
            self.velX             *= -0.2
        elif self.x <= WALL_WIDTH:
            self.x                = float(WALL_WIDTH)
            self.touchingLeftWall = True
            self.velX            *= -0.2

        # Ground
        if self.groundY <= LH and self.y >= self.groundY - PLAYER_H:
            self.y            = self.groundY - PLAYER_H
            self.jumping      = False
            self.velY         = 0.0
            self.onGround     = True
            self.wallJumpUsed = False
            if not wasOnGround and self.combo > 0:
                self.combo = 0
                self.lastLandedWorldHeight = 22.0

        # Platforms
        for p in self.platforms:
            if p['falling']:
                p['fallVelY'] += 0.5
                p['y']        += p['fallVelY']
                if p['y'] > LH + 20:
                    self._recycle(p)
                continue

            player_on_this = (
                self.x            <  p['x'] + p['width']      and
                self.x + PLAYER_W >  p['x']                   and
                self.y + PLAYER_H >  p['y']                   and
                self.y + PLAYER_H <  p['y'] + p['height'] + 2 and
                self.velY         >= 0
            )

            if player_on_this:
                self.jumping      = False
                self.velY         = 0.0
                self.y            = p['y'] - PLAYER_H
                self.onGround     = True
                self.wallJumpUsed = False
                if not wasOnGround:
                    world_h = self.totalScrolled + LH - p['y']
                    if world_h > self.lastLandedWorldHeight + 20:
                        self.combo += 1
                        if self.combo > self.bestCombo:
                            self.bestCombo = self.combo
                        self.score += self.combo * 15
                        self.lastLandedWorldHeight = world_h
                    else:
                        self.combo = 0
                        self.lastLandedWorldHeight = world_h
                if p['floorNumber'] > self.highestFloor:
                    self.highestFloor = p['floorNumber']
                p['standTimer'] += 1
                if p['standTimer'] >= 240:
                    p['falling'] = True
                    p['fallVelY'] = 0.0
            else:
                p['standTimer'] = 0

        if self.y < self.minY:
            self.minY = self.y

        self.frame += 1
        if self.frame >= MAX_FRAMES:
            self.done = True

        return self._state(), self.totalScrolled, self.done

    # ── State vector — mirrors aiGameState() ─────────────────────────────────

    def _state(self) -> np.ndarray:
        px_n = (self.x - WALL_WIDTH) / PLAY_WIDTH
        # Height from ground: 0.0 at ground, increases as player climbs
        py_n = float(np.clip((GROUND_TOP - self.y) / GROUND_TOP, 0.0, 1.0))
        vx_n = float(np.clip(self.velX / PLAYER_SPEED, -1.0, 1.0))
        vy_n = float(np.clip(self.velY / 20.0,         -1.0, 1.0))
        on_g = 1.0 if self.onGround else 0.0

        cx = self.x + PLAYER_W / 2
        # Platforms above player first (reachable), then nearest overall as fallback
        above = sorted([p for p in self.platforms if p['y'] < self.y],
                       key=lambda p: self.y - p['y'])
        below = sorted([p for p in self.platforms if p['y'] >= self.y],
                       key=lambda p: p['y'] - self.y)
        sorted_p = above + below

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

    # ── Rendering — matches game.js visuals ──────────────────────────────────

    def draw(self):
        """Draw one frame to the pygame window. No-op when render=False."""
        if not self._render:
            return
        pg     = self._pg
        screen = self._screen

        # 1. Tiled brick background (mirrors drawBackground())
        if self._img_bg:
            tw = self._img_bg.get_width()
            th = self._img_bg.get_height()
            for r in range(0, LH, th):
                for c in range(0, LW, tw):
                    screen.blit(self._img_bg, (c, r))
        else:
            screen.fill((26, 26, 46))

        # 2. Ground (dark green strip below groundY)
        gy = int(self.groundY)
        if gy < LH:
            pg.draw.rect(screen, (20, 60, 20), (0, gy, LW, LH - gy))
            pg.draw.rect(screen, (55, 170, 68), (0, gy, LW, 4))   # green cap

        # 3. Platforms (mirrors drawPlatform() — sprite sheet lookup)
        for p in self.platforms:
            py_ = int(p['y'])
            px_ = int(p['x'])
            pw_ = int(p['width'])
            if py_ > LH + 20 or py_ + 40 < -5:
                continue
            sy, sh, rh = PLATFORM_SPRITES[_get_platform_type(p['floorNumber'])]
            surf = self._get_platform_surf(pw_, p['floorNumber'])
            screen.blit(surf, (px_, py_))

        # 4. Player — Harold sprite (mirrors drawPlayer())
        frame_idx = self._harold_frame_idx()
        harold    = self._get_harold_surf(frame_idx, self.facing)
        # Ground shadow (ellipse)
        shadow_x = int(self.x + PLAYER_W / 2)
        shadow_y = int(self.y + PLAYER_H + 1)
        shadow   = pg.Surface((18, 6), pg.SRCALPHA)
        pg.draw.ellipse(shadow, (0, 0, 0, 60), (0, 0, 18, 6))
        screen.blit(shadow, (shadow_x - 9, shadow_y - 3))
        screen.blit(harold, (int(self.x), int(self.y)))

        # 5. HUD (mirrors drawHUD())
        self._draw_hud()

        pg.display.flip()

    def _harold_frame_idx(self) -> int:
        """Mirror JS frame selection logic from drawPlayer()."""
        if self.touchingLeftWall or self.touchingRightWall:
            return len(HAROLD_FRAMES) - 1          # wall-touch frame
        if self.jumping:
            return 4 if self.velY < 0 else 8       # jump-up / fall
        if abs(self.velX) > 3:
            return [15, 16, 17, 18][self.animFrame % 4]   # run
        if abs(self.velX) > 0.5:
            return [1, 2, 3, 5][self.animFrame % 4]       # walk
        return 0                                    # idle

    def _draw_hud(self):
        """Mirrors drawHUD() — floor top-left, score top-right, ice-blue style."""
        pg     = self._pg
        screen = self._screen

        # HUD background bar (same semi-transparent dark strip as JS)
        hud_surf = pg.Surface((LW, 58), pg.SRCALPHA)
        hud_surf.fill((0, 0, 18, 115))
        screen.blit(hud_surf, (0, 0))

        def draw_outlined_text(text, font, x, y, align='left',
                               fill=(68, 187, 255), outline=(0, 0, 0)):
            surf   = font.render(text, True, fill)
            o_surf = font.render(text, True, outline)
            if align == 'right':
                x -= surf.get_width()
            elif align == 'center':
                x -= surf.get_width() // 2
            for ox, oy in ((-2,0),(2,0),(0,-2),(0,2),(-1,-1),(1,-1),(-1,1),(1,1)):
                screen.blit(o_surf, (x + ox, y + oy))
            screen.blit(surf, (x, y))

        # Floor number — top-left
        draw_outlined_text(str(self.highestFloor), self._font_num,
                           WALL_WIDTH + 4, 4, align='left')
        draw_outlined_text('FLOOR', self._font_label,
                           WALL_WIDTH + 4, 40, align='left',
                           fill=(180, 210, 255))

        # Score — top-right
        draw_outlined_text(str(self.score), self._font_num,
                           LW - WALL_WIDTH - 4, 4, align='right')
        draw_outlined_text('SCORE', self._font_label,
                           LW - WALL_WIDTH - 4, 40, align='right',
                           fill=(180, 210, 255))

    def tick(self):
        if self._render and self._clock:
            self._clock.tick(self._fps)

    def poll_events(self):
        """Returns (left, right, jump, quit) from keyboard."""
        if not self._render:
            return False, False, False, False
        pg    = self._pg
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


# ── AI numpy forward pass ─────────────────────────────────────────────────────

def _nn_forward(flat_w: np.ndarray, state: np.ndarray) -> np.ndarray:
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
    import json
    if not os.path.exists(weights_path):
        print(f'No weights at {weights_path} — run train.py first.')
        return

    if 'KERAS_BACKEND' not in os.environ:
        os.environ['KERAS_BACKEND'] = 'jax'
    from neural_net import build_model, get_flat_weights

    model = build_model()
    with open(weights_path) as f:
        data = json.load(f)
    model.set_weights([np.array(w, dtype=np.float32) for w in data['weights']])
    flat_w = get_flat_weights(model)

    game  = IcyTower(render=True, fps=60)
    state = game.reset()
    while True:
        _, _, _, quit_ = game.poll_events()
        if quit_:
            break
        out   = _nn_forward(flat_w, state)
        state, _, done = game.step(
            bool(out[0] > 0.5),
            bool(out[1] > 0.5),
            bool(out[2] > 0.5),
        )
        game.draw()
        game.tick()
        if done:
            print(f'Episode — floor {game.highestFloor}  scroll {game.totalScrolled:.0f}')
            state = game.reset()
    game.close()


if __name__ == '__main__':
    if '--ai' in sys.argv:
        play_ai()
    else:
        play_human()
