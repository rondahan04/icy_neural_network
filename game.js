const canvas = document.getElementById('gameCanvas');
const ctx = canvas.getContext('2d');

// Logical game resolution — all physics and drawing use these coordinates
const LW = 400;
const LH = 600;
// Full scale from logical (LW×LH) to physical canvas pixels
let _scaleX = 1;
let _scaleY = 1;

// ── Scale canvas backing store to physical pixels for crisp rendering ──────
function fitCanvas() {
    const dpr = Math.min(window.devicePixelRatio || 1, 3);
    const ratio = LW / LH;
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    let cssW = vh * ratio;
    let cssH = vh;
    if (cssW > vw) {
        cssW = vw;
        cssH = vw / ratio;
    }
    cssW = Math.round(cssW);
    cssH = Math.round(cssH);
    // Physical backing store = CSS display size × DPR → 1 canvas px per screen px
    canvas.width = cssW * dpr;
    canvas.height = cssH * dpr;
    canvas.style.width = cssW + 'px';
    canvas.style.height = cssH + 'px';
    // Scale = how many physical pixels per logical pixel (DPR + viewport scale combined)
    _scaleX = canvas.width / LW;
    _scaleY = canvas.height / LH;
}
window.addEventListener('resize', fitCanvas);
fitCanvas();

const TARGET_FPS = 60;
const FRAME_TIME = 1000 / TARGET_FPS;

const gravity = 0.5;
const friction = 0.8;
const baseJump = -10;
const GOD_MODE = false;
const DEV_START_COINS = 0;
const DEV_WIPE_SAVE = false;

// ── AI Mode ───────────────────────────────────────────────────────────────────
// Loads best_weights.json produced by train.py and runs the same NN forward pass
// to control the player instead of keyboard input.
let AI_MODE = false;
let _aiWeights = null;  // { w1, b1, w2, b2, w3, b3 } all as flat/2D arrays

function relu(x) { return x.map(v => Math.max(0, v)); }
function sigmoid(x) { return x.map(v => 1 / (1 + Math.exp(-v))); }

function matVec(mat, vec) {
    // mat: rows × cols 2-D array, vec: 1-D array (length = cols)
    // returns 1-D array of length rows
    return mat.map(row => row.reduce((s, w, j) => s + w * vec[j], 0));
}

function nnForward(state) {
    if (!_aiWeights) return [false, false, false];
    const { w1, b1, w2, b2, w3, b3 } = _aiWeights;
    let h = relu(matVec(w1, state).map((v, i) => v + b1[i]));
    h = relu(matVec(w2, h).map((v, i) => v + b2[i]));
    const out = sigmoid(matVec(w3, h).map((v, i) => v + b3[i]));
    return [out[0] > 0.5, out[1] > 0.5, out[2] > 0.5];
}

function aiGameState(onGround) {
    // Must mirror simulation.py _state() — same normalisation.
    // onGround must be passed as wasOnGround (before the frame reset) to match
    // sim behaviour where on_ground reflects end-of-previous-frame state.
    const LW_ = LW, LH_ = LH, WALL_W = WALL_WIDTH, PLAY_W = LW_ - 2 * WALL_W;
    const px_n = (player.x - WALL_W) / PLAY_W;
    const py_n = player.y / LH_;
    const vx_n = Math.max(-1, Math.min(1, player.velX / player.speed));
    const vy_n = Math.max(-1, Math.min(1, player.velY / 20));
    const on_g = onGround ? 1 : 0;
    const cx = player.x + player.width / 2;

    const sorted = [...platforms].sort((a, b) =>
        Math.abs(a.y - player.y) - Math.abs(b.y - player.y)
    );
    const feats = [];
    for (let i = 0; i < 3; i++) {
        if (i < sorted.length) {
            const p = sorted[i];
            feats.push(Math.max(-1, Math.min(1, (p.x + p.width / 2 - cx) / LW_)));
            feats.push(Math.max(-1, Math.min(1, (p.y - player.y) / LH_)));
            feats.push(p.width / LW_);
        } else {
            feats.push(0, 0, 0);
        }
    }
    return [px_n, py_n, vx_n, vy_n, on_g, ...feats];
}

async function loadAI() {
    try {
        const res = await fetch('best_weights.json');
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        // Keras dense layer weights order: [kernel(rows=in,cols=out), bias]
        // We need kernel transposed for matVec: w[out][in]
        const [k1, b1, k2, b2, k3, b3] = data.weights;
        // k1 shape: [14][16] → transpose to [16][14]
        const t = m => m[0].map((_, c) => m.map(row => row[c]));
        _aiWeights = { w1: t(k1), b1, w2: t(k2), b2, w3: t(k3), b3 };
        AI_MODE = true;
        const btn = document.getElementById('aiModeBtn');
        if (btn) { btn.textContent = '🤖 AI Mode ON'; btn.style.background = '#4caf50'; }
        console.log('AI mode loaded. Agent is now controlling the player.');
    } catch (e) {
        alert('Could not load best_weights.json — run train.py first.\n\n' + e.message);
    }
}
// ── End AI Mode ───────────────────────────────────────────────────────────────

// ── Camera / Hand Control ────────────────────────────────────────────
const CAM_DEADZONE = 0.15; // fraction of half-width treated as neutral zone
const CAM_LERP = 0.2; // EMA smoothing factor (0=frozen, 1=instant)
const CAM_SENSITIVITY = 1.5; // velocity multiplier outside deadzone
const CAM_JUMP_VEL = 0.045; // raw Y-velocity (normalised/frame) to fire jump
const CAM_JUMP_HGUARD = 0.03; // max horizontal raw velocity allowed alongside jump
const CAM_PINCH_DIST = 0.12; // normalised thumb-index distance to trigger pinch jump

let camMode = false;
let camHandX = LW / 2; // EMA-smoothed hand X in logical coords
let camHandY = LH / 2; // EMA-smoothed hand Y
let camRawX = LW / 2; // latest unsmoothed X (for debug + velocity)
let camRawY = LH / 2; // latest unsmoothed Y
let camJumpArmed = true; // velocity-jump latch
let camPinchArmed = true; // pinch-jump latch
let _camJumpPending = false; // consumed by updateGame next tick
let camLatestResults = null; // last MP frame, for debug overlay
let _mpCamera = null; // Camera instance ref

const WALL_WIDTH = 38;
const PLAY_WIDTH = LW - WALL_WIDTH * 2;

const ENEMY_SPAWN_CHANCE = 0.25; // 25% per platform
const ENEMY_FIRE_RATE = 120; // frames between shots (2 s at 60 fps)
const STAR_SPAWN_CHANCE = 0.03; // 3% chance of a star powerup per platform
const SPRING_SPAWN_CHANCE = 0.04; // 4% chance of a spring per platform

let totalScrolled = 0;
let score = 0;
let speedMultiplier = 1;
let multiplierDisplay = 0; // fade timer for multiplier badge
let nextCoinThreshold = 1000; // score milestone for next score-to-coin reward

// Combo state
let combo = 0;
let lastComboSoundKey = ''; // tracks which combo sound was last played so we don't repeat
let edgeSoundCooldown = 0; // frames until the wall-bounce sound can fire again (debounce)

// ── Ghost / Replay system ─────────────────────────────────────
let runData = []; // frame-by-frame recording of the current run
let loadedGhostData = null; // parsed replay JSON loaded from file
let ghostFrame = 0; // playback cursor into loadedGhostData.frames
let ghostAlpha = 0.65; // render alpha — fades to 0 when ghost data ends
let lastLandedWorldHeight = 22; // start at ground level
let comboBreakTimer = 0; // frames to show BREAK flash

const GROUND_TOP = LH - 22; // y of the top of the ground block
let groundY = GROUND_TOP; // scrolls down as the player ascends

let player = {
    x: LW / 2 - 11,
    y: GROUND_TOP - 30, // standing on the ground block
    width: 22,
    height: 30,
    speed: 5,
    velX: 0,
    velY: 0,
    jumping: false,
    onGround: true,
    facing: 1, // 1=right, -1=left
    animFrame: 0,
    stepTimer: 0,
    isInvincible: false,
    invincibilityTimer: 0, // counts down in frames (360 = 6 s at 60 fps)
    isSpinning: false,
    rotationAngle: 0,
    touchingLeftWall: false,
    touchingRightWall: false,
    wallJumpUsed: false
};

let projectiles = [];
let starTrailParticles = []; // [{x, y, alpha}] drawn behind player during invincibility
let updateTick = 0; // incremented each physics update
let gameOver = false;
let highestFloor = 0;
let bestCombo = 0;
let showLeaderboard = false;
let goSelected = 0; // keyboard-selected game-over button index
const GO_ORDER = ['playAgain', 'leaderboard', 'mainMenu', 'downloadReplay']; // tab order
const goButtons = {
    playAgain: null,
    leaderboard: null,
    mainMenu: null,
    downloadReplay: null,
    back: null,
    hovered: null,
    pressed: null
};

// ── Character selection ───────────────────────────────────────
let gamePhase = 'menu'; // 'menu' | 'select' | 'loadout' | 'playing' | 'shop'

// ── Loadout — which packs are active for the current / upcoming run ──
let activeSfxPack = false;
let activeBgPack = false;
let activePlatformPack = false;
let loadoutBtns = []; // hit-areas for loadout toggles + play/back buttons
let selectedCharacter = 'harold'; // 'harold' | 'disco' | 'jane' | 'frank' | 'wendy'
let selectHovered = null;
const selectButtons = { harold: null, disco: null, jane: null, frank: null, wendy: null };

// ── Shop state ────────────────────────────────────────────────
const shopBtns = []; // [{x,y,w,h,key}] for click testing
let shopHovered = null;

// ── Audio mute state ──────────────────────────────────────────
let soundMuted = false;
let musicMuted = false;
const menuMuteBtns = { sfx: null, music: null };

// ── Main menu state ───────────────────────────────────────────
let menuSelected = 0;
let menuHovered = -1;
const menuItems = ['START', 'START WITH CAMERA', 'LOAD GHOST', 'SHOP'];
const menuBtns = [];
let menuTickerX = 400; // scrolling ticker starting x

const ASSET_PHOTOS = 'assets/photos/';

// Character sprite images
const imgHarold = new Image();
imgHarold.src = `${ASSET_PHOTOS}harold.png`;
const imgHaroldSpin = new Image();
imgHaroldSpin.src = `${ASSET_PHOTOS}harold_spin.png`;
const imgDaveSpin = new Image();
imgDaveSpin.src = `${ASSET_PHOTOS}dave_spin.png`;
const imgDiscoDave = new Image();
imgDiscoDave.src = `${ASSET_PHOTOS}disco_dave.png`;
const imgJane = new Image();
imgJane.src = `${ASSET_PHOTOS}jane.png`;
const imgJaneSpin = new Image();
imgJaneSpin.src = `${ASSET_PHOTOS}jane_spin.png`;
const imgFrank = new Image();
imgFrank.src = `${ASSET_PHOTOS}frank.png`;
const imgFrankSpin = new Image();
imgFrankSpin.src = `${ASSET_PHOTOS}frank_spin.png`;
const imgWendy = new Image();
imgWendy.src = `${ASSET_PHOTOS}wendy.png`;
const imgWendySpin = new Image();
imgWendySpin.src = `${ASSET_PHOTOS}wendy_spin.png`;
const imgHaroldFace = new Image();
imgHaroldFace.src = `${ASSET_PHOTOS}harold_face.png`;
const imgBgBrick = new Image();
imgBgBrick.src = `${ASSET_PHOTOS}bg_play_brick.png`;
const imgPlatforms = new Image();
imgPlatforms.src = `${ASSET_PHOTOS}platforms.png`;
const imgBgBrickAlt = new Image();
imgBgBrickAlt.src = `${ASSET_PHOTOS}bg_play_brick_alt.png`;
const imgPlatformsAlt = new Image();
imgPlatformsAlt.src = `${ASSET_PHOTOS}platforms_alt.png`;
const imgMenuBricks = new Image();
imgMenuBricks.src = `${ASSET_PHOTOS}bricks_main_menu.png`;
// Pre-rendered full-size background (built once on image load).
// The brick image is NOT seamlessly tileable, so we scale-to-cover the
// full LW×LH canvas — one draw, no tile joints, no seams.
let menuBricksCanvas = null;
function buildMenuBricksCanvas() {
    if (!imgMenuBricks.naturalWidth) return;
    const oc = document.createElement('canvas');
    oc.width = LW;
    oc.height = LH;
    const o2d = oc.getContext('2d');
    // Scale-to-cover: use whichever axis needs the larger multiplier
    const s = Math.max(LW / imgMenuBricks.width, LH / imgMenuBricks.height);
    const dw = Math.ceil(imgMenuBricks.width * s);
    const dh = Math.ceil(imgMenuBricks.height * s);
    const dx = Math.round((LW - dw) / 2);
    const dy = Math.round((LH - dh) / 2);
    o2d.drawImage(imgMenuBricks, dx, dy, dw, dh);
    menuBricksCanvas = oc;
}
imgMenuBricks.onload = buildMenuBricksCanvas;
const imgStarPickup = new Image();
imgStarPickup.src = `${ASSET_PHOTOS}star_pickup.png`;
const imgLogoIcy = new Image();
imgLogoIcy.src = `${ASSET_PHOTOS}icy_tower_logo.png`;

// Draw a label string in the same graffiti style as the HUD digits.
function drawGraffitiLabel(text, x, y, align) {
    const fs = 13;
    ctx.save();
    ctx.font = `${fs}px Bangers, Impact, monospace`;
    ctx.textAlign = align || 'left';
    ctx.textBaseline = 'top';
    // Hard black drop shadow
    ctx.fillStyle = '#000';
    ctx.fillText(text, x + 2, y + 2);
    // Heavy black outline
    ctx.lineWidth = 4;
    ctx.lineJoin = 'round';
    ctx.strokeStyle = '#000';
    ctx.strokeText(text, x, y);
    // Ice-blue gradient fill
    const g = ctx.createLinearGradient(0, y, 0, y + fs + 4);
    g.addColorStop(0, '#ddf4ff');
    g.addColorStop(0.5, '#44bbff');
    g.addColorStop(1, '#0066dd');
    ctx.fillStyle = g;
    ctx.fillText(text, x, y);
    ctx.restore();
}

// ── Sound system ──────────────────────────────────────────────
let audioCtx = null;
const soundBuffers = {};
let menuMusic = null;
let menuMusicPlaying = false;

const DAVE_CLIPS = ['ahey', 'cmonyo', 'diggin', 'goinon', 'ho', 'stayinalive', 'watchit'];
const AUDIO_GROUPS = [
    { dir: 'game', names: ['jump_lo', 'jump_mid', 'jump_hi', 'falling', 'edge'] },
    {
        dir: 'combo',
        names: [
            'good',
            'wow',
            'great',
            'super',
            'amazing',
            'fantastic',
            'extreme',
            'sweet',
            'unbelievable'
        ]
    },
    { dir: 'menu', names: ['menu_change', 'menu_choose'] },
    { dir: 'harold', names: DAVE_CLIPS, keyFn: (name) => `harold_${name}` },
    { dir: 'disco', names: DAVE_CLIPS, keyFn: (name) => `dave_${name}` },
    {
        dir: 'jane',
        names: ['edge', 'hello', 'jane_fall', 'jane_hi', 'jane_low', 'jane_medium', 'pause'],
        keyFn: (name) => (name.startsWith('jane_') ? name : `jane_${name}`)
    },
    {
        dir: 'wendy',
        names: [
            'wendy_edge',
            'wendy_fall',
            'wendy_greeting',
            'wendy_low_jump',
            'wendy_medium_jump',
            'wendy_pause',
            'wendy_yeehaw'
        ]
    },
    {
        dir: 'sfxpack',
        names: [
            'amazing',
            'cheer',
            'extreme',
            'fantastic',
            'gameover',
            'good',
            'great',
            'hurryup',
            'menu_change',
            'menu_choose',
            'noway',
            'okay',
            'ring',
            'splat',
            'splendid',
            'step',
            'super',
            'sweet',
            'tryagain',
            'wow'
        ],
        keyFn: (name) => `sfxpack_${name}`
    }
];

function loadSounds(dir, names, keyFn) {
    names.forEach((name) => {
        fetch(`assets/sounds/${dir}/${name}.ogg`)
            .then((r) => r.arrayBuffer())
            .then((buf) => audioCtx.decodeAudioData(buf))
            .then((decoded) => {
                soundBuffers[keyFn ? keyFn(name) : name] = decoded;
            })
            .catch(() => {});
    });
}

function ensureAudioCtx() {
    if (!audioCtx) {
        audioCtx = new AudioContext();
        AUDIO_GROUPS.forEach((group) => loadSounds(group.dir, group.names, group.keyFn));
    }
    if (audioCtx.state === 'suspended') audioCtx.resume();
}

function playSound(name) {
    if (soundMuted) return;
    if (!audioCtx || !soundBuffers[name]) return;
    const src = audioCtx.createBufferSource();
    src.buffer = soundBuffers[name];
    const gain = audioCtx.createGain();
    gain.gain.value = 0.1;
    src.connect(gain);
    gain.connect(audioCtx.destination);
    src.start(0);
}

function playJumpSound() {
    const spd = Math.abs(player.velX);
    if (selectedCharacter === 'jane' || selectedCharacter === 'frank') {
        playSound(spd >= 5 ? 'jane_hi' : spd >= 2.5 ? 'jane_medium' : 'jane_low');
    } else if (selectedCharacter === 'wendy') {
        playSound(spd >= 5 ? 'wendy_yeehaw' : spd >= 2.5 ? 'wendy_medium_jump' : 'wendy_low_jump');
    } else {
        playSound(spd >= 5 ? 'jump_hi' : spd >= 2.5 ? 'jump_mid' : 'jump_lo');
    }
}

function playEdgeSound() {
    if (selectedCharacter === 'jane' || selectedCharacter === 'frank') playSound('jane_edge');
    else if (selectedCharacter === 'wendy') playSound('wendy_edge');
    else playSound('edge');
}

function startMenuMusic() {
    if (menuMusicPlaying) return;
    if (!menuMusic) {
        menuMusic = new Audio('assets/sounds/menu/icy_tower_main_menu.mp3');
        menuMusic.loop = true;
        menuMusic.volume = 0.1;
    }
    menuMusic.muted = musicMuted;
    menuMusic.play().catch(() => {});
    menuMusicPlaying = true;
}

function toggleMusicMute() {
    musicMuted = !musicMuted;
    if (menuMusic) menuMusic.muted = musicMuted;
}

function fadeOutMenuMusic() {
    if (!menuMusic || !menuMusicPlaying) return;
    const fade = setInterval(() => {
        if (!menuMusic) {
            clearInterval(fade);
            return;
        }
        if (menuMusic.volume > 0.05) {
            menuMusic.volume = Math.max(0, menuMusic.volume - 0.04);
        } else {
            menuMusic.pause();
            menuMusic.currentTime = 0;
            menuMusic.volume = 0.1; // reset for next visit to menu
            menuMusicPlaying = false;
            clearInterval(fade);
        }
    }, 40); // ~600 ms fade
}

let lastCharacterClip = '';
const JANE_CLIPS = ['jane_hello', 'jane_pause'];
const WENDY_CLIPS = ['wendy_greeting', 'wendy_pause', 'wendy_yeehaw'];

function playCharacterClip() {
    let pool;
    if (selectedCharacter === 'harold') {
        pool = DAVE_CLIPS.map((c) => `harold_${c}`);
    } else if (selectedCharacter === 'disco') {
        pool = DAVE_CLIPS.map((c) => `dave_${c}`);
    } else if (selectedCharacter === 'jane' || selectedCharacter === 'frank') {
        pool = JANE_CLIPS;
    } else if (selectedCharacter === 'wendy') {
        pool = WENDY_CLIPS;
    } else {
        return;
    }
    const available = pool.filter((k) => k !== lastCharacterClip);
    const pick = available.length
        ? available[Math.floor(Math.random() * available.length)]
        : pool[Math.floor(Math.random() * pool.length)];
    lastCharacterClip = pick;
    playSound(pick);
}

// ── Persistent player data (coins, owned chars/packs) ─────────
let playerData = { coins: 0, ownedChars: ['harold', 'disco'], ownedPacks: [] };
let sessionCoins = 0; // coins earned this run (added to playerData on death)

function loadData() {
    if (DEV_WIPE_SAVE) {
        playerData = { coins: 0, ownedChars: ['harold', 'disco'], ownedPacks: [] };
        localStorage.removeItem('icyTowerPlayer');
        return;
    }
    try {
        const stored = JSON.parse(localStorage.getItem('icyTowerPlayer') || 'null');
        if (stored) {
            playerData.coins = stored.coins || 0;
            playerData.ownedChars = stored.ownedChars || ['harold', 'disco'];
            playerData.ownedPacks = stored.ownedPacks || [];
        }
    } catch {
        /* corrupt data — use defaults */
    }
    if (DEV_START_COINS > 0) playerData.coins = Math.max(playerData.coins, DEV_START_COINS);
}
function saveData() {
    localStorage.setItem('icyTowerPlayer', JSON.stringify(playerData));
}
loadData();

// Shop catalogue
const SHOP_CHARS = [
    { key: 'jane', name: 'JANE', sub: 'THE CHEERLEADER', price: 500 },
    { key: 'frank', name: 'FRANK', sub: 'THE SUIT', price: 500 },
    { key: 'wendy', name: 'WENDY', sub: 'THE ROCKER', price: 500 }
];
const SHOP_PACKS = [
    { key: 'icePack', name: 'ICE PACK', sub: 'COIN DOUBLER', price: 250 },
    { key: 'sfxPack', name: 'SFX PACK', sub: 'ORIGINAL SOUNDS', price: 1000 },
    { key: 'bgPack', name: 'BG PACK', sub: 'ALT BRICKS', price: 1500 },
    { key: 'platformPack', name: 'PLATFORM PACK', sub: 'ALT PLATFORMS', price: 750 }
];

// ── Coin constants ─────────────────────────────────────────────
const COIN_SPAWN_CHANCE = 0.15;

function createCoin(p) {
    const cw = 11,
        ch = 11;
    return { xOff: Math.random() * Math.max(0, p.width - cw), width: cw, height: ch };
}

// Platform sprite sheet data: [source_y, source_height, render_height]
// Sheet is 48px wide; top row = lowest floors, bottom row = highest floors
// [sourceY, sourceH, renderH]  — all 48px wide in the sheet
const PLATFORM_SPRITES = [
    [0, 18, 12], // type 0: floors  1–10  (icy stone top, no icicles)
    [0, 38, 20], // type 1: floors 11–20  (icy + icicles, no wooden base)
    [112, 10, 10], // type 2: floors 21–30  (wooden plank)
    [48, 7, 7], // type 3: floors 31–40  (blue/purple bar)
    [64, 12, 12], // type 4: floors 41–50  (teal slime drip)
    [80, 11, 11], // type 5: floors 51–60  (grey bone/drips)
    [96, 11, 11], // type 6: floors 61–70  (brown grass spikes)
    [128, 13, 13], // type 7: floors 71–80  (cloud puffs)
    [144, 7, 7], // type 8: floors 81–90  (rainbow thin)
    [160, 9, 9] // type 9: floors  91+   (rainbow border)
];

function getPlatformType(floorNumber) {
    // tier = floor(floorNumber / 10), capped at the last sprite index (9)
    const tier = Math.floor(floorNumber / 10);
    return Math.min(tier, PLATFORM_SPRITES.length - 1);
}

// Sprite strip frame data [y_start, height] for each of 20 frames
const HAROLD_FRAMES = [
    [5, 31],
    [41, 30],
    [77, 31],
    [113, 30],
    [147, 31],
    [185, 31],
    [221, 30],
    [257, 31],
    [293, 30],
    [327, 31],
    [361, 35],
    [402, 30],
    [437, 31],
    [474, 30],
    [509, 31],
    [545, 31],
    [581, 31],
    [617, 31],
    [653, 31],
    [689, 31]
];
const DISCO_FRAMES = [
    [4, 30],
    [38, 29],
    [72, 30],
    [106, 29],
    [138, 31],
    [174, 30],
    [208, 29],
    [242, 30],
    [276, 29],
    [308, 31],
    [341, 33],
    [378, 30],
    [412, 30],
    [446, 30],
    [480, 30],
    [514, 30],
    [549, 29],
    [582, 30],
    [617, 29],
    [650, 30]
];

// Dave spin sheet: 4 frames, 34px wide, [sourceY, sourceH]
const DAVE_SPIN_FRAMES = [
    [0, 34],
    [41, 20],
    [68, 34],
    [108, 20]
];

// Jane (6e6a2215): 25px wide, 20 frames
const JANE_FRAMES = [
    [2, 30],
    [34, 30],
    [66, 30],
    [98, 30],
    [129, 30],
    [162, 30],
    [194, 30],
    [226, 30],
    [258, 30],
    [289, 30],
    [320, 32],
    [354, 30],
    [386, 29],
    [418, 30],
    [450, 29],
    [483, 29],
    [515, 29],
    [547, 29],
    [579, 29],
    [611, 29]
];
// Frank (1c2537f3): 26px wide, 20 frames
const FRANK_FRAMES = [
    [2, 30],
    [34, 30],
    [66, 30],
    [98, 30],
    [129, 30],
    [162, 30],
    [194, 30],
    [226, 30],
    [258, 30],
    [289, 30],
    [320, 31],
    [354, 30],
    [386, 30],
    [418, 30],
    [450, 30],
    [482, 30],
    [517, 27],
    [549, 27],
    [581, 27],
    [613, 27]
];
// Wendy (ac658217): 26px wide, 19 frames (frame 9 is double-height)
const WENDY_FRAMES = [
    [1, 31],
    [33, 31],
    [65, 31],
    [97, 31],
    [129, 31],
    [161, 31],
    [193, 31],
    [225, 31],
    [257, 31],
    [289, 63],
    [353, 31],
    [385, 31],
    [417, 31],
    [449, 31],
    [481, 31],
    [513, 31],
    [545, 31],
    [577, 31],
    [609, 31]
];
// Spin sheets: [sourceY, sourceH] per frame
const JANE_SPIN_FRAMES = [
    [0, 30],
    [33, 25],
    [60, 30],
    [92, 25]
]; // 30px wide
const FRANK_SPIN_FRAMES = [
    [0, 30],
    [33, 22],
    [60, 30],
    [94, 22]
]; // 30px wide
const WENDY_SPIN_FRAMES = [
    [0, 32],
    [35, 22],
    [64, 32],
    [103, 22]
]; // 32px wide

// ── Character helper functions ────────────────────────────────
// Returns the sprite Image, frameData array, sheet width, spin Image, spin frames array
// for any character key. Harold spin uses a plain strip so spinFrames is null for it.
function charImg(ch) {
    return ch === 'disco'
        ? imgDiscoDave
        : ch === 'jane'
          ? imgJane
          : ch === 'frank'
            ? imgFrank
            : ch === 'wendy'
              ? imgWendy
              : imgHarold;
}
function charFrameData(ch) {
    return ch === 'disco'
        ? DISCO_FRAMES
        : ch === 'jane'
          ? JANE_FRAMES
          : ch === 'frank'
            ? FRANK_FRAMES
            : ch === 'wendy'
              ? WENDY_FRAMES
              : HAROLD_FRAMES;
}
// Source image width for each character's sprite sheet
const CHAR_SHEET_W = { harold: 28, disco: 28, jane: 25, frank: 26, wendy: 26 };
function charSheetW(ch) {
    return CHAR_SHEET_W[ch] || 28;
}

function charSpinImg(ch) {
    return ch === 'disco'
        ? imgDaveSpin
        : ch === 'jane'
          ? imgJaneSpin
          : ch === 'frank'
            ? imgFrankSpin
            : ch === 'wendy'
              ? imgWendySpin
              : imgHaroldSpin;
}
// Returns spin frame array or null (null = Harold strip-style, handled separately)
function charSpinFrames(ch) {
    return ch === 'disco'
        ? DAVE_SPIN_FRAMES
        : ch === 'jane'
          ? JANE_SPIN_FRAMES
          : ch === 'frank'
            ? FRANK_SPIN_FRAMES
            : ch === 'wendy'
              ? WENDY_SPIN_FRAMES
              : null;
}
// Spin sprite width per character
const CHAR_SPIN_W = { harold: 36, disco: 34, jane: 30, frank: 30, wendy: 32 };
function charSpinW(ch) {
    return CHAR_SPIN_W[ch] || 36;
}

// ── Platform generation constants ────────────────────────────
const STANDARD_WIDTH = Math.round(LW * 0.27); // ~108px — default platform
const NARROW_WIDTH = Math.round(LW * 0.12); // ~48px  — difficult platform
const VERTICAL_GAP = 90; // fixed px between platforms — one platform per Y level

let floorCounter = 10; // tracks the next floor number assigned on recycle

let platforms = [];
for (let i = 0; i < 10; i++) {
    const pw = STANDARD_WIDTH;
    platforms.push({
        x: 4 + Math.random() * (LW - 8 - pw),
        y: LH - VERTICAL_GAP * (i + 1),
        width: pw,
        height: 14,
        iceOffset: Math.random() * 1000,
        standTimer: 0,
        falling: false,
        fallVelY: 0,
        floorNumber: i + 1,
        enemy: null,
        star: null,
        spring: null
    });
}

const keys = [];
window.addEventListener('keydown', (e) => {
    ensureAudioCtx();
    if (gamePhase === 'menu') {
        if (e.keyCode === 38 || e.keyCode === 40) {
            // Up/Down arrows navigate between menu items
            menuSelected =
                (menuSelected + (e.keyCode === 40 ? 1 : -1) + menuItems.length) % menuItems.length;
            playSound('menu_change');
        }
        if (e.keyCode === 13) {
            playSound('menu_choose');
            handleMenuSelect();
        } // ENTER activates selected item
        startMenuMusic();
        return;
    }
    if (gamePhase === 'select') {
        const allChars = ['harold', 'disco', 'jane', 'frank', 'wendy'];
        const ownedChars = allChars.filter((c) => playerData.ownedChars.includes(c));
        if (e.keyCode === 37 || e.keyCode === 39) {
            const idx = ownedChars.indexOf(selectedCharacter);
            const next =
                (idx + (e.keyCode === 39 ? 1 : -1) + ownedChars.length) % ownedChars.length;
            selectedCharacter = ownedChars[next];
            playSound('menu_change');
        }
        if (
            (e.keyCode === 32 || e.keyCode === 13) &&
            playerData.ownedChars.includes(selectedCharacter)
        ) {
            playSound('menu_choose');
            gamePhase = 'loadout';
        }
        return;
    }
    if (gamePhase === 'loadout') {
        if (e.keyCode === 27) {
            playSound('menu_choose');
            gamePhase = 'select';
        }
        if (e.keyCode === 32 || e.keyCode === 13) {
            fadeOutMenuMusic();
            restartGame();
            gamePhase = 'playing';
        }
        return;
    }
    if (gamePhase === 'shop') {
        if (e.keyCode === 27) {
            playSound('menu_choose');
            gamePhase = 'menu';
        }
        return;
    }
    if (gameOver) {
        if (showLeaderboard) {
            if (e.keyCode === 27) showLeaderboard = false; // ESC closes leaderboard
        } else {
            if (e.keyCode === 27) {
                // ESC → main menu
                stopCamera();
                gameOver = false;
                gamePhase = 'menu';
                startMenuMusic();
            } else if (e.keyCode === 38) {
                // up arrow
                goSelected = (goSelected - 1 + GO_ORDER.length) % GO_ORDER.length;
                goButtons.hovered = GO_ORDER[goSelected];
                playSound('menu_change');
            } else if (e.keyCode === 40) {
                // down arrow
                goSelected = (goSelected + 1) % GO_ORDER.length;
                goButtons.hovered = GO_ORDER[goSelected];
                playSound('menu_change');
            } else if (e.keyCode === 13) {
                // ENTER — activate selected button
                const key = GO_ORDER[goSelected];
                if (key === 'playAgain') restartGame();
                else if (key === 'leaderboard') showLeaderboard = true;
                else if (key === 'mainMenu') {
                    stopCamera();
                    gameOver = false;
                    gamePhase = 'menu';
                    startMenuMusic();
                } else if (key === 'downloadReplay') downloadReplay();
            }
        }
        return;
    }
    keys[e.keyCode] = true;
    if (e.keyCode === 32) _doJump();
});
window.addEventListener('keyup', (e) => {
    keys[e.keyCode] = false;
});

// ── Touch / mobile gamepad ───────────────────────────────────────────
// Movement is handled by the DOM overlay (#dpad / #jump-btn) with pointer
// events so each element captures its own pointer independently (multi-touch).
// The canvas touch listeners are kept only for UI navigation on non-playing screens.

const isTouchDevice = 'ontouchstart' in window || navigator.maxTouchPoints > 0;
const mobileControlsEl = document.getElementById('mobile-controls');
let _mcVisible = false; // tracks last display state to avoid needless DOM writes

function _touchLogicalPos(touch) {
    const rect = canvas.getBoundingClientRect();
    return {
        x: (touch.clientX - rect.left) * (LW / rect.width),
        y: (touch.clientY - rect.top) * (LH / rect.height)
    };
}

// Central jump handler — used by keyboard, touch, and camera input paths.
// Handles both normal ground jumps and wall jumps.
function _doJump() {
    if (gamePhase !== 'playing' || gameOver) return;
    if (!player.jumping) {
        // Normal ground jump
        player.jumping = true;
        player.velY = baseJump - Math.abs(player.velX);
        playJumpSound();
    } else if ((player.touchingLeftWall || player.touchingRightWall) && !player.wallJumpUsed) {
        // Wall jump: bounce off the wall with full horizontal speed (one per airborne session)
        player.velY = baseJump;
        if (player.touchingLeftWall) {
            player.velX = player.speed;
            player.facing = 1;
        } else {
            player.velX = -player.speed;
            player.facing = -1;
        }
        player.isSpinning = true;
        player.wallJumpUsed = true;
        playJumpSound();
    }
}

function _touchJump() {
    _doJump();
}

// Replicates click-handler hit-test for taps on UI screens
// (needed because e.preventDefault() on touchstart suppresses synthetic clicks)
function _handleTapOnUI(lx, ly) {
    const hit = (btn) => ptInRect(lx, ly, btn);

    if (gamePhase === 'menu') {
        ensureAudioCtx();
        startMenuMusic();
        if (hit(menuMuteBtns.sfx)) {
            soundMuted = !soundMuted;
            return true;
        }
        if (hit(menuMuteBtns.music)) {
            toggleMusicMute();
            return true;
        }
        for (let i = 0; i < menuBtns.length; i++) {
            if (hit(menuBtns[i])) {
                menuSelected = i;
                playSound('menu_choose');
                handleMenuSelect();
            }
        }
        return true;
    }
    if (gamePhase === 'select') {
        const _allChars = ['harold', 'disco', 'jane', 'frank', 'wendy'];
        for (const ch of _allChars) {
            if (hit(selectButtons[ch])) {
                if (!playerData.ownedChars.includes(ch)) return true;
                if (selectedCharacter === ch) {
                    playSound('menu_choose');
                    gamePhase = 'loadout';
                } else {
                    selectedCharacter = ch;
                    playSound('menu_change');
                }
                return true;
            }
        }
        return true;
    }
    if (gamePhase === 'loadout') {
        handleLoadoutClick(lx, ly);
        return true;
    }
    if (gamePhase === 'shop') {
        handleShopClick(lx, ly);
        return true;
    }
    if (gameOver) {
        if (showLeaderboard) {
            if (hit(goButtons.back)) {
                playSound('menu_choose');
                showLeaderboard = false;
            }
        } else {
            if (hit(goButtons.playAgain)) {
                playSound('menu_choose');
                restartGame();
            } else if (hit(goButtons.leaderboard)) {
                playSound('menu_choose');
                showLeaderboard = true;
            } else if (hit(goButtons.mainMenu)) {
                playSound('menu_choose');
                stopCamera();
                gameOver = false;
                gamePhase = 'menu';
                startMenuMusic();
            } else if (hit(goButtons.downloadReplay)) {
                downloadReplay();
            }
        }
        return true;
    }
    return false;
}

// Canvas touch — UI navigation only (no movement; D-pad handles that)
canvas.addEventListener(
    'touchstart',
    (e) => {
        e.preventDefault();
        ensureAudioCtx();
        if (gamePhase !== 'playing' || gameOver) {
            const t = e.changedTouches[0];
            const pos = _touchLogicalPos(t);
            _handleTapOnUI(pos.x, pos.y);
        }
    },
    { passive: false }
);
canvas.addEventListener(
    'touchmove',
    (e) => {
        e.preventDefault();
    },
    { passive: false }
);
canvas.addEventListener(
    'touchend',
    (e) => {
        e.preventDefault();
    },
    { passive: false }
);
canvas.addEventListener(
    'touchcancel',
    (e) => {
        e.preventDefault();
    },
    { passive: false }
);

// ── Virtual D-pad (left/right movement) ─────────────────────────────
if (isTouchDevice && mobileControlsEl) {
    const dpad = document.getElementById('dpad');
    const jumpBtn = document.getElementById('jump-btn');
    let dpadPtr = null; // active pointerId on the D-pad

    function setDpadDir(clientX) {
        const rect = dpad.getBoundingClientRect();
        const goLeft = clientX < rect.left + rect.width / 2;
        keys[37] = goLeft;
        keys[39] = !goLeft;
        dpad.classList.toggle('active-left', goLeft);
        dpad.classList.toggle('active-right', !goLeft);
    }

    function clearDpad() {
        dpadPtr = null;
        keys[37] = false;
        keys[39] = false;
        dpad.classList.remove('active-left', 'active-right');
    }

    dpad.addEventListener(
        'pointerdown',
        (e) => {
            e.preventDefault();
            dpad.setPointerCapture(e.pointerId);
            dpadPtr = e.pointerId;
            setDpadDir(e.clientX);
        },
        { passive: false }
    );

    dpad.addEventListener(
        'pointermove',
        (e) => {
            if (e.pointerId !== dpadPtr) return;
            setDpadDir(e.clientX);
        },
        { passive: false }
    );

    dpad.addEventListener(
        'pointerup',
        (e) => {
            if (e.pointerId === dpadPtr) clearDpad();
        },
        { passive: false }
    );
    dpad.addEventListener(
        'pointercancel',
        (e) => {
            if (e.pointerId === dpadPtr) clearDpad();
        },
        { passive: false }
    );

    // ── Jump button ──────────────────────────────────────────────────
    jumpBtn.addEventListener(
        'pointerdown',
        (e) => {
            e.preventDefault();
            jumpBtn.classList.add('active');
            _touchJump();
        },
        { passive: false }
    );

    jumpBtn.addEventListener(
        'pointerup',
        () => {
            jumpBtn.classList.remove('active');
        },
        { passive: false }
    );
    jumpBtn.addEventListener(
        'pointercancel',
        () => {
            jumpBtn.classList.remove('active');
        },
        { passive: false }
    );
}

function recyclePlatform(p) {
    // 1. Fixed Y — place exactly one gap above the current highest platform
    const topY = platforms.reduce((min, other) => (other !== p ? Math.min(min, other.y) : min), 0);
    p.y = topY - VERTICAL_GAP;

    // 2. Advance floor counter
    floorCounter++;
    p.floorNumber = floorCounter;

    // 3. Width — floors 1-15: always wide; floor 16+: ramps 2% per floor, caps at 70%
    const narrowChance = Math.min(0.7, Math.max(0, (p.floorNumber - 15) * 0.02));
    const pw = Math.random() < narrowChance ? NARROW_WIDTH : STANDARD_WIDTH;
    p.width = pw;
    p.x = 4 + Math.random() * (LW - 8 - pw);

    p.iceOffset = Math.random() * 1000;
    p.standTimer = 0;
    p.falling = false;
    p.fallVelY = 0;

    // Star > spring > enemy — mutually exclusive, priority order
    const roll = Math.random();
    p.coin = null;
    if (roll < STAR_SPAWN_CHANCE) {
        p.star = createStar(p);
        p.spring = null;
        p.enemy = null;
    } else if (roll < STAR_SPAWN_CHANCE + SPRING_SPAWN_CHANCE) {
        p.star = null;
        p.spring = createSpring(p);
        p.enemy = null;
    } else {
        p.star = null;
        p.spring = null;
        // Never put a moving enemy on a narrow platform — no room to pass
        p.enemy =
            p.width > NARROW_WIDTH && Math.random() < ENEMY_SPAWN_CHANCE ? createEnemy(p) : null;
        // Coin spawns on platforms that have no enemy
        if (!p.enemy && Math.random() < COIN_SPAWN_CHANCE) {
            p.coin = createCoin(p);
        }
    }
}

// ── Enemy helpers ────────────────────────────────────────────

function createEnemy(p) {
    const r = Math.random();
    const type = r < 0.5 ? 1 : r < 0.9 ? 2 : 3;
    // Dimensions match each sprite's actual canvas size
    const sprW = type === 2 ? 20 : type === 3 ? 18 : 16;
    const sprH = type === 2 ? 16 : type === 3 ? 20 : 18;
    return {
        type,
        x: p.x + p.width / 2 - sprW / 2,
        width: sprW,
        height: sprH,
        dir: 1,
        // stagger initial fire so not all type-3s shoot at once
        fireTimer: Math.floor(Math.random() * ENEMY_FIRE_RATE)
    };
}

function createStar(p) {
    const size = 14;
    return {
        x: p.x + p.width / 2 - size / 2, // centred on platform
        width: size,
        height: size
        // no y stored — computed as p.y - height, same pattern as enemies
    };
}

function createSpring(p) {
    const w = 10,
        h = 14;
    return {
        x: p.x + p.width / 2 - w / 2, // centred on platform
        width: w,
        height: h
        // no y stored — drawn/tested at p.y - height each frame
    };
}

function aabb(ax, ay, aw, ah, bx, by, bw, bh) {
    return ax < bx + bw && ax + aw > bx && ay < by + bh && ay + ah > by;
}

// Point-in-rect hit test used by all UI click / touch handlers.
function ptInRect(px, py, b) {
    return (
        b !== null &&
        b !== undefined &&
        px >= b.x &&
        px <= b.x + b.w &&
        py >= b.y &&
        py <= b.y + b.h
    );
}

function restartGame() {
    score = 0;
    totalScrolled = 0;
    speedMultiplier = 1;
    multiplierDisplay = 0;
    combo = 0;
    lastComboSoundKey = '';
    lastLandedWorldHeight = 22;
    comboBreakTimer = 0;
    floorCounter = 10;
    projectiles = [];
    gameOver = false;
    highestFloor = 0;
    bestCombo = 0;
    showLeaderboard = false;
    groundY = GROUND_TOP;
    goButtons.hovered = null;
    canvas.style.cursor = 'default';

    player.x = LW / 2 - 11;
    player.y = GROUND_TOP - 30;
    player.velX = 0;
    player.velY = 0;
    player.jumping = false;
    player.onGround = true;
    player.facing = 1;
    player.animFrame = 0;
    player.stepTimer = 0;
    player.isInvincible = false;
    player.invincibilityTimer = 0;
    player.isSpinning = false;
    player.rotationAngle = 0;
    player.touchingLeftWall = false;
    player.touchingRightWall = false;
    player.wallJumpUsed = false;
    starTrailParticles = [];
    runData = [];
    ghostFrame = 0;
    ghostAlpha = 0.65;
    updateTick = 0;
    sessionCoins = 0;
    nextCoinThreshold = 1000;

    platforms = [];
    for (let i = 0; i < 10; i++) {
        const pw = STANDARD_WIDTH;
        platforms.push({
            x: 4 + Math.random() * (LW - 8 - pw),
            y: LH - VERTICAL_GAP * (i + 1),
            width: pw,
            height: 14,
            iceOffset: Math.random() * 1000,
            standTimer: 0,
            falling: false,
            fallVelY: 0,
            floorNumber: i + 1,
            enemy: null,
            star: null,
            spring: null,
            coin: null
        });
    }
}

function triggerGameOver() {
    if (GOD_MODE) return; // invincible — skip game over
    if (gameOver) return; // prevent double-trigger
    gameOver = true;
    goSelected = 0; // reset keyboard selection to first button
    // Character-aware fall sound
    if (selectedCharacter === 'jane' || selectedCharacter === 'frank') playSound('jane_fall');
    else if (selectedCharacter === 'wendy') playSound('wendy_fall');
    else if (activeSfxPack) playSound('sfxpack_gameover');
    else playSound('falling');
    playCharacterClip();
    // Credit session coins to persistent total
    playerData.coins += sessionCoins;
    sessionCoins = 0;
    saveData();
    saveToLeaderboard(score);
    // Ghost is consumed after one run — must reload for next game
    loadedGhostData = null;
    ghostFrame = 0;
    ghostAlpha = 0.65;
}

// ── Leaderboard (localStorage) ───────────────────────────────

function getLeaderboard() {
    try {
        return JSON.parse(localStorage.getItem('icyTowerScores') || '[]');
    } catch {
        return [];
    }
}

function saveToLeaderboard(s) {
    const board = getLeaderboard();
    board.push(s);
    board.sort((a, b) => b - a);
    localStorage.setItem('icyTowerScores', JSON.stringify(board.slice(0, 10)));
}

// ── Ghost / Replay functions ──────────────────────────────────

function downloadReplay() {
    if (runData.length === 0) return;
    const payload = JSON.stringify({
        version: 1,
        character: selectedCharacter,
        score,
        frames: runData
    });
    const blob = new Blob([payload], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `icy_tower_replay_${score}.json`;
    a.click();
    URL.revokeObjectURL(url);
}

function loadGhostFile() {
    const input = document.createElement('input');
    input.type = 'file';
    input.accept = '.json';
    input.onchange = (e) => {
        const file = e.target.files[0];
        if (!file) return;
        const reader = new FileReader();
        reader.onload = (ev) => {
            try {
                const data = JSON.parse(ev.target.result);
                if (data.frames && Array.isArray(data.frames)) {
                    loadedGhostData = data;
                    playSound('menu_choose');
                }
            } catch {
                /* invalid file — silently ignore */
            }
        };
        reader.readAsText(file);
    };
    input.click();
}

function drawGhost() {
    if (!loadedGhostData) return;

    const frames = loadedGhostData.frames;
    const pastEnd = ghostFrame >= frames.length;

    if (pastEnd) {
        ghostAlpha = Math.max(0, ghostAlpha - 0.02);
        if (ghostAlpha <= 0) return;
    }

    const frame = frames[Math.min(ghostFrame, frames.length - 1)];
    const gx = Math.round(frame.x);
    // World-relative Y: compensate for each run's camera offset independently
    const gy = Math.round(frame.y + (totalScrolled - frame.ts));
    if (gy < -60 || gy > LH + 60) return;

    const ghostChar = loadedGhostData.character || 'harold';
    const img = charImg(ghostChar);
    const frameData = charFrameData(ghostChar);
    const imgW = charSheetW(ghostChar);
    const fi = Math.min(frame.i ?? 0, frameData.length - 1);
    const [sy, sh] = frameData[fi];
    const dw = player.width;
    const dh = player.height;

    ctx.save();
    ctx.globalAlpha = ghostAlpha;

    const gSpinImg = charSpinImg(ghostChar);
    const gSpinFrames = charSpinFrames(ghostChar);
    const gSpinW = charSpinW(ghostChar);
    if (frame.s && gSpinImg.complete && gSpinImg.naturalWidth > 0) {
        const spinFrame = Math.floor(Math.abs(frame.r ?? 0) / (Math.PI / 2)) % 4;
        if (ghostChar === 'harold') {
            ctx.drawImage(
                gSpinImg,
                0,
                spinFrame * 36,
                gSpinW,
                36,
                gx + dw / 2 - gSpinW / 2,
                gy + dh / 2 - 18,
                gSpinW,
                36
            );
        } else if (gSpinFrames) {
            const [dsy, dsh] = gSpinFrames[spinFrame];
            ctx.drawImage(
                gSpinImg,
                0,
                dsy,
                gSpinW,
                dsh,
                gx + dw / 2 - gSpinW / 2,
                gy + dh / 2 - dsh / 2,
                gSpinW,
                dsh
            );
        }
    } else if (frame.s) {
        ctx.translate(gx + dw / 2, gy + dh / 2);
        ctx.rotate(frame.r ?? 0);
        if (frame.f === 1) ctx.scale(-1, 1);
        ctx.drawImage(img, 0, sy, imgW, sh, -dw / 2, -dh / 2, dw, dh);
    } else if (frame.f === 1) {
        ctx.translate(gx + dw, gy);
        ctx.scale(-1, 1);
        ctx.drawImage(img, 0, sy, imgW, sh, 0, 0, dw, dh);
    } else {
        ctx.drawImage(img, 0, sy, imgW, sh, gx, gy, dw, dh);
    }

    ctx.restore();
}

// ── Button interaction ───────────────────────────────────────

canvas.addEventListener('mousemove', (e) => {
    const rect = canvas.getBoundingClientRect();
    const mx = (e.clientX - rect.left) * (LW / rect.width);
    const my = (e.clientY - rect.top) * (LH / rect.height);
    const hitRect = (btn) => ptInRect(mx, my, btn);

    if (gamePhase === 'menu') {
        let found = -1;
        menuBtns.forEach((btn, i) => {
            if (hitRect(btn)) found = i;
        });
        menuHovered = found;
        canvas.style.cursor = found >= 0 ? 'pointer' : 'default';
        return;
    }
    if (gamePhase === 'select') {
        const _hChars = ['harold', 'disco', 'jane', 'frank', 'wendy'];
        selectHovered = _hChars.find((c) => hitRect(selectButtons[c])) || null;
        canvas.style.cursor = selectHovered ? 'pointer' : 'default';
        return;
    }
    if (gamePhase === 'loadout') {
        const overBtn = loadoutBtns.find((b) => hitRect(b));
        canvas.style.cursor = overBtn ? 'pointer' : 'default';
        return;
    }
    if (gamePhase === 'shop') {
        shopHovered = shopBtns.find((b) => hitRect(b))?.key || null;
        canvas.style.cursor = shopHovered ? 'pointer' : 'default';
        return;
    }
    if (!gameOver) {
        goButtons.hovered = null;
        canvas.style.cursor = 'default';
        return;
    }
    if (showLeaderboard) {
        goButtons.hovered = hitRect(goButtons.back) ? 'back' : null;
    } else {
        goButtons.hovered = hitRect(goButtons.playAgain)
            ? 'playAgain'
            : hitRect(goButtons.leaderboard)
              ? 'leaderboard'
              : hitRect(goButtons.mainMenu)
                ? 'mainMenu'
                : hitRect(goButtons.downloadReplay)
                  ? 'downloadReplay'
                  : null;
    }
    canvas.style.cursor = goButtons.hovered ? 'pointer' : 'default';
});

canvas.addEventListener('click', (e) => {
    ensureAudioCtx();
    startMenuMusic();
    const rect = canvas.getBoundingClientRect();
    const mx = (e.clientX - rect.left) * (LW / rect.width);
    const my = (e.clientY - rect.top) * (LH / rect.height);
    const hitRect = (btn) => ptInRect(mx, my, btn);

    if (gamePhase === 'menu') {
        if (hitRect(menuMuteBtns.sfx)) {
            soundMuted = !soundMuted;
            return;
        }
        if (hitRect(menuMuteBtns.music)) {
            toggleMusicMute();
            return;
        }
        menuBtns.forEach((btn, i) => {
            if (hitRect(btn)) {
                menuSelected = i;
                playSound('menu_choose');
                handleMenuSelect();
            }
        });
        return;
    }
    if (gamePhase === 'select') {
        const allChars = ['harold', 'disco', 'jane', 'frank', 'wendy'];
        for (const ch of allChars) {
            if (hitRect(selectButtons[ch])) {
                if (!playerData.ownedChars.includes(ch)) return;
                if (selectedCharacter === ch) {
                    playSound('menu_choose');
                    gamePhase = 'loadout';
                } else {
                    selectedCharacter = ch;
                    playSound('menu_change');
                }
                return;
            }
        }
        return;
    }
    if (gamePhase === 'loadout') {
        handleLoadoutClick(mx, my);
        return;
    }
    if (gamePhase === 'shop') {
        handleShopClick(mx, my);
        return;
    }
    if (!gameOver) return;
    if (showLeaderboard) {
        if (hitRect(goButtons.back)) {
            playSound('menu_choose');
            showLeaderboard = false;
        }
    } else {
        if (hitRect(goButtons.playAgain)) {
            playSound('menu_choose');
            restartGame();
        } else if (hitRect(goButtons.leaderboard)) {
            playSound('menu_choose');
            showLeaderboard = true;
        } else if (hitRect(goButtons.mainMenu)) {
            playSound('menu_choose');
            stopCamera();
            gameOver = false;
            gamePhase = 'menu';
            startMenuMusic();
        } else if (hitRect(goButtons.downloadReplay)) {
            downloadReplay();
        }
    }
});

// Track button press state for physical press animation
canvas.addEventListener('mousedown', (e) => {
    if (!gameOver) return;
    const rect = canvas.getBoundingClientRect();
    const mx = (e.clientX - rect.left) * (LW / rect.width);
    const my = (e.clientY - rect.top) * (LH / rect.height);
    const hit = (btn) => ptInRect(mx, my, btn);
    goButtons.pressed = null;
    for (const key of ['playAgain', 'leaderboard', 'mainMenu', 'downloadReplay', 'back']) {
        if (hit(goButtons[key])) {
            goButtons.pressed = key;
            break;
        }
    }
});
canvas.addEventListener('mouseup', () => {
    goButtons.pressed = null;
});
canvas.addEventListener('mouseleave', () => {
    goButtons.pressed = null;
});

// ── Camera / MediaPipe integration ──────────────────────────────────
// TODO: INITIAL VERSION — needs further work:
//   - Fine-tune CAM_DEADZONE, CAM_LERP, CAM_SENSITIVITY, CAM_JUMP_VEL after real testing
//   - Improve jump detection (consider open-hand gesture as alternative trigger)
//   - Add visual feedback on menu while camera is initialising (loading state)
//   - Test on mobile (touch/selfie cam) and handle landscape orientation
//   - Consider stopping the MediaPipe model when the game is paused / in menu

function stopCamera() {
    if (_mpCamera) {
        try {
            _mpCamera.stop();
        } catch {
            /* camera already stopped */
        }
        _mpCamera = null;
    }
    camMode = false;
    camLatestResults = null;
    _camJumpPending = false;
    camRawX = LW / 2;
    camRawY = LH / 2;
    camHandX = LW / 2;
    camHandY = LH / 2;
    camJumpArmed = true;
    camPinchArmed = true;
}

function initCamera() {
    // Shared helper — fades menu music and moves to character select
    function proceedToSelect() {
        fadeOutMenuMusic();
        gamePhase = 'select';
    }

    stopCamera(); // stop any existing camera session before starting a new one

    const videoEl = document.getElementById('camFeed');
    if (!videoEl || typeof Hands === 'undefined' || typeof Camera === 'undefined') {
        // MediaPipe CDN not loaded — fall back to normal start
        proceedToSelect();
        return;
    }

    const mpHands = new Hands({
        locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`
    });
    mpHands.setOptions({
        maxNumHands: 1,
        modelComplexity: 1,
        minDetectionConfidence: 0.5,
        minTrackingConfidence: 0.5
    });
    mpHands.onResults(onHandResults);

    _mpCamera = new Camera(videoEl, {
        onFrame: async () => {
            await mpHands.send({ image: videoEl });
        },
        width: 320,
        height: 240
    });

    _mpCamera
        .start()
        .then(() => {
            camMode = true;
            proceedToSelect();
        })
        .catch(proceedToSelect);
}

function onHandResults(results) {
    camLatestResults = results;

    if (!results.multiHandLandmarks || results.multiHandLandmarks.length === 0) return;

    const lm = results.multiHandLandmarks[0];
    const anchor = lm[9]; // MIDDLE_FINGER_MCP — stable palm centre

    // Raw normalised → logical coords (mirror X for natural feel)
    const rawX = (1 - anchor.x) * LW;
    const rawY = anchor.y * LH;

    // ── 1. EMA smoothing ─────────────────────────────────────────────
    // Capture previous raw values before updating, for velocity calculation
    const prevRawX = camRawX;
    const prevRawY = camRawY;
    camRawX = rawX;
    camRawY = rawY;
    camHandX += (rawX - camHandX) * CAM_LERP;
    camHandY += (rawY - camHandY) * CAM_LERP;

    // ── 2. Velocity-based jump on RAW coords (pre-smoothing = responsive) ──
    // Guard against accidental jumps from fast horizontal motion by checking
    // that the horizontal component is small relative to the vertical one.
    const rawVelY = (prevRawY - rawY) / LH; // positive = hand moved UP
    const rawVelX = Math.abs(rawX - prevRawX) / LW; // horizontal magnitude

    if (rawVelY > CAM_JUMP_VEL && rawVelX < CAM_JUMP_HGUARD && camJumpArmed) {
        camJumpArmed = false;
        _camJumpPending = true;
    }
    if (rawVelY < CAM_JUMP_VEL * 0.25) camJumpArmed = true; // reset latch

    // ── 3. Pinch jump: thumb tip (lm[4]) ↔ index tip (lm[8]) ────────
    const pinchDist = Math.hypot(lm[4].x - lm[8].x, lm[4].y - lm[8].y);
    if (pinchDist < CAM_PINCH_DIST && camPinchArmed) {
        camPinchArmed = false;
        _camJumpPending = true;
    }
    if (pinchDist > CAM_PINCH_DIST * 2.2) camPinchArmed = true;
}

function drawCamDebug() {
    if (!camMode) return;
    const dw = 100,
        dh = 75; // logical px, 4:3
    const dx = LW - dw - 6,
        dy = LH - dh - 32; // above ticker, right edge

    // ── Mirrored video feed ───────────────────────────────────────────
    const videoEl = document.getElementById('camFeed');
    if (videoEl && videoEl.readyState >= 2) {
        ctx.save();
        ctx.translate(dx + dw, dy);
        ctx.scale(-1, 1);
        ctx.drawImage(videoEl, 0, 0, dw, dh);
        ctx.restore();
    }

    // Dark overlay + outer border
    ctx.fillStyle = 'rgba(0,0,0,0.30)';
    ctx.fillRect(dx, dy, dw, dh);
    ctx.strokeStyle = '#00ffaa';
    ctx.lineWidth = 1;
    ctx.strokeRect(dx, dy, dw, dh);

    // ── Deadzone rectangle (dashed yellow) ───────────────────────────
    // Mirrors the in-game deadzone: CAM_DEADZONE fraction of half-width on each side of centre
    const dzHalfW = (dw * CAM_DEADZONE) / 2;
    ctx.save();
    ctx.strokeStyle = 'rgba(255,230,0,0.80)';
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 2]);
    ctx.strokeRect(dx + dw / 2 - dzHalfW, dy + 2, dzHalfW * 2, dh - 4);
    ctx.setLineDash([]);
    ctx.restore();

    // ── Hand skeleton landmarks (faint teal dots) ────────────────────
    if (camLatestResults && camLatestResults.multiHandLandmarks) {
        ctx.fillStyle = 'rgba(0,255,170,0.45)';
        for (const landmarks of camLatestResults.multiHandLandmarks) {
            for (const lm of landmarks) {
                const lx = dx + (1 - lm.x) * dw; // mirrored X
                const ly = dy + lm.y * dh;
                ctx.beginPath();
                ctx.arc(lx, ly, 1.5, 0, Math.PI * 2);
                ctx.fill();
            }
        }
    }

    // ── Raw position dot (red) ────────────────────────────────────────
    // camRawX/Y are in logical [0,LW]/[0,LH]; map back to debug-overlay space
    const rawDotX = dx + (camRawX / LW) * dw;
    const rawDotY = dy + (camRawY / LH) * dh;
    ctx.fillStyle = '#ff4040';
    ctx.beginPath();
    ctx.arc(rawDotX, rawDotY, 4, 0, Math.PI * 2);
    ctx.fill();

    // ── Smoothed position dot (green) ────────────────────────────────
    const smDotX = dx + (camHandX / LW) * dw;
    const smDotY = dy + (camHandY / LH) * dh;
    ctx.fillStyle = '#44ff88';
    ctx.beginPath();
    ctx.arc(smDotX, smDotY, 4, 0, Math.PI * 2);
    ctx.fill();

    // ── Labels ────────────────────────────────────────────────────────
    ctx.save();
    ctx.font = '6px monospace';
    ctx.textAlign = 'left';
    ctx.fillStyle = '#ff4040';
    ctx.fillText('R', rawDotX + 5, rawDotY + 2);
    ctx.fillStyle = '#44ff88';
    ctx.fillText('S', smDotX + 5, smDotY + 2);
    ctx.fillStyle = '#00ffaa';
    ctx.fillText('CAM', dx + 3, dy + dh - 3);
    ctx.restore();
}

function updateGame() {
    const wasOnGround = player.onGround;
    player.onGround = false; // will be set true by collision checks below
    player.touchingLeftWall = false;
    player.touchingRightWall = false;

    // ── AI input (overrides keyboard when AI_MODE is active) ────────────────
    if (AI_MODE && _aiWeights) {
        const [goLeft, goRight, doJump] = nnForward(aiGameState(wasOnGround));
        if (goRight) { if (player.velX < player.speed) player.velX += 1; player.facing = 1; }
        if (goLeft)  { if (player.velX > -player.speed) player.velX -= 1; player.facing = -1; }
        if (doJump && !player.jumping) _doJump();
    } else {
        if (keys[39]) {
            if (player.velX < player.speed) player.velX += 1;
            player.facing = 1;
        }
        if (keys[37]) {
            if (player.velX > -player.speed) player.velX -= 1;
            player.facing = -1;
        }
    }

    // ── Camera hand control (overrides keyboard when camMode is active) ──
    if (camMode) {
        const halfW = LW / 2;
        const deadzonePx = halfW * CAM_DEADZONE;
        const offset = camHandX - halfW;

        if (Math.abs(offset) > deadzonePx) {
            const sign = offset > 0 ? 1 : -1;
            // remap: 0 at deadzone edge → 1 at screen edge
            const t = (Math.abs(offset) - deadzonePx) / (halfW - deadzonePx);
            player.velX = sign * Math.min(t * player.speed * CAM_SENSITIVITY, player.speed);
            player.facing = sign;
        }
        if (_camJumpPending) _doJump();
        _camJumpPending = false;
    }

    player.velX *= friction;
    player.velY += gravity;
    player.x += player.velX;
    player.y += player.velY;

    // Tick timers
    updateTick++;
    if (multiplierDisplay > 0) multiplierDisplay--;
    if (comboBreakTimer > 0) comboBreakTimer--;
    if (player.invincibilityTimer > 0) {
        player.invincibilityTimer--;
        if (player.invincibilityTimer === 0) {
            player.isInvincible = false;
            starTrailParticles = [];
        }
    }

    // Star trail particles — spawn every 3 ticks while invincible
    if (player.isInvincible) {
        if (updateTick % 3 === 0) {
            starTrailParticles.push({ x: player.x, y: player.y, alpha: 0.85 });
        }
    }
    // Fade all particles
    for (let i = starTrailParticles.length - 1; i >= 0; i--) {
        starTrailParticles[i].alpha -= 0.035;
        if (starTrailParticles[i].alpha <= 0) starTrailParticles.splice(i, 1);
    }

    // Walking animation — threshold scales with speed (fast run cycles quicker)
    if (!player.jumping && Math.abs(player.velX) > 0.5) {
        player.stepTimer++;
        const stepThreshold = Math.abs(player.velX) > 3 ? 3 : 5;
        if (player.stepTimer >= stepThreshold) {
            player.animFrame = (player.animFrame + 1) % 4;
            player.stepTimer = 0;
        }
    } else {
        player.animFrame = 0;
        player.stepTimer = 0;
    }

    // Screen scroll
    if (player.y < LH / 4) {
        const scrollAmount = Math.abs(player.velY);
        player.y += scrollAmount;
        totalScrolled += scrollAmount;

        // Speed multiplier: faster jump = more points
        speedMultiplier = scrollAmount >= 9 ? 4 : scrollAmount >= 6 ? 3 : scrollAmount >= 3 ? 2 : 1;
        score += Math.ceil(scrollAmount * speedMultiplier);
        if (speedMultiplier > 1) multiplierDisplay = 60; // frames to show badge
        // Score-to-coin: every 1000 points earns 1 coin (2 with Ice Pack)
        while (score >= nextCoinThreshold) {
            sessionCoins += playerData.ownedPacks.includes('icePack') ? 2 : 1;
            nextCoinThreshold += 1000;
        }

        platforms.forEach((p) => {
            p.y += scrollAmount;
            if (p.y > LH + 20) {
                recyclePlatform(p);
            }
        });

        // Ground and projectiles scroll with the world
        groundY += scrollAmount;
        projectiles.forEach((proj) => {
            proj.y += scrollAmount;
        });
    }

    // Fell off the bottom of the screen → game over (star power saves you)
    if (player.y > LH + player.height) {
        if (!player.isInvincible) triggerGameOver();
        return;
    }

    // Wall boundaries
    if (edgeSoundCooldown > 0) edgeSoundCooldown--;
    if (player.x >= LW - WALL_WIDTH - player.width) {
        player.x = LW - WALL_WIDTH - player.width;
        player.touchingRightWall = true;
        if (Math.abs(player.velX) > 1 && edgeSoundCooldown === 0) {
            playEdgeSound();
            edgeSoundCooldown = 20; // ~333 ms at 60 fps — prevents cam-mode spam
        }
        player.velX *= -0.2;
    } else if (player.x <= WALL_WIDTH) {
        player.x = WALL_WIDTH;
        player.touchingLeftWall = true;
        if (Math.abs(player.velX) > 1 && edgeSoundCooldown === 0) {
            playEdgeSound();
            edgeSoundCooldown = 20;
        }
        player.velX *= -0.2;
    }

    // Advance spin rotation while airborne
    if (player.isSpinning) {
        player.rotationAngle += (player.velX >= 0 ? 1 : -1) * 0.38;
    }

    // Ground collision — only while the ground is still on screen
    if (groundY <= LH && player.y >= groundY - player.height) {
        player.y = groundY - player.height;
        player.jumping = false;
        player.velY = 0;
        player.onGround = true;
        player.isSpinning = false;
        player.rotationAngle = 0;
        player.wallJumpUsed = false;
        if (!wasOnGround && combo > 0) {
            comboBreakTimer = 90;
            combo = 0;
            lastLandedWorldHeight = 22;
        }
    }

    // Platform collision + falling mechanic
    platforms.forEach((p) => {
        // Advance falling platforms
        if (p.falling) {
            p.fallVelY += 0.5;
            p.y += p.fallVelY;
            if (p.y > LH + 20) {
                recyclePlatform(p);
            }
            return;
        }

        const playerOnThis =
            player.x < p.x + p.width &&
            player.x + player.width > p.x &&
            player.y + player.height > p.y &&
            player.y + player.height < p.y + p.height + 2 &&
            player.velY >= 0;

        if (playerOnThis) {
            player.jumping = false;
            player.velY = 0;
            player.y = p.y - player.height;
            player.onGround = true;
            player.isSpinning = false;
            player.rotationAngle = 0;
            player.wallJumpUsed = false;

            if (!wasOnGround) {
                // World height: higher platform = larger number
                const worldH = totalScrolled + LH - p.y;
                if (worldH > lastLandedWorldHeight + 20) {
                    combo++;
                    if (combo > bestCombo) bestCombo = combo;
                    score += combo * 15; // combo landing bonus
                    lastLandedWorldHeight = worldH;
                    comboBreakTimer = 0;
                    if (combo % 2 === 0) playCharacterClip(); // voice on every other combo landing
                    // Play combo word sound when the tier changes
                    const { sound: _cs } = getComboTier(combo);
                    if (_cs !== lastComboSoundKey) {
                        lastComboSoundKey = _cs;
                        const _csKey = activeSfxPack ? `sfxpack_${_cs}` : _cs;
                        playSound(_csKey);
                    }
                } else {
                    if (combo > 0) comboBreakTimer = 90;
                    combo = 0;
                    lastLandedWorldHeight = worldH;
                }
            }

            if (p.floorNumber > highestFloor) highestFloor = p.floorNumber;

            p.standTimer++;
            if (p.standTimer >= 240) {
                // 4 seconds at 60 fps
                p.falling = true;
                p.fallVelY = 0;
            }
        } else {
            p.standTimer = 0;
        }
    });

    // Star pickup
    platforms.forEach((p) => {
        if (!p.star) return;
        const s = p.star;
        const sy = p.y - s.height;
        if (aabb(player.x, player.y, player.width, player.height, s.x, sy, s.width, s.height)) {
            player.isInvincible = true;
            player.invincibilityTimer = 360; // 6 seconds at 60 fps
            p.star = null;
        }
    });

    // Spring — directional: only trigger when falling onto it from above
    platforms.forEach((p) => {
        if (!p.spring) return;
        const sp = p.spring;
        const spTop = p.y - sp.height;
        const playerBottom = player.y + player.height;
        const horizontalOverlap = player.x < sp.x + sp.width && player.x + player.width > sp.x;
        const landingOnTop =
            player.velY > 0 &&
            !player.onGround &&
            playerBottom >= spTop &&
            playerBottom <= spTop + sp.height + 4;
        if (horizontalOverlap && landingOnTop) {
            player.velY = baseJump * 2; // double the normal jump force
            player.jumping = true;
            player.onGround = false;
            player.y = spTop - player.height; // snap above spring
            player.isInvincible = true;
            player.invincibilityTimer = 180; // 3 seconds at 60 fps
            p.spring = null; // single-use
        }
    });

    // Coin collection
    platforms.forEach((p) => {
        if (!p.coin) return;
        const c = p.coin;
        const cx = p.x + c.xOff;
        const cy = p.y - c.height - 2;
        if (aabb(player.x, player.y, player.width, player.height, cx, cy, c.width, c.height)) {
            const earned = playerData.ownedPacks.includes('icePack') ? 2 : 1;
            sessionCoins += earned;
            p.coin = null;
        }
    });

    updateEnemies();

    // ── Record frame for ghost replay ─────────────────────────
    let _rfi = 0;
    if (!player.isSpinning) {
        const _fd = charFrameData(selectedCharacter);
        if (player.touchingLeftWall || player.touchingRightWall) _rfi = _fd.length - 1;
        else if (player.jumping) _rfi = player.velY < 0 ? 4 : selectedCharacter === 'disco' ? 9 : 8;
        else if (Math.abs(player.velX) > 3) _rfi = [15, 16, 17, 18][player.animFrame % 4];
        else if (Math.abs(player.velX) > 0.5) _rfi = [1, 2, 3, 5][player.animFrame % 4];
        _rfi = Math.min(_rfi, _fd.length - 1);
    }
    runData.push({
        x: player.x,
        y: player.y,
        ts: totalScrolled,
        f: player.facing,
        s: player.isSpinning ? 1 : 0,
        r: player.rotationAngle,
        i: _rfi
    });

    // Advance ghost playback one physics tick
    if (loadedGhostData) ghostFrame++;
}

function updateEnemies() {
    platforms.forEach((p) => {
        if (!p.enemy || p.falling) return;
        const e = p.enemy;
        const ey = p.y - e.height;

        // Type 2: patrol left/right within platform bounds
        if (e.type === 2) {
            e.x += e.dir * 1.5;
            if (e.x <= p.x) {
                e.x = p.x;
                e.dir = 1;
            }
            if (e.x + e.width >= p.x + p.width) {
                e.x = p.x + p.width - e.width;
                e.dir = -1;
            }
        }

        // Type 3: fire at player's position
        if (e.type === 3) {
            e.fireTimer++;
            if (e.fireTimer >= ENEMY_FIRE_RATE) {
                e.fireTimer = 0;
                const ex = e.x + e.width / 2;
                const eyMid = ey + e.height / 2;
                const tx = player.x + player.width / 2;
                const ty = player.y + player.height / 2;
                const dx = tx - ex;
                const dy = ty - eyMid;
                const dist = Math.sqrt(dx * dx + dy * dy);
                if (dist > 0) {
                    const spd = 3;
                    projectiles.push({
                        x: ex - 3,
                        y: eyMid - 3,
                        velX: (dx / dist) * spd,
                        velY: (dy / dist) * spd,
                        width: 6,
                        height: 6
                    });
                }
            }
        }

        // Enemy body collision
        if (aabb(player.x, player.y, player.width, player.height, e.x, ey, e.width, e.height)) {
            if (player.isInvincible) {
                p.enemy = null; // star power kills the enemy
            } else {
                triggerGameOver();
            }
        }
    });

    // Update projectiles and check hits
    for (let i = projectiles.length - 1; i >= 0; i--) {
        const proj = projectiles[i];
        proj.x += proj.velX;
        proj.y += proj.velY;

        // Remove if out of bounds
        if (proj.x < WALL_WIDTH || proj.x > LW - WALL_WIDTH || proj.y < -20 || proj.y > LH + 20) {
            projectiles.splice(i, 1);
            continue;
        }

        // Projectile hits player
        if (
            aabb(
                player.x,
                player.y,
                player.width,
                player.height,
                proj.x,
                proj.y,
                proj.width,
                proj.height
            )
        ) {
            projectiles.splice(i, 1); // always remove the projectile
            if (!player.isInvincible) triggerGameOver();
        }
    }
}

// ── Sprite system ────────────────────────────────────────────

const sprites = {};
const platformSpriteCache = {};

function makeOffscreen(w, h) {
    const c = document.createElement('canvas');
    c.width = w;
    c.height = h;
    return c;
}

function makePlatformSprite(w, variant) {
    const bodyH = 14;
    const icicleH = variant === 3 ? 14 : variant === 2 ? 9 : 0;
    const totalH = bodyH + icicleH;
    const c = makeOffscreen(w, totalH);
    const p = c.getContext('2d');

    if (variant === 0) {
        // Stone — gray concrete with subtle grout lines
        const g = p.createLinearGradient(0, 0, 0, bodyH);
        g.addColorStop(0, '#e8eaf0');
        g.addColorStop(0.4, '#c8cce0');
        g.addColorStop(1, '#9098b0');
        p.fillStyle = g;
        p.fillRect(0, 0, w, bodyH);
        p.fillStyle = 'rgba(0,0,0,0.08)';
        for (let x = 18; x < w; x += 18) p.fillRect(x, 2, 1, bodyH - 2);
        p.fillRect(0, Math.floor(bodyH / 2), w, 1);
    } else if (variant === 1) {
        // Rainbow / candy — vibrant horizontal gradient (floors 31-60)
        const g = p.createLinearGradient(0, 0, w, 0);
        g.addColorStop(0, '#ff3355');
        g.addColorStop(0.18, '#ff8800');
        g.addColorStop(0.36, '#ffee00');
        g.addColorStop(0.54, '#44dd44');
        g.addColorStop(0.72, '#2288ff');
        g.addColorStop(1, '#cc44ff');
        p.fillStyle = g;
        p.fillRect(0, 3, w, bodyH - 3);
        // Shiny white top stripe
        p.fillStyle = 'rgba(255,255,255,0.78)';
        p.fillRect(0, 0, w, 4);
        // Slight inner reflection stripe
        p.fillStyle = 'rgba(255,255,255,0.22)';
        p.fillRect(0, 5, w, 2);
        // Bottom shadow
        p.fillStyle = 'rgba(0,0,0,0.28)';
        p.fillRect(0, bodyH - 3, w, 3);
    } else if (variant === 2) {
        // Snowy — stone body, snow top, icicles hanging below
        const g = p.createLinearGradient(0, 4, 0, bodyH);
        g.addColorStop(0, '#b0b8d0');
        g.addColorStop(1, '#7888a8');
        p.fillStyle = g;
        p.fillRect(0, 4, w, bodyH - 4);
        // Snow mound
        p.fillStyle = '#dde8ff';
        p.fillRect(0, 0, w, 5);
        p.fillStyle = 'rgba(255,255,255,0.9)';
        p.fillRect(0, 0, w, 2);
        // Icicles
        const num = Math.max(3, Math.floor(w / 16));
        const sp = w / num;
        for (let i = 0; i < num; i++) {
            const ix = sp * i + sp * 0.25;
            const iw = sp * 0.5;
            const ilen = 5 + Math.round(Math.sin(i * 1.7) * 2);
            p.fillStyle = '#b8d8f8';
            p.beginPath();
            p.moveTo(ix, bodyH);
            p.lineTo(ix + iw, bodyH);
            p.lineTo(ix + iw / 2, bodyH + ilen);
            p.closePath();
            p.fill();
            p.fillStyle = 'rgba(255,255,255,0.6)';
            p.fillRect(ix + 1, bodyH, 1, ilen - 2);
        }
    } else {
        // Deep ice — blue tinted, prominent icicles with drips
        const g = p.createLinearGradient(0, 4, 0, bodyH);
        g.addColorStop(0, '#88b0e0');
        g.addColorStop(1, '#4868b0');
        p.fillStyle = g;
        p.fillRect(0, 4, w, bodyH - 4);
        // Ice sheen
        p.fillStyle = 'rgba(200,240,255,0.25)';
        for (let x = 5; x < w; x += 12) p.fillRect(x, 5, 2, bodyH - 5);
        // Thick snow top
        p.fillStyle = '#c8e0ff';
        p.fillRect(0, 0, w, 5);
        p.fillStyle = 'rgba(255,255,255,0.95)';
        p.fillRect(0, 0, w, 2);
        // Big icicles with drip tips
        const num = Math.max(3, Math.floor(w / 12));
        const sp = w / num;
        for (let i = 0; i < num; i++) {
            const ix = sp * i + sp * 0.15;
            const iw = sp * 0.7;
            const ilen = 8 + Math.round(Math.sin(i * 0.9) * 3);
            p.fillStyle = '#80c4f0';
            p.beginPath();
            p.moveTo(ix, bodyH);
            p.lineTo(ix + iw, bodyH);
            p.lineTo(ix + iw / 2, bodyH + ilen);
            p.closePath();
            p.fill();
            p.fillStyle = 'rgba(255,255,255,0.65)';
            p.fillRect(ix + 1, bodyH, 2, ilen - 2);
            p.fillStyle = '#a8deff';
            p.beginPath();
            p.arc(ix + iw / 2, bodyH + ilen, 1.5, 0, Math.PI * 2);
            p.fill();
        }
    }

    // Shared: snow top highlight and bottom shadow
    p.fillStyle = variant < 2 ? 'rgba(255,255,255,0.92)' : 'rgba(255,255,255,0.7)';
    p.fillRect(0, 0, w, 3);
    p.fillStyle = 'rgba(0,0,0,0.22)';
    p.fillRect(0, bodyH - 2, w, 2);

    return c;
}

function getPlatformSprite(width, floorNumber) {
    const variant = floorNumber > 100 ? 3 : floorNumber > 60 ? 2 : floorNumber > 30 ? 1 : 0;
    const key = `${variant}_${Math.round(width)}`;
    if (!platformSpriteCache[key]) {
        platformSpriteCache[key] = makePlatformSprite(Math.round(width), variant);
    }
    return platformSpriteCache[key];
}

function makePlayerSprite(legMod, jumping) {
    const c = makeOffscreen(24, 30);
    const p = c.getContext('2d');

    // Back arm
    p.fillStyle = '#1e9932';
    p.fillRect(-1, 16, 4, 6);

    // Pants (animated legs)
    p.fillStyle = '#5a5228';
    if (!jumping) {
        p.fillRect(3, 21, 7, 7 + legMod);
        p.fillRect(12, 21, 7, 7 - legMod);
    } else {
        p.fillRect(2, 21, 7, 5);
        p.fillRect(13, 21, 7, 5);
    }

    // Shoes
    p.fillStyle = '#3a2010';
    if (!jumping) {
        p.fillRect(2, 27 + legMod, 9, 3);
        p.fillRect(11, 27 - legMod, 9, 3);
    } else {
        p.fillRect(1, 25, 9, 3);
        p.fillRect(12, 25, 9, 3);
    }

    // Sweater body
    p.fillStyle = '#22aa38';
    p.fillRect(3, 15, 16, 9);
    p.fillStyle = '#1a8a2c'; // darker bottom band
    p.fillRect(3, 22, 16, 2);
    // Sweater rib texture
    p.fillStyle = 'rgba(0,0,0,0.1)';
    for (let rx = 5; rx < 19; rx += 4) p.fillRect(rx, 15, 1, 9);

    // Crown logo on sweater (gold)
    p.fillStyle = '#ffcc00';
    p.fillRect(8, 18, 7, 2);
    p.fillRect(8, 16, 2, 3);
    p.fillRect(11, 15, 2, 4);
    p.fillRect(14, 16, 2, 3);

    // Front arm
    p.fillStyle = '#22aa38';
    p.fillRect(19, 16, 4, 6);

    // Head (round, peach skin)
    p.fillStyle = '#f5a060';
    p.beginPath();
    p.arc(11, 16, 7, 0, Math.PI * 2);
    p.fill();

    // Hat dome (blue beanie covers top half of head)
    p.fillStyle = '#2255cc';
    p.beginPath();
    p.arc(11, 9, 9, Math.PI, 0);
    p.fill();
    p.fillRect(2, 9, 18, 6);

    // Hat highlight
    p.fillStyle = 'rgba(130,170,255,0.22)';
    p.beginPath();
    p.arc(8, 7, 4, Math.PI * 1.1, Math.PI * 1.85);
    p.fill();

    // Hat lower band
    p.fillStyle = '#3366dd';
    p.fillRect(2, 12, 18, 3);

    // Paw badge on hat
    p.fillStyle = '#ffcc44';
    p.beginPath();
    p.arc(6, 13, 2, 0, Math.PI * 2);
    p.fill();
    p.fillStyle = '#cc8800';
    p.fillRect(5, 10, 1, 1);
    p.fillRect(7, 10, 1, 1);

    // Rosy cheeks
    p.fillStyle = 'rgba(220,80,40,0.22)';
    p.beginPath();
    p.arc(5, 17, 2.5, 0, Math.PI * 2);
    p.fill();
    p.beginPath();
    p.arc(17, 17, 2.5, 0, Math.PI * 2);
    p.fill();

    // Eye (right side — sprite always faces right; flipped at draw time for left)
    p.fillStyle = '#1a1a1a';
    p.fillRect(14, 14, 2, 2);
    p.fillStyle = 'rgba(255,255,255,0.7)';
    p.fillRect(15, 14, 1, 1);

    // Big Harold grin
    p.strokeStyle = '#b05020';
    p.lineWidth = 1.2;
    p.beginPath();
    p.arc(11, 17, 3.5, 0.15, Math.PI - 0.15);
    p.stroke();
    // Tooth whites
    p.fillStyle = '#ffffff';
    p.fillRect(9, 17, 5, 2);

    return c;
}

function makeGoblinSprite() {
    const c = makeOffscreen(16, 18);
    const p = c.getContext('2d');

    // Ice crystal hat (pointy)
    p.fillStyle = '#88ccff';
    p.beginPath();
    p.moveTo(8, 0);
    p.lineTo(4, 6);
    p.lineTo(12, 6);
    p.closePath();
    p.fill();
    // Hat shine
    p.fillStyle = 'rgba(255,255,255,0.55)';
    p.fillRect(7, 0, 2, 5);
    p.fillStyle = '#ffffff';
    p.fillRect(8, 1, 1, 1);
    // Hat base
    p.fillStyle = '#60aaee';
    p.fillRect(3, 5, 10, 3);

    // Body (squat, icy blue)
    p.fillStyle = '#3377bb';
    p.fillRect(2, 7, 12, 8);
    p.fillRect(1, 9, 14, 5);
    // Body highlight
    p.fillStyle = 'rgba(255,255,255,0.2)';
    p.fillRect(2, 7, 12, 3);
    // Body shadow sides
    p.fillStyle = 'rgba(0,0,0,0.15)';
    p.fillRect(2, 7, 2, 8);
    p.fillRect(12, 7, 2, 8);

    // Eyes (angry yellow slits)
    p.fillStyle = '#ffee00';
    p.fillRect(3, 9, 4, 3);
    p.fillRect(9, 9, 4, 3);
    p.fillStyle = '#000';
    p.fillRect(4, 10, 2, 2);
    p.fillRect(10, 10, 2, 2);
    // Angry brows
    p.fillStyle = '#1a4488';
    p.fillRect(3, 8, 5, 1);
    p.fillRect(8, 8, 5, 1);

    // Fangs (white)
    p.fillStyle = '#ffffff';
    p.fillRect(5, 14, 2, 3);
    p.fillRect(9, 14, 2, 3);

    // Feet/base
    p.fillStyle = '#225599';
    p.fillRect(2, 15, 5, 3);
    p.fillRect(9, 15, 5, 3);

    return c;
}

function makeBatSprite(wingsDown) {
    const c = makeOffscreen(20, 16);
    const p = c.getContext('2d');

    // Wings
    p.fillStyle = '#a8c8e8';
    if (!wingsDown) {
        // Wings spread outward
        p.fillRect(0, 4, 5, 6);
        p.fillRect(15, 4, 5, 6);
        p.fillRect(1, 2, 3, 4);
        p.fillRect(16, 2, 3, 4);
    } else {
        // Wings angled down
        p.fillRect(0, 8, 5, 5);
        p.fillRect(15, 8, 5, 5);
        p.fillRect(1, 10, 3, 4);
        p.fillRect(16, 10, 3, 4);
    }
    // Wing membrane highlight
    p.fillStyle = 'rgba(255,255,255,0.22)';
    if (!wingsDown) {
        p.fillRect(1, 4, 2, 5);
        p.fillRect(17, 4, 2, 5);
    } else {
        p.fillRect(1, 8, 2, 4);
        p.fillRect(17, 8, 2, 4);
    }

    // Body (pale white-blue)
    p.fillStyle = '#c8e0f8';
    p.fillRect(5, 4, 10, 10);
    p.fillRect(4, 6, 12, 7);
    // Body highlight
    p.fillStyle = 'rgba(255,255,255,0.25)';
    p.fillRect(5, 4, 10, 3);

    // Big round eyes
    p.fillStyle = '#ffffff';
    p.fillRect(6, 6, 4, 4);
    p.fillRect(10, 6, 4, 4);
    p.fillStyle = '#002244';
    p.fillRect(7, 7, 2, 2);
    p.fillRect(11, 7, 2, 2);
    // Eye shine
    p.fillStyle = '#ffffff';
    p.fillRect(7, 7, 1, 1);
    p.fillRect(11, 7, 1, 1);

    // Tiny fangs
    p.fillStyle = '#ffffff';
    p.fillRect(8, 12, 1, 2);
    p.fillRect(11, 12, 1, 2);

    // Ears
    p.fillStyle = '#b0cce8';
    p.fillRect(5, 2, 3, 3);
    p.fillRect(12, 2, 3, 3);

    return c;
}

function makeWizardSprite() {
    // Wizard base — iris is drawn dynamically to track the player
    const c = makeOffscreen(18, 20);
    const p = c.getContext('2d');

    // Robe (purple)
    p.fillStyle = '#6600aa';
    p.fillRect(3, 8, 12, 12);
    p.fillRect(2, 11, 14, 7);
    // Robe highlight
    p.fillStyle = 'rgba(255,255,255,0.12)';
    p.fillRect(3, 8, 4, 12);
    // Robe bottom trim
    p.fillStyle = '#440077';
    p.fillRect(2, 18, 14, 2);
    // Robe magic sparkles
    p.fillStyle = '#cc88ff';
    p.fillRect(4, 12, 1, 1);
    p.fillRect(8, 16, 1, 1);
    p.fillRect(12, 11, 1, 1);

    // Pointed hat (dark purple)
    p.fillStyle = '#440077';
    p.fillRect(4, 4, 10, 5);
    p.beginPath();
    p.moveTo(9, 0);
    p.lineTo(4, 5);
    p.lineTo(14, 5);
    p.closePath();
    p.fill();
    // Hat highlight
    p.fillStyle = 'rgba(180,100,255,0.3)';
    p.fillRect(9, 0, 3, 4);
    // Star on hat
    p.fillStyle = '#ffdd00';
    p.fillRect(8, 1, 2, 1);
    p.fillRect(7, 2, 4, 1);
    p.fillRect(8, 3, 2, 1);

    // Face
    p.fillStyle = '#c8a070';
    p.fillRect(5, 5, 8, 5);

    // Large eye sclera (iris drawn dynamically each frame)
    p.fillStyle = '#ffffff';
    p.beginPath();
    p.arc(9, 7, 3, 0, Math.PI * 2);
    p.fill();

    // Staff
    p.fillStyle = '#8855aa';
    p.fillRect(15, 6, 2, 14);
    // Staff orb glow
    p.fillStyle = 'rgba(100,200,255,0.35)';
    p.beginPath();
    p.arc(16, 5, 4, 0, Math.PI * 2);
    p.fill();
    // Staff orb core
    p.fillStyle = '#88eeff';
    p.beginPath();
    p.arc(16, 5, 3, 0, Math.PI * 2);
    p.fill();
    p.fillStyle = 'rgba(255,255,255,0.65)';
    p.beginPath();
    p.arc(15, 4, 1.5, 0, Math.PI * 2);
    p.fill();

    return c;
}

function makeProjectileSprite() {
    const c = makeOffscreen(10, 10);
    const p = c.getContext('2d');
    // Outer glow
    p.fillStyle = 'rgba(100,200,255,0.35)';
    p.beginPath();
    p.arc(5, 5, 5, 0, Math.PI * 2);
    p.fill();
    // Ice diamond
    p.fillStyle = '#90d8ff';
    p.beginPath();
    p.moveTo(5, 0);
    p.lineTo(9, 5);
    p.lineTo(5, 10);
    p.lineTo(1, 5);
    p.closePath();
    p.fill();
    // Inner lighter diamond
    p.fillStyle = '#c8f0ff';
    p.beginPath();
    p.moveTo(5, 2);
    p.lineTo(8, 5);
    p.lineTo(5, 8);
    p.lineTo(2, 5);
    p.closePath();
    p.fill();
    // Highlight
    p.fillStyle = '#ffffff';
    p.fillRect(4, 1, 2, 3);
    return c;
}

function initSprites() {
    // 0. Graffiti HUD digits 0-9
    // 1. Background brick tile (78 × 28) — tiled across play area
    const bgTile = makeOffscreen(78, 28);
    {
        const p = bgTile.getContext('2d');
        const bw = 38,
            bh = 13;
        p.fillStyle = '#1e2230';
        p.fillRect(0, 0, 78, 28);
        for (let row = 0; row < 3; row++) {
            const by = row * bh;
            const offset = row % 2 === 0 ? 0 : Math.floor(bw / 2);
            for (let col = -1; col < 4; col++) {
                const bx = col * bw + offset;
                p.fillStyle = (row + col) % 2 === 0 ? '#333748' : '#2d3242';
                p.fillRect(bx + 1, by + 1, bw - 2, bh - 2);
                p.fillStyle = 'rgba(255,255,255,0.05)';
                p.fillRect(bx + 1, by + 1, bw - 2, 2);
                p.fillStyle = 'rgba(0,0,0,0.12)';
                p.fillRect(bx + 1, by + bh - 3, bw - 2, 2);
            }
        }
    }
    sprites.bgTile = bgTile;

    // 2. Wall brick tile (38 × 32)
    const wallTile = makeOffscreen(38, 32);
    {
        const p = wallTile.getContext('2d');
        const bw = 36,
            bh = 15;
        p.fillStyle = '#141620';
        p.fillRect(0, 0, 38, 32);
        for (let row = 0; row < 3; row++) {
            const by = row * bh;
            const offset = row % 2 === 0 ? 0 : Math.floor(bw / 2);
            for (let col = -1; col < 3; col++) {
                const bx = col * bw + offset;
                p.fillStyle = (row + col) % 2 === 0 ? '#242838' : '#202432';
                p.fillRect(bx + 1, by + 1, bw - 2, bh - 2);
                p.fillStyle = 'rgba(255,255,255,0.04)';
                p.fillRect(bx + 1, by + 1, bw - 2, 2);
            }
        }
    }
    sprites.wallTile = wallTile;

    // 3. Ground slab — full canvas width
    const ground = makeOffscreen(LW, 22);
    {
        const p = ground.getContext('2d');
        p.fillStyle = '#606878';
        p.fillRect(0, 0, LW, 22);
        const gg = p.createLinearGradient(0, 0, 0, 22);
        gg.addColorStop(0, '#e8eaf0');
        gg.addColorStop(0.35, '#c8cce0');
        gg.addColorStop(1, '#9098b0');
        p.fillStyle = gg;
        p.fillRect(0, 0, LW, 22);
        p.fillStyle = 'rgba(255,255,255,0.92)';
        p.fillRect(0, 0, LW, 3);
        p.fillStyle = 'rgba(0,0,0,0.25)';
        p.fillRect(0, 20, LW, 2);
    }
    sprites.ground = ground;

    // 4. Player sprites (idle, walk0, walk1, jump) — all facing right
    sprites.playerIdle = makePlayerSprite(0, false);
    sprites.playerWalk0 = makePlayerSprite(1, false);
    sprites.playerWalk1 = makePlayerSprite(-1, false);
    sprites.playerJump = makePlayerSprite(0, true);

    // 5. Enemy sprites
    sprites.enemyGoblin = makeGoblinSprite(); // type 1: stationary ice goblin
    sprites.enemyBatA = makeBatSprite(false); // type 2: bat wings out
    sprites.enemyBatB = makeBatSprite(true); // type 2: bat wings down
    sprites.enemyWizard = makeWizardSprite(); // type 3: frost wizard

    // 6. Projectile (ice shard)
    sprites.projectile = makeProjectileSprite();
}

// ── Draw helpers ────────────────────────────────────────────

function drawBackground() {
    const _altBg = activeBgPack && imgBgBrickAlt.complete && imgBgBrickAlt.naturalWidth > 0;
    const src = _altBg
        ? imgBgBrickAlt
        : imgBgBrick.complete && imgBgBrick.naturalWidth > 0
          ? imgBgBrick
          : sprites.bgTile;
    const tw = src.width;
    const th = src.height;
    const cols = Math.ceil(LW / tw) + 1;
    const rows = Math.ceil(LH / th) + 1;
    for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
            ctx.drawImage(src, c * tw, r * th);
        }
    }
}

function drawWalls() {
    // Walls use the same background tile — no separate dark overlay
}

function drawGround() {
    if (groundY >= LH) return;
    ctx.drawImage(sprites.ground, 0, groundY);
}

function drawPlatform(p) {
    const warning = !p.falling && p.standTimer > 120;
    const shakeX = warning ? Math.sin(Date.now() / 40) * ((p.standTimer - 120) / 30) : 0;
    const dx = Math.round(p.x + shakeX);
    const dy = Math.round(p.y);

    // Platform sprite from sprite sheet
    const _altPlat =
        activePlatformPack && imgPlatformsAlt.complete && imgPlatformsAlt.naturalWidth > 0;
    const _platSheet = _altPlat ? imgPlatformsAlt : imgPlatforms;
    if (_platSheet.complete && _platSheet.naturalWidth > 0) {
        const type = getPlatformType(p.floorNumber);
        const [sy, sh, renderH] = PLATFORM_SPRITES[type];
        ctx.drawImage(_platSheet, 0, sy, 48, sh, dx, dy, Math.round(p.width), renderH);
    } else {
        const spr = getPlatformSprite(p.width, p.floorNumber);
        ctx.drawImage(spr, dx, dy);
    }

    // Warning red overlay when about to fall
    if (warning) {
        const warnRatio = (p.standTimer - 120) / 120;
        ctx.fillStyle = `rgba(220,40,20,${warnRatio * 0.45})`;
        ctx.fillRect(dx, dy, p.width, p.height);
    }

    // Milestone crate every 10 floors (inline with platform)
    if (p.floorNumber % 10 === 0) {
        const cw = 24,
            ch = p.height;
        const cx2 = dx + p.width / 2 - cw / 2;
        const cy = dy;
        ctx.fillStyle = '#a0622a';
        ctx.fillRect(cx2, cy, cw, ch);
        ctx.fillStyle = '#c07838';
        ctx.fillRect(cx2, cy, cw, 3);
        ctx.fillStyle = 'rgba(0,0,0,0.2)';
        ctx.fillRect(cx2, cy + 7, cw, 1);
        ctx.fillStyle = '#7a4a18';
        ctx.fillRect(cx2, cy, 3, ch);
        ctx.fillRect(cx2 + cw - 3, cy, 3, ch);
        const label = String(p.floorNumber);
        const cfsize = label.length > 2 ? 6 : 8;
        ctx.font = `bold ${cfsize}px "Press Start 2P", monospace`;
        ctx.fillStyle = '#ffe8a0';
        ctx.strokeStyle = '#3a2000';
        ctx.lineWidth = 2;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'top';
        ctx.strokeText(label, cx2 + cw / 2, cy + 2);
        ctx.fillText(label, cx2 + cw / 2, cy + 2);
    }
}

function drawPlayer() {
    const px = Math.round(player.x);
    const py = Math.round(player.y);
    const f = player.facing;

    const img = charImg(selectedCharacter);
    const frameData = charFrameData(selectedCharacter);
    const imgW = charSheetW(selectedCharacter);

    // Universal state → frame index mapping (all characters share the same layout)
    let frameIdx = 0;
    const fallFrame = selectedCharacter === 'disco' ? 9 : 8;
    const lastFrame = frameData.length - 1;
    if (player.touchingLeftWall || player.touchingRightWall) {
        frameIdx = lastFrame;
    } else if (player.jumping) {
        frameIdx = player.velY < 0 ? 4 : fallFrame;
    } else if (Math.abs(player.velX) > 3) {
        frameIdx = [15, 16, 17, 18][player.animFrame % 4];
    } else if (Math.abs(player.velX) > 0.5) {
        frameIdx = [1, 2, 3, 5][player.animFrame % 4];
    }
    frameIdx = Math.min(frameIdx, lastFrame);
    const [sy, sh] = frameData[frameIdx];

    // Ground shadow
    ctx.fillStyle = 'rgba(0,0,0,0.2)';
    ctx.beginPath();
    ctx.ellipse(px + player.width / 2, py + player.height + 1, 9, 3, 0, 0, Math.PI * 2);
    ctx.fill();

    // ── Star trail (invincibility effect) ─────────────────────
    if (starTrailParticles.length > 0 && imgStarPickup.complete && imgStarPickup.naturalWidth > 0) {
        const sz = 12;
        const offX = Math.round(player.width / 2 - sz / 2);
        const offY = Math.round(player.height / 2 - sz / 2);
        for (let i = 0; i < starTrailParticles.length; i++) {
            const t = starTrailParticles[i];
            // In last 2 s blink the trail to signal expiry
            const blinkRate = player.invincibilityTimer < 120 ? 6 : 0;
            if (blinkRate > 0 && Math.floor(updateTick / blinkRate) % 2 === 0) continue;
            ctx.globalAlpha = t.alpha;
            ctx.drawImage(imgStarPickup, Math.round(t.x + offX), Math.round(t.y + offY), sz, sz);
        }
        ctx.globalAlpha = 1;
    }

    if (img.complete && img.naturalWidth > 0) {
        const dw = player.width;
        const dh = player.height;
        ctx.save();
        const spinImg = charSpinImg(selectedCharacter);
        const spinFrames = charSpinFrames(selectedCharacter);
        const spinW = charSpinW(selectedCharacter);
        if (player.isSpinning && spinImg.complete && spinImg.naturalWidth > 0) {
            const spinFrame = Math.floor(Math.abs(player.rotationAngle) / (Math.PI / 2)) % 4;
            if (selectedCharacter === 'harold') {
                // Harold: strip — 4 × 36px rows
                ctx.drawImage(
                    spinImg,
                    0,
                    spinFrame * 36,
                    spinW,
                    36,
                    px + dw / 2 - spinW / 2,
                    py + dh / 2 - 18,
                    spinW,
                    36
                );
            } else if (spinFrames) {
                const [ssy, ssh] = spinFrames[spinFrame];
                ctx.drawImage(
                    spinImg,
                    0,
                    ssy,
                    spinW,
                    ssh,
                    px + dw / 2 - spinW / 2,
                    py + dh / 2 - ssh / 2,
                    spinW,
                    ssh
                );
            }
        } else if (player.isSpinning) {
            // Fallback: rotate the jump frame
            ctx.translate(px + dw / 2, py + dh / 2);
            ctx.rotate(player.rotationAngle);
            if (f === 1) ctx.scale(-1, 1);
            ctx.drawImage(img, 0, sy, imgW, sh, -dw / 2, -dh / 2, dw, dh);
        } else {
            // Normal draw — sprites face LEFT, flip for facing RIGHT
            if (f === 1) {
                ctx.translate(px + dw, py);
                ctx.scale(-1, 1);
                ctx.drawImage(img, 0, sy, imgW, sh, 0, 0, dw, dh);
            } else {
                ctx.drawImage(img, 0, sy, imgW, sh, px, py, dw, dh);
            }
        }
        ctx.restore();
    } else {
        // Fallback while image loads
        const spr = player.jumping
            ? sprites.playerJump
            : Math.abs(player.velX) > 0.5
              ? player.animFrame === 0
                  ? sprites.playerWalk0
                  : sprites.playerWalk1
              : sprites.playerIdle;
        if (player.isSpinning) {
            ctx.save();
            ctx.translate(px + spr.width / 2, py + spr.height / 2);
            ctx.rotate(player.rotationAngle);
            ctx.drawImage(spr, -spr.width / 2, -spr.height / 2);
            ctx.restore();
        } else if (f === -1) {
            ctx.save();
            ctx.translate(px + spr.width, py);
            ctx.scale(-1, 1);
            ctx.drawImage(spr, 0, 0);
            ctx.restore();
        } else {
            ctx.drawImage(spr, px, py);
        }
    }
}

function drawCoin(p) {
    if (!p.coin) return;
    const c = p.coin;
    const cx = Math.round(p.x + c.xOff + c.width / 2);
    const cy = Math.round(p.y - c.height - 2 + c.height / 2 + Math.sin(Date.now() / 500) * 2);
    const r = c.width / 2;
    ctx.save();
    ctx.shadowColor = '#ffcc00';
    ctx.shadowBlur = 6;
    // Coin body
    ctx.fillStyle = '#ffd700';
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.fill();
    // Inner ring
    ctx.strokeStyle = '#cc8800';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(cx, cy, r - 2, 0, Math.PI * 2);
    ctx.stroke();
    // $ symbol
    ctx.fillStyle = '#995500';
    ctx.font = 'bold 8px monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.shadowBlur = 0;
    ctx.fillText('$', cx, cy + 1);
    ctx.restore();
}

function drawStarPowerup(p) {
    if (!p.star) return;
    const s = p.star;
    const sy = p.y - s.height;
    const bob = Math.sin(Date.now() / 400) * 2;
    ctx.save();
    ctx.shadowColor = '#ffdd00';
    ctx.shadowBlur = 10;
    if (imgStarPickup.complete && imgStarPickup.naturalWidth > 0) {
        ctx.drawImage(imgStarPickup, Math.round(s.x), Math.round(sy + bob), s.width, s.height);
    } else {
        // Fallback: simple yellow circle
        ctx.fillStyle = '#ffdd00';
        ctx.beginPath();
        ctx.arc(
            Math.round(s.x + s.width / 2),
            Math.round(sy + s.height / 2 + bob),
            s.width / 2,
            0,
            Math.PI * 2
        );
        ctx.fill();
    }
    ctx.restore();
}

function drawSpring(p) {
    if (!p.spring) return;
    const sp = p.spring;
    const sx = Math.round(sp.x);
    const sy = Math.round(p.y - sp.height);
    const w = sp.width;
    const h = sp.height;

    ctx.save();
    ctx.shadowColor = '#00ff88';
    ctx.shadowBlur = 6;

    // Base plate (dark green rectangle)
    ctx.fillStyle = '#1a7a40';
    ctx.fillRect(sx - 1, sy + h - 3, w + 2, 3);

    // Coil — 3 zigzag bands
    const coilH = h - 3;
    const bands = 3;
    const bandH = coilH / bands;
    ctx.strokeStyle = '#22cc66';
    ctx.lineWidth = 2;
    ctx.lineJoin = 'round';
    ctx.beginPath();
    for (let i = 0; i < bands; i++) {
        const top = sy + i * bandH;
        const mid = top + bandH / 2;
        const bot = top + bandH;
        if (i === 0) ctx.moveTo(sx, bot);
        ctx.lineTo(sx + w, mid);
        ctx.lineTo(sx, top);
    }
    ctx.stroke();

    // Top cap
    ctx.fillStyle = '#55ffaa';
    ctx.fillRect(sx - 1, sy, w + 2, 3);

    ctx.restore();
}

// Returns {label, color, sound} for the current combo count
function getComboTier(n) {
    if (n >= 50) return { label: 'UNBELIEVABLE!', color: '#00ffff', sound: 'unbelievable' };
    if (n >= 35) return { label: 'SWEET!', color: '#ff5500', sound: 'sweet' };
    if (n >= 25) return { label: 'EXTREME!', color: '#cc00ff', sound: 'extreme' };
    if (n >= 17) return { label: 'FANTASTIC!', color: '#ff44cc', sound: 'fantastic' };
    if (n >= 11) return { label: 'AMAZING!', color: '#ff0088', sound: 'amazing' };
    if (n >= 7) return { label: 'SUPER!', color: '#0088ff', sound: 'super' };
    if (n >= 4) return { label: 'GREAT!', color: '#00dd88', sound: 'great' };
    if (n >= 2) return { label: 'WOW!', color: '#ffdd00', sound: 'wow' };
    return { label: 'GOOD!', color: '#ff8800', sound: 'good' };
}

function drawHUD() {
    const cx = LW / 2;

    // ── HUD bar dimensions (based on Bangers text sizes) ──────
    const NUM_SIZE = 36; // font size for score/floor numbers
    const numBaseline = NUM_SIZE + 4; // y baseline for numbers
    const hudH = numBaseline + 18; // total bar height (number + label + padding)
    ctx.fillStyle = 'rgba(0, 0, 18, 0.45)';
    ctx.fillRect(0, 0, LW, hudH);

    // Shared helper: draw a Bangers number with black outline + ice-blue fill
    function drawHudNum(str, x, align) {
        ctx.save();
        ctx.font = `${NUM_SIZE}px Bangers, Impact, monospace`;
        ctx.textAlign = align;
        ctx.textBaseline = 'alphabetic';
        // black drop shadow
        ctx.fillStyle = '#000';
        ctx.fillText(str, x + 2, numBaseline + 2);
        // heavy black outline
        ctx.lineWidth = 6;
        ctx.strokeStyle = '#000';
        ctx.lineJoin = 'round';
        ctx.strokeText(str, x, numBaseline);
        // ice-blue gradient fill
        const g = ctx.createLinearGradient(0, numBaseline - NUM_SIZE, 0, numBaseline);
        g.addColorStop(0, '#ddf4ff');
        g.addColorStop(0.5, '#44bbff');
        g.addColorStop(1, '#0066dd');
        ctx.fillStyle = g;
        ctx.fillText(str, x, numBaseline);
        ctx.restore();
    }

    // ── Score — top-right ─────────────────────────────────────
    drawHudNum(String(score), LW - WALL_WIDTH - 4, 'right');
    drawGraffitiLabel('SCORE', LW - WALL_WIDTH - 4, numBaseline + 2, 'right');

    // ── Floor — top-left ──────────────────────────────────────
    drawHudNum(String(highestFloor), WALL_WIDTH + 4, 'left');
    drawGraffitiLabel('FLOOR', WALL_WIDTH + 4, numBaseline + 2, 'left');

    // ── Coin counter — center ──────────────────────────────────
    if (sessionCoins > 0) {
        ctx.save();
        ctx.font = `${NUM_SIZE * 0.65}px Bangers, Impact, monospace`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'alphabetic';
        ctx.fillStyle = '#000';
        ctx.fillText(`$ ${sessionCoins}`, LW / 2 + 1, numBaseline - 6);
        ctx.lineWidth = 4;
        ctx.strokeStyle = '#000';
        ctx.lineJoin = 'round';
        ctx.strokeText(`$ ${sessionCoins}`, LW / 2, numBaseline - 6);
        const cg = ctx.createLinearGradient(0, numBaseline - NUM_SIZE * 0.65, 0, numBaseline);
        cg.addColorStop(0, '#fff8c0');
        cg.addColorStop(0.5, '#ffd700');
        cg.addColorStop(1, '#cc8800');
        ctx.fillStyle = cg;
        ctx.fillText(`$ ${sessionCoins}`, LW / 2, numBaseline - 6);
        ctx.restore();
    }

    // ── Combo display — graffiti-style labels ─────────────────
    const comboY = hudH + 20; // below the HUD bar so it never overlaps

    if (comboBreakTimer > 0) {
        const alpha = comboBreakTimer / 90;
        const scale = 1 + (1 - alpha) * 0.35;
        ctx.save();
        ctx.globalAlpha = alpha;
        ctx.translate(cx, comboY);
        ctx.scale(scale, scale);
        ctx.font = '22px Bangers, Impact, monospace';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'alphabetic';
        ctx.lineJoin = 'round';
        // Hard black drop shadow
        ctx.fillStyle = '#000';
        ctx.fillText('COMBO BREAK!', 3, 3);
        // Heavy black outline
        ctx.lineWidth = 6;
        ctx.strokeStyle = '#000';
        ctx.strokeText('COMBO BREAK!', 0, 0);
        // Red fill
        ctx.fillStyle = '#ff3322';
        ctx.fillText('COMBO BREAK!', 0, 0);
        ctx.restore();
    } else if (combo >= 2) {
        const { label, color: col } = getComboTier(combo);
        const pulse = 1 + Math.sin(Date.now() / 120) * 0.06;
        ctx.save();
        ctx.translate(cx, comboY);
        ctx.scale(pulse, pulse);
        ctx.font = '28px Bangers, Impact, monospace';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'alphabetic';
        ctx.lineJoin = 'round';
        // Hard black drop shadow
        ctx.fillStyle = '#000';
        ctx.fillText(label, 4, 4);
        // Heavy black outline
        ctx.lineWidth = 7;
        ctx.strokeStyle = '#000';
        ctx.strokeText(label, 0, 0);
        // Combo-colour fill
        ctx.fillStyle = col;
        ctx.fillText(label, 0, 0);
        // Measure width for digit placement while font is still active
        const halfLabelW = (ctx.measureText(label).width * pulse) / 2;
        ctx.restore();
        // Combo count — Bangers text, same baseline as the combo word
        ctx.save();
        ctx.font = '28px Bangers, Impact, monospace';
        ctx.textAlign = 'left';
        ctx.textBaseline = 'alphabetic';
        ctx.lineJoin = 'round';
        const numStr = String(combo);
        const numX = cx + halfLabelW + 8;
        // black drop shadow
        ctx.fillStyle = '#000';
        ctx.fillText(numStr, numX + 2, comboY + 2);
        // heavy black outline
        ctx.lineWidth = 6;
        ctx.strokeStyle = '#000';
        ctx.strokeText(numStr, numX, comboY);
        // white fill
        ctx.fillStyle = '#ffffff';
        ctx.fillText(numStr, numX, comboY);
        ctx.restore();
    }
}

function drawEnemy(e, ey) {
    const ex = Math.round(e.x);
    const ry = Math.round(ey);

    if (e.type === 1) {
        // Ice goblin — stationary
        ctx.drawImage(sprites.enemyGoblin, ex, ry);
    } else if (e.type === 2) {
        // Snow bat — alternating wing animation via time
        const batSpr =
            Math.floor(Date.now() / 180) % 2 === 0 ? sprites.enemyBatA : sprites.enemyBatB;
        if (e.dir < 0) {
            ctx.save();
            ctx.translate(ex + e.width, ry);
            ctx.scale(-1, 1);
            ctx.drawImage(batSpr, 0, 0);
            ctx.restore();
        } else {
            ctx.drawImage(batSpr, ex, ry);
        }
    } else if (e.type === 3) {
        // Frost wizard — base sprite + dynamic tracking iris
        ctx.drawImage(sprites.enemyWizard, ex, ry);
        // Dynamic iris that tracks the player
        const eyeCx = ex + 9;
        const eyeCy = ry + 7;
        const dx = player.x + player.width / 2 - eyeCx;
        const dy = player.y + player.height / 2 - eyeCy;
        const dist = Math.sqrt(dx * dx + dy * dy) || 1;
        const ix = eyeCx + (dx / dist) * 2;
        const iy = eyeCy + (dy / dist) * 2;
        ctx.fillStyle = '#cc00ff';
        ctx.beginPath();
        ctx.arc(ix, iy, 2, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = '#000';
        ctx.beginPath();
        ctx.arc(ix, iy, 1, 0, Math.PI * 2);
        ctx.fill();
    }
}

function drawProjectiles() {
    projectiles.forEach((proj) => {
        ctx.drawImage(sprites.projectile, Math.round(proj.x - 2), Math.round(proj.y - 2));
    });
}

// ── Draw a single stat row with separator line ───────────────
function drawStatRow(y, label, value) {
    const cx = LW / 2;

    // Label
    ctx.textAlign = 'center';
    ctx.textBaseline = 'alphabetic';
    ctx.font = '15px Bangers, Impact, monospace';
    ctx.fillStyle = '#88aacc';
    ctx.fillText(label, cx, y);

    // Value — hard black drop shadow then white fill
    ctx.font = '28px Bangers, Impact, monospace';
    ctx.fillStyle = '#000';
    ctx.fillText(value, cx + 2, y + 24);
    ctx.fillStyle = '#ffffff';
    ctx.fillText(value, cx, y + 22);
}

// ── Draw a styled button, store bounds for hit-testing ────────
function drawGoButton(key, label, cx, y, w, h) {
    const bx = cx - w / 2;
    const hovered = goButtons.hovered === key;
    const pressed = goButtons.pressed === key;

    // Physical press: shift button down and shrink shadow when pressed
    const pushY = pressed ? 3 : 0;
    const shadowSize = pressed ? 1 : 4;

    // Hard flat black shadow (chunky block offset)
    ctx.fillStyle = '#000';
    ctx.fillRect(bx + shadowSize, y + shadowSize + pushY, w, h);

    // Button body — flat colour, no gradient
    ctx.fillStyle = hovered ? '#5577cc' : '#334488';
    ctx.fillRect(bx, y + pushY, w, h);

    // Border
    ctx.strokeStyle = hovered ? '#ffffff' : '#aabbdd';
    ctx.lineWidth = 2;
    ctx.strokeRect(bx, y + pushY, w, h);

    // Label — split 'ICON  TEXT' so the text part is truly centered
    ctx.font = '16px Bangers, Impact, monospace';
    ctx.fillStyle = '#ffffff';
    const parts = label.split(/\s{2,}/);
    const icon = parts.length > 1 ? parts[0] : '';
    const text = parts.length > 1 ? parts[1] : label;
    ctx.textBaseline = 'alphabetic';
    const ref = ctx.measureText(text || '|');
    const textY =
        y + pushY + h / 2 + (ref.actualBoundingBoxAscent - ref.actualBoundingBoxDescent) / 2;
    const textW = ctx.measureText(text).width;
    const iconW = icon ? ctx.measureText(icon).width + 8 : 0;
    const blockX = cx - (iconW + textW) / 2;
    ctx.textAlign = 'left';
    // Hard text shadow
    ctx.fillStyle = '#000';
    if (icon) ctx.fillText(icon, blockX + 1, textY + 1);
    ctx.fillText(text, blockX + iconW + 1, textY + 1);
    ctx.fillStyle = '#ffffff';
    if (icon) ctx.fillText(icon, blockX, textY);
    ctx.fillText(text, blockX + iconW, textY);

    // Store bounds for hit-testing (always at original y, unaffected by push animation)
    goButtons[key] = { x: bx, y, w, h };
}

function drawGameOver() {
    if (showLeaderboard) {
        drawLeaderboard();
        return;
    }

    const cx = LW / 2;
    const panelX = WALL_WIDTH + 8;
    const panelW = PLAY_WIDTH - 16;
    const panelY = 62;
    const panelH = 448;

    // Backdrop
    ctx.fillStyle = 'rgba(0,0,0,0.82)';
    ctx.fillRect(WALL_WIDTH, 0, PLAY_WIDTH, LH);

    // Panel — hard black drop shadow (offset block)
    ctx.fillStyle = '#000';
    ctx.fillRect(panelX + 8, panelY + 8, panelW, panelH);

    // Panel body — dark icy blue-gray
    ctx.fillStyle = 'rgba(28, 44, 62, 0.97)';
    ctx.fillRect(panelX, panelY, panelW, panelH);

    // Thick white border (street-art block look)
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 4;
    ctx.strokeRect(panelX, panelY, panelW, panelH);

    // ── "GAME OVER!" title — tilted graffiti block lettering ──
    const titleY = panelY + 68;

    ctx.save();
    ctx.translate(cx, titleY);
    ctx.rotate((-3 * Math.PI) / 180);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'alphabetic';

    // Hard offset drop shadow
    ctx.font = '52px Bangers, Impact, monospace';
    ctx.fillStyle = '#000';
    ctx.fillText('GAME OVER!', 5, 5);

    // Heavy black outline
    ctx.lineWidth = 8;
    ctx.strokeStyle = '#000';
    ctx.lineJoin = 'round';
    ctx.strokeText('GAME OVER!', 0, 0);

    // White fill
    ctx.fillStyle = '#ffffff';
    ctx.fillText('GAME OVER!', 0, 0);

    ctx.restore();

    // ── Stats ─────────────────────────────────────────────────
    drawStatRow(titleY + 50, 'SCORE:', score.toLocaleString());
    drawStatRow(titleY + 110, 'FLOOR:', String(highestFloor));
    drawStatRow(titleY + 170, 'BEST COMBO:', String(bestCombo));

    // ── Buttons (widened to fill panel) ───────────────────────
    const btnW = panelW - 32; // ~276px — fills panel with 16px margin each side
    const btnY1 = titleY + 218;
    drawGoButton('playAgain', '▶  PLAY AGAIN', cx, btnY1, btnW, 36);
    drawGoButton('leaderboard', 'LEADERBOARD', cx, btnY1 + 40, btnW, 36);
    drawGoButton('mainMenu', '⌂  MAIN MENU', cx, btnY1 + 80, btnW, 36);
    drawGoButton('downloadReplay', '⬇  SAVE REPLAY', cx, btnY1 + 120, btnW, 36);
}

function drawLeaderboard() {
    const cx = LW / 2;
    const panelX = WALL_WIDTH + 8;
    const panelW = PLAY_WIDTH - 16;
    const panelY = 62;
    const panelH = 448;

    // Backdrop
    ctx.fillStyle = 'rgba(0,0,0,0.82)';
    ctx.fillRect(WALL_WIDTH, 0, PLAY_WIDTH, LH);

    // Panel — hard black drop shadow (offset block)
    ctx.fillStyle = '#000';
    ctx.fillRect(panelX + 8, panelY + 8, panelW, panelH);

    // Panel body — dark icy blue-gray
    ctx.fillStyle = 'rgba(28, 44, 62, 0.97)';
    ctx.fillRect(panelX, panelY, panelW, panelH);

    // Thick white border
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 4;
    ctx.strokeRect(panelX, panelY, panelW, panelH);

    // Title — same graffiti style as Game Over, no tilt, no emoji
    ctx.save();
    ctx.translate(cx, panelY + 50);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'alphabetic';
    ctx.font = '36px Bangers, Impact, monospace';
    ctx.fillStyle = '#000';
    ctx.fillText('LEADERBOARD', 4, 4);
    ctx.lineWidth = 6;
    ctx.strokeStyle = '#000';
    ctx.lineJoin = 'round';
    ctx.strokeText('LEADERBOARD', 0, 0);
    ctx.fillStyle = '#ffffff';
    ctx.fillText('LEADERBOARD', 0, 0);
    ctx.restore();

    // Scores
    const board = getLeaderboard();
    const left = panelX + 18;
    const right = panelX + panelW - 18;
    for (let i = 0; i < 10; i++) {
        const rowY = panelY + 78 + i * 34;
        const isCurrentScore = board[i] === score && i === board.indexOf(score);

        // Highlight current run's score
        if (isCurrentScore) {
            ctx.fillStyle = 'rgba(100,160,255,0.15)';
            ctx.fillRect(left - 4, rowY - 16, right - left + 8, 22);
        }

        // Rank number (no medals)
        ctx.textAlign = 'left';
        ctx.textBaseline = 'alphabetic';
        ctx.font = i < 3 ? '15px Bangers, Impact, monospace' : '14px Bangers, Impact, monospace';
        ctx.fillStyle = i < 3 ? '#ffdd66' : '#556677';
        ctx.fillText(`${i + 1}.`, left, rowY);

        if (board[i] !== undefined) {
            // Score value — hard shadow + white fill
            ctx.textAlign = 'right';
            ctx.font =
                i < 3 ? '16px Bangers, Impact, monospace' : '14px Bangers, Impact, monospace';
            ctx.fillStyle = '#000';
            ctx.fillText(board[i].toLocaleString(), right + 1, rowY + 1);
            ctx.fillStyle = isCurrentScore ? '#88ddff' : '#ffffff';
            ctx.fillText(board[i].toLocaleString(), right, rowY);
        } else {
            ctx.textAlign = 'right';
            ctx.font = '13px Bangers, Impact, monospace';
            ctx.fillStyle = '#334455';
            ctx.fillText('---', right, rowY);
        }
    }

    // Back button
    drawGoButton('back', '←  BACK', cx, panelY + panelH - 46, panelW - 32, 34);
}

// ── Loadout screen ────────────────────────────────────────────

const LOADOUT_OPTIONS = [
    {
        key: 'sfxPack',
        label: 'SFX PACK',
        sub: 'ORIGINAL SOUNDS',
        packKey: 'sfxPack',
        getActive: () => activeSfxPack,
        toggle: () => {
            activeSfxPack = !activeSfxPack;
        }
    },
    {
        key: 'bgPack',
        label: 'BG PACK',
        sub: 'ALT BRICKS',
        packKey: 'bgPack',
        getActive: () => activeBgPack,
        toggle: () => {
            activeBgPack = !activeBgPack;
        }
    },
    {
        key: 'platformPack',
        label: 'PLATFORM PACK',
        sub: 'ALT PLATFORMS',
        packKey: 'platformPack',
        getActive: () => activePlatformPack,
        toggle: () => {
            activePlatformPack = !activePlatformPack;
        }
    }
];

function drawLoadout() {
    drawBackground();
    drawWalls();

    const cx = LW / 2;

    // Title
    ctx.save();
    ctx.font = '28px Bangers, Impact, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'alphabetic';
    ctx.lineJoin = 'round';
    ctx.lineWidth = 5;
    ctx.strokeStyle = '#000';
    ctx.strokeText('LOADOUT', cx, 44);
    const tg = ctx.createLinearGradient(cx - 80, 18, cx + 80, 44);
    tg.addColorStop(0, '#88ccff');
    tg.addColorStop(0.5, '#ffffff');
    tg.addColorStop(1, '#88ccff');
    ctx.fillStyle = tg;
    ctx.shadowColor = '#2255aa';
    ctx.shadowBlur = 8;
    ctx.fillText('LOADOUT', cx, 44);
    ctx.restore();

    // Character preview strip
    const img = charImg(selectedCharacter);
    const fd = charFrameData(selectedCharacter);
    const sw = charSheetW(selectedCharacter);
    if (img.complete && img.naturalWidth > 0) {
        const [fsy, fsh] = fd[0];
        const scale = 48 / fsh;
        const pw = Math.round(sw * scale);
        ctx.drawImage(img, 0, fsy, sw, fsh, Math.round(cx - pw / 2), 52, pw, 48);
    }

    // Toggle cards for each option
    loadoutBtns = [];
    const cardW = 280,
        cardH = 52,
        gap = 10;
    const cardX = Math.round(cx - cardW / 2);
    const startY = 112;

    LOADOUT_OPTIONS.forEach((opt, i) => {
        const owned = playerData.ownedPacks.includes(opt.packKey);
        const active = opt.getActive();
        const cy2 = startY + i * (cardH + gap);

        // Card bg
        ctx.fillStyle = owned
            ? active
                ? 'rgba(20,60,40,0.92)'
                : 'rgba(18,22,38,0.88)'
            : 'rgba(14,16,26,0.7)';
        ctx.beginPath();
        ctx.roundRect(cardX, cy2, cardW, cardH, 8);
        ctx.fill();

        ctx.strokeStyle = owned ? (active ? '#44ff88' : '#334488') : '#1a1e2e';
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.roundRect(cardX, cy2, cardW, cardH, 8);
        ctx.stroke();

        // Label
        ctx.font = '14px Bangers, Impact, monospace';
        ctx.textAlign = 'left';
        ctx.textBaseline = 'middle';
        ctx.fillStyle = owned ? '#ffffff' : '#445566';
        ctx.fillText(opt.label, cardX + 14, cy2 + cardH / 2 - 6);
        ctx.font = '8px Bangers, Impact, monospace';
        ctx.fillStyle = owned ? '#7799aa' : '#2a3040';
        ctx.fillText(opt.sub, cardX + 14, cy2 + cardH / 2 + 8);

        if (!owned) {
            ctx.font = '8px Bangers, Impact, monospace';
            ctx.textAlign = 'right';
            ctx.fillStyle = '#664422';
            ctx.fillText('NOT OWNED', cardX + cardW - 14, cy2 + cardH / 2);
        }

        // Toggle pill
        const pillW = 52,
            pillH = 24;
        const pillX = cardX + cardW - pillW - 12;
        const pillY = cy2 + (cardH - pillH) / 2;
        ctx.fillStyle = owned ? (active ? '#228844' : '#223355') : '#1a1e2e';
        ctx.beginPath();
        ctx.roundRect(pillX, pillY, pillW, pillH, 12);
        ctx.fill();
        ctx.font = '10px Bangers, Impact, monospace';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillStyle = owned ? '#ffffff' : '#3a4455';
        ctx.fillText(active ? 'ON' : 'OFF', pillX + pillW / 2, pillY + pillH / 2);

        if (owned) {
            loadoutBtns.push({ x: cardX, y: cy2, w: cardW, h: cardH, action: 'toggle', opt });
        }
    });

    // Preview note
    const noteY = startY + LOADOUT_OPTIONS.length * (cardH + gap) + 6;
    ctx.font = '7px monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'alphabetic';
    ctx.fillStyle = '#2a3850';
    ctx.fillText('BG & PLATFORM changes are live in the background above', cx, noteY);

    // PLAY button
    const btnW = 160,
        btnH = 36;
    const btnX = Math.round(cx - btnW / 2);
    const btnY = LH - btnH - 40;
    ctx.fillStyle = '#000';
    ctx.fillRect(btnX + 3, btnY + 3, btnW, btnH);
    ctx.fillStyle = '#2255aa';
    ctx.beginPath();
    ctx.roundRect(btnX, btnY, btnW, btnH, 8);
    ctx.fill();
    ctx.strokeStyle = '#88bbff';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.roundRect(btnX, btnY, btnW, btnH, 8);
    ctx.stroke();
    ctx.font = '20px Bangers, Impact, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = '#ffffff';
    ctx.fillText('\u25B6  PLAY', cx, btnY + btnH / 2);
    loadoutBtns.push({ x: btnX, y: btnY, w: btnW, h: btnH, action: 'play' });

    // Back button
    const backW = 80,
        backH = 22;
    const backX = Math.round(cx - backW / 2);
    const backY = LH - backH - 10;
    ctx.fillStyle = 'rgba(20,28,50,0.7)';
    ctx.beginPath();
    ctx.roundRect(backX, backY, backW, backH, 5);
    ctx.fill();
    ctx.font = '10px Bangers, Impact, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = '#445566';
    ctx.fillText('\u2190 BACK', cx, backY + backH / 2);
    loadoutBtns.push({ x: backX, y: backY, w: backW, h: backH, action: 'back' });
}

function handleLoadoutClick(mx, my) {
    for (const btn of loadoutBtns) {
        if (!ptInRect(mx, my, btn)) continue;
        if (btn.action === 'toggle') {
            btn.opt.toggle();
            playSound('menu_change');
        } else if (btn.action === 'play') {
            playSound('menu_choose');
            fadeOutMenuMusic();
            restartGame();
            gamePhase = 'playing';
        } else if (btn.action === 'back') {
            playSound('menu_choose');
            gamePhase = 'select';
        }
        return;
    }
}

// ── Shop screen ───────────────────────────────────────────────

function drawShopItemCard(x, y, w, h, item, idx) {
    const owned =
        item.type === 'char'
            ? playerData.ownedChars.includes(item.key)
            : playerData.ownedPacks.includes(item.key);
    const isSelected = item.type === 'char' && selectedCharacter === item.key;
    const hovered = shopHovered === item.key;
    const canAfford = playerData.coins >= item.price;

    // Card background
    ctx.fillStyle = owned ? 'rgba(20,50,30,0.92)' : 'rgba(18,22,38,0.9)';
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, 8);
    ctx.fill();

    // Border
    ctx.strokeStyle = isSelected ? '#88ffaa' : owned ? '#44aa66' : hovered ? '#5566bb' : '#2a3050';
    ctx.lineWidth = isSelected ? 2.5 : 1.5;
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, 8);
    ctx.stroke();

    // Portrait area (top half of card)
    const portH = Math.round(h * 0.5);
    const cx2 = x + w / 2;

    if (item.type === 'char') {
        const img = charImg(item.key);
        const fd = charFrameData(item.key);
        const sw = charSheetW(item.key);
        if (img.complete && img.naturalWidth > 0) {
            const [fsy, fsh] = fd[0]; // idle frame
            const scale = Math.min((w - 16) / sw, portH / fsh);
            const pw2 = Math.round(sw * scale);
            const ph2 = Math.round(fsh * scale);
            ctx.drawImage(img, 0, fsy, sw, fsh, cx2 - pw2 / 2, y + 8, pw2, ph2);
        }
    } else if (item.key === 'sfxPack') {
        ctx.save();
        ctx.font = '34px monospace';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText('\uD83D\uDD0A', cx2, y + portH / 2);
        ctx.restore();
    } else if (item.key === 'bgPack') {
        // Draw a tiny preview of the alt background image
        if (imgBgBrickAlt.complete && imgBgBrickAlt.naturalWidth > 0) {
            const pw = w - 20,
                ph = Math.round(portH * 0.7);
            ctx.drawImage(imgBgBrickAlt, cx2 - pw / 2, y + (portH - ph) / 2, pw, ph);
        } else {
            ctx.save();
            ctx.font = '34px monospace';
            ctx.textAlign = 'center';
            ctx.textBaseline = 'middle';
            ctx.fillText('\uD83C\uDFD7', cx2, y + portH / 2);
            ctx.restore();
        }
    } else if (item.key === 'platformPack') {
        // Draw a strip of the alt platform sheet
        if (imgPlatformsAlt.complete && imgPlatformsAlt.naturalWidth > 0) {
            const pw = Math.min(w - 20, 96),
                ph = 18;
            ctx.drawImage(
                imgPlatformsAlt,
                0,
                0,
                48,
                18,
                cx2 - pw / 2,
                y + portH / 2 - ph / 2,
                pw,
                ph
            );
        } else {
            ctx.save();
            ctx.font = '34px monospace';
            ctx.textAlign = 'center';
            ctx.textBaseline = 'middle';
            ctx.fillText('\uD83E\uDDF1', cx2, y + portH / 2);
            ctx.restore();
        }
    } else {
        // Ice Pack icon — coin with ×2
        ctx.save();
        ctx.shadowColor = '#ffd700';
        ctx.shadowBlur = 10;
        ctx.fillStyle = '#ffd700';
        ctx.beginPath();
        ctx.arc(cx2, y + portH / 2, 18, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = '#995500';
        ctx.font = 'bold 18px monospace';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.shadowBlur = 0;
        ctx.fillText('\xD72', cx2, y + portH / 2);
        ctx.restore();
    }

    // Locked overlay
    if (!owned) {
        ctx.fillStyle = 'rgba(0,0,0,0.38)';
        ctx.beginPath();
        ctx.roundRect(x, y, w, portH + 4, 8);
        ctx.fill();
    }

    // Name
    const nameY = y + portH + 10;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'alphabetic';
    ctx.font = '12px Bangers, Impact, monospace';
    ctx.fillStyle = owned ? '#88ffaa' : '#aabbcc';
    ctx.fillText(item.name, cx2, nameY);
    ctx.font = '8px Bangers, Impact, monospace';
    ctx.fillStyle = '#556677';
    ctx.fillText(item.sub, cx2, nameY + 9);

    // Buy/Select button
    const btnY = y + h - 20;
    const btnW2 = w - 16;
    const btnX = x + 8;

    let btnLabel, btnColor;
    if (owned && item.type === 'char') {
        btnLabel = isSelected ? '✓ ACTIVE' : '✓ OWNED';
        btnColor = isSelected ? '#228844' : '#224433';
    } else if (owned) {
        btnLabel = '✓ OWNED';
        btnColor = '#224433';
    } else {
        btnLabel = canAfford ? `BUY $${item.price}` : `$${item.price}`;
        btnColor = canAfford ? (hovered ? '#5577cc' : '#334488') : '#442222';
    }

    ctx.fillStyle = btnColor;
    ctx.beginPath();
    ctx.roundRect(btnX, btnY, btnW2, 20, 4);
    ctx.fill();

    ctx.font = '9px Bangers, Impact, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = owned || canAfford ? '#ffffff' : '#aa6666';
    ctx.fillText(btnLabel, cx2, btnY + 10);

    // Register hit area
    shopBtns[idx] = { x, y, w, h, key: item.key, item };
}

function drawShop() {
    if (menuBricksCanvas) {
        ctx.drawImage(menuBricksCanvas, 0, 0);
    } else {
        ctx.fillStyle = '#1a1e30';
        ctx.fillRect(0, 0, LW, LH);
    }

    // Vignette
    const vig = ctx.createRadialGradient(LW / 2, LH / 2, LH * 0.3, LW / 2, LH / 2, LH * 0.85);
    vig.addColorStop(0, 'rgba(0,0,0,0)');
    vig.addColorStop(1, 'rgba(0,0,0,0.5)');
    ctx.fillStyle = vig;
    ctx.fillRect(0, 0, LW, LH);

    const cx = LW / 2;

    // Title
    ctx.save();
    ctx.font = '36px Bangers, Impact, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'alphabetic';
    ctx.fillStyle = '#000';
    ctx.fillText('SHOP', cx + 3, 50);
    ctx.lineWidth = 6;
    ctx.strokeStyle = '#000';
    ctx.lineJoin = 'round';
    ctx.strokeText('SHOP', cx, 47);
    const tg = ctx.createLinearGradient(cx - 60, 20, cx + 60, 50);
    tg.addColorStop(0, '#ffd700');
    tg.addColorStop(1, '#ff8800');
    ctx.fillStyle = tg;
    ctx.fillText('SHOP', cx, 47);
    ctx.restore();

    // Coin balance
    ctx.save();
    ctx.font = '16px Bangers, Impact, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'alphabetic';
    ctx.fillStyle = '#000';
    ctx.fillText(`$ ${playerData.coins} COINS`, cx + 1, 68);
    ctx.fillStyle = '#ffd700';
    ctx.fillText(`$ ${playerData.coins} COINS`, cx, 67);
    ctx.restore();

    // Items grid: 2 columns, last item centred if count is odd
    const allItems = [
        ...SHOP_CHARS.map((c) => ({ ...c, type: 'char' })),
        ...SHOP_PACKS.map((p) => ({ ...p, type: 'pack' }))
    ];
    const cardW = 144,
        cardH = 110,
        gap = 6;
    const gridX = Math.round(cx - (cardW * 2 + gap) / 2);
    const gridY = 78;

    shopBtns.length = 0;
    allItems.forEach((item, i) => {
        const isLastOdd = allItems.length % 2 === 1 && i === allItems.length - 1;
        const col = i % 2;
        const row = Math.floor(i / 2);
        const ix = isLastOdd ? Math.round(cx - cardW / 2) : gridX + col * (cardW + gap);
        const iy = gridY + row * (cardH + gap);
        drawShopItemCard(ix, iy, cardW, cardH, item, i);
    });

    // Back button
    const backW = 120,
        backH = 30;
    const backX = cx - backW / 2;
    const backY = LH - backH - 16;
    ctx.fillStyle = '#000';
    ctx.fillRect(backX + 3, backY + 3, backW, backH);
    ctx.fillStyle = '#334488';
    ctx.fillRect(backX, backY, backW, backH);
    ctx.strokeStyle = '#aabbdd';
    ctx.lineWidth = 2;
    ctx.strokeRect(backX, backY, backW, backH);
    ctx.font = '14px Bangers, Impact, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = '#fff';
    ctx.fillText('← BACK', cx, backY + backH / 2);
    // register back button
    shopBtns.push({ x: backX, y: backY, w: backW, h: backH, key: '_back', item: null });
}

function handleShopClick(mx, my) {
    for (const btn of shopBtns) {
        if (!ptInRect(mx, my, btn)) continue;
        if (btn.key === '_back') {
            playSound('menu_choose');
            gamePhase = 'menu';
            return;
        }
        const { item } = btn;
        if (!item) return;
        if (item.type === 'char') {
            if (playerData.ownedChars.includes(item.key)) {
                // Already owned — just select it
                selectedCharacter = item.key;
                playSound('menu_choose');
            } else if (playerData.coins >= item.price) {
                playerData.coins -= item.price;
                playerData.ownedChars.push(item.key);
                selectedCharacter = item.key;
                saveData();
                playSound('menu_choose');
            }
        } else if (item.type === 'pack') {
            if (playerData.ownedPacks.includes(item.key)) {
                // Already owned — no action
            } else if (playerData.coins >= item.price) {
                playerData.coins -= item.price;
                playerData.ownedPacks.push(item.key);
                saveData();
                playSound('menu_choose');
            }
        }
        return;
    }
}

function handleMenuSelect() {
    if (menuSelected === 1) {
        initCamera();
        return;
    }
    if (menuSelected === 2) {
        if (loadedGhostData) {
            loadedGhostData = null;
            ghostFrame = 0;
            ghostAlpha = 0.65;
            playSound('menu_choose');
        } else {
            loadGhostFile();
        }
        return;
    }
    if (menuSelected === 3) {
        gamePhase = 'shop';
        return;
    }
    fadeOutMenuMusic();
    gamePhase = 'select';
}

function drawMainMenu() {
    const W = LW;
    const H = LH;

    // ── Background: scale-to-cover brick image ────────────────
    // Single drawImage of the pre-rendered cover canvas — no tile seams.
    if (menuBricksCanvas) {
        ctx.drawImage(menuBricksCanvas, 0, 0);
    } else if (imgMenuBricks.complete && imgMenuBricks.naturalWidth > 0) {
        buildMenuBricksCanvas();
        if (menuBricksCanvas) ctx.drawImage(menuBricksCanvas, 0, 0);
    } else {
        ctx.fillStyle = '#6a1520';
        ctx.fillRect(0, 0, W, H);
    }

    // Subtle dark vignette overlay
    const vig = ctx.createRadialGradient(W / 2, H / 2, H * 0.3, W / 2, H / 2, H * 0.85);
    vig.addColorStop(0, 'rgba(0,0,0,0)');
    vig.addColorStop(1, 'rgba(0,0,0,0.45)');
    ctx.fillStyle = vig;
    ctx.fillRect(0, 0, W, H);

    // ── ICY TOWER logo (top-right) ────────────────────────────
    if (imgLogoIcy.complete && imgLogoIcy.naturalWidth > 0) {
        const logoMaxW = 210;
        const logoMaxH = 155;
        const scale = Math.min(logoMaxW / imgLogoIcy.width, logoMaxH / imgLogoIcy.height);
        const lw = Math.round(imgLogoIcy.width * scale);
        const lh = Math.round(imgLogoIcy.height * scale);
        ctx.drawImage(imgLogoIcy, W - lw - 10, 14, lw, lh);
    } else {
        // Fallback rainbow graffiti text
        ctx.save();
        ctx.font = 'bold 36px Impact, Arial Black, sans-serif';
        ctx.textAlign = 'right';
        ctx.lineJoin = 'round';
        ctx.lineWidth = 6;
        ctx.strokeStyle = '#000';
        ctx.strokeText('ICY TOWER', W - 14, 80);
        const tg = ctx.createLinearGradient(W - 200, 50, W - 14, 90);
        tg.addColorStop(0, '#ff3366');
        tg.addColorStop(0.33, '#ffee00');
        tg.addColorStop(0.66, '#44ee44');
        tg.addColorStop(1, '#4488ff');
        ctx.fillStyle = tg;
        ctx.fillText('ICY TOWER', W - 14, 80);
        ctx.restore();
    }

    // ── Harold face (top-left) ────────────────────────────────
    if (imgHaroldFace.complete && imgHaroldFace.naturalWidth > 0) {
        const faceMaxW = 115;
        const faceMaxH = 140;
        const scale = Math.min(faceMaxW / imgHaroldFace.width, faceMaxH / imgHaroldFace.height);
        const fw = Math.round(imgHaroldFace.width * scale);
        const fh = Math.round(imgHaroldFace.height * scale);
        ctx.drawImage(imgHaroldFace, 8, 20, fw, fh);
    }

    // ── High scores table (above START GAME) ──────────────────
    const board = getLeaderboard();
    if (board.length > 0) {
        const hsW = PLAY_WIDTH - 16;
        const hsH = 22 + Math.min(board.length, 8) * 16 + 10;
        const hsX = WALL_WIDTH + 8;
        const hsY = 170;

        ctx.fillStyle = 'rgba(0,0,0,0.55)';
        ctx.fillRect(hsX, hsY, hsW, hsH);
        ctx.strokeStyle = '#8b1020';
        ctx.lineWidth = 2;
        ctx.strokeRect(hsX, hsY, hsW, hsH);

        ctx.save();
        ctx.textBaseline = 'alphabetic';
        // Title
        ctx.font = '14px Bangers, Impact, monospace';
        ctx.textAlign = 'center';
        ctx.fillStyle = '#000';
        ctx.fillText('HIGHSCORES', hsX + hsW / 2 + 1, hsY + 14);
        ctx.fillStyle = '#ffdd44';
        ctx.fillText('HIGHSCORES', hsX + hsW / 2, hsY + 13);

        // Column headers
        ctx.font = '11px Bangers, Impact, monospace';
        ctx.fillStyle = '#aabbcc';
        ctx.textAlign = 'left';
        ctx.fillText('#', hsX + 6, hsY + 26);
        ctx.textAlign = 'right';
        ctx.fillText('SCORE', hsX + hsW - 6, hsY + 26);
        ctx.fillStyle = '#556677';
        ctx.fillRect(hsX + 4, hsY + 29, hsW - 8, 1);

        for (let i = 0; i < Math.min(board.length, 8); i++) {
            const ry = hsY + 41 + i * 16;
            ctx.fillStyle = i === 0 ? '#ffdd44' : i < 3 ? '#aaccff' : '#778899';
            ctx.font = '12px Bangers, Impact, monospace';
            ctx.textAlign = 'left';
            ctx.fillText(`${i + 1}.`, hsX + 6, ry);
            ctx.textAlign = 'right';
            ctx.fillText(String(board[i]), hsX + hsW - 6, ry);
        }
        ctx.restore();
    }

    // ── Menu items (single centred button) ────────────────────
    const itemCX = LW / 2; // horizontal centre
    let itemY = 340; // moved up to accommodate 4 items
    const itemH = 34;
    const itemW = PLAY_WIDTH - 16; // matches highscores table width

    // Clear old button bounds
    menuBtns.length = 0;

    ctx.save();
    ctx.textAlign = 'center';
    ctx.lineJoin = 'round';

    menuItems.forEach((item, i) => {
        const label = i === 2 && loadedGhostData ? 'GHOST: READY!' : item;
        const isSelected = i === menuSelected;
        const isHovered = i === menuHovered;
        const active = isSelected || isHovered;
        const bx = itemCX - itemW / 2;
        const by = itemY + i * (itemH + 6);

        // Store button bounds for click/hover
        menuBtns.push({ x: bx, y: by, w: itemW, h: itemH });

        // Hard black offset shadow
        ctx.fillStyle = '#000';
        ctx.fillRect(bx + 3, by + 3, itemW, itemH);

        // Button body
        ctx.fillStyle = active ? '#5577cc' : '#334488';
        ctx.fillRect(bx, by, itemW, itemH);

        // Border
        ctx.strokeStyle = active ? '#ffffff' : '#aabbdd';
        ctx.lineWidth = 2;
        ctx.strokeRect(bx, by, itemW, itemH);

        // Label in Bangers — hard shadow + white fill
        ctx.font = `${active ? 20 : 17}px Bangers, Impact, monospace`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'alphabetic';
        const ref = ctx.measureText(label);
        const ty =
            by + itemH / 2 + (ref.actualBoundingBoxAscent - ref.actualBoundingBoxDescent) / 2;
        ctx.fillStyle = '#000';
        ctx.fillText(label, itemCX + 1, ty + 1);
        ctx.fillStyle = '#ffffff';
        ctx.fillText(label, itemCX, ty);
    });
    ctx.restore();

    // ── Mute buttons (SFX / MUSIC) ────────────────────────────
    {
        const btnW = 80;
        const btnH = 26;
        const gap = 8;
        const totalW = btnW * 2 + gap;
        const bx1 = Math.round(W / 2 - totalW / 2);
        const bx2 = bx1 + btnW + gap;
        const by = H - 26 - 10 - btnH; // just above ticker

        // SFX button
        const sfxActive = !soundMuted;
        ctx.fillStyle = '#000';
        ctx.fillRect(bx1 + 3, by + 3, btnW, btnH);
        ctx.fillStyle = sfxActive ? '#334488' : '#442222';
        ctx.fillRect(bx1, by, btnW, btnH);
        ctx.strokeStyle = sfxActive ? '#aabbdd' : '#aa4444';
        ctx.lineWidth = 2;
        ctx.strokeRect(bx1, by, btnW, btnH);
        ctx.font = '13px Bangers, Impact, monospace';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'alphabetic';
        const sfxLabel = soundMuted ? 'SFX OFF' : 'SFX ON';
        const sfxRef = ctx.measureText(sfxLabel);
        const sfxTY =
            by + btnH / 2 + (sfxRef.actualBoundingBoxAscent - sfxRef.actualBoundingBoxDescent) / 2;
        ctx.fillStyle = '#000';
        ctx.fillText(sfxLabel, bx1 + btnW / 2 + 1, sfxTY + 1);
        ctx.fillStyle = sfxActive ? '#ffffff' : '#cc6666';
        ctx.fillText(sfxLabel, bx1 + btnW / 2, sfxTY);
        menuMuteBtns.sfx = { x: bx1, y: by, w: btnW, h: btnH };

        // MUSIC button
        const musActive = !musicMuted;
        ctx.fillStyle = '#000';
        ctx.fillRect(bx2 + 3, by + 3, btnW, btnH);
        ctx.fillStyle = musActive ? '#334488' : '#442222';
        ctx.fillRect(bx2, by, btnW, btnH);
        ctx.strokeStyle = musActive ? '#aabbdd' : '#aa4444';
        ctx.lineWidth = 2;
        ctx.strokeRect(bx2, by, btnW, btnH);
        const musLabel = musicMuted ? 'MUSIC OFF' : 'MUSIC ON';
        const musRef = ctx.measureText(musLabel);
        const musTY =
            by + btnH / 2 + (musRef.actualBoundingBoxAscent - musRef.actualBoundingBoxDescent) / 2;
        ctx.fillStyle = '#000';
        ctx.fillText(musLabel, bx2 + btnW / 2 + 1, musTY + 1);
        ctx.fillStyle = musActive ? '#ffffff' : '#cc6666';
        ctx.fillText(musLabel, bx2 + btnW / 2, musTY);
        menuMuteBtns.music = { x: bx2, y: by, w: btnW, h: btnH };
    }

    // ── Scrolling ticker ──────────────────────────────────────
    const tickerText =
        '  ★  HELP HAROLD THE HOMEBOY TO CLIMB ICY TOWER  ★  AVOID ENEMIES  ★  BUILD COMBOS FOR HIGH SCORES  ★  ';
    const tickerH = 26;
    const tickerY = H - tickerH / 2 + 4; // vertically centred inside the bar

    ctx.fillStyle = 'rgba(0,0,0,0.7)';
    ctx.fillRect(0, H - tickerH, W, tickerH);

    ctx.save();
    ctx.font = '13px Bangers, Impact, monospace';
    ctx.textAlign = 'left';

    // Clip to ticker area
    ctx.beginPath();
    ctx.rect(0, H - tickerH, W, tickerH);
    ctx.clip();

    const tickerGrad = ctx.createLinearGradient(menuTickerX, 0, menuTickerX + 600, 0);
    tickerGrad.addColorStop(0, '#ff3355');
    tickerGrad.addColorStop(0.2, '#ff8800');
    tickerGrad.addColorStop(0.4, '#ffee00');
    tickerGrad.addColorStop(0.6, '#44dd44');
    tickerGrad.addColorStop(0.8, '#2288ff');
    tickerGrad.addColorStop(1, '#cc44ff');

    ctx.strokeStyle = '#000';
    ctx.lineWidth = 3;
    ctx.lineJoin = 'round';
    ctx.strokeText(tickerText + tickerText, menuTickerX, tickerY);
    ctx.fillStyle = tickerGrad;
    ctx.fillText(tickerText + tickerText, menuTickerX, tickerY);

    // Advance ticker (wrap based on approximate text width — measure once then reset)
    menuTickerX -= 1.4;
    const approxTextW = tickerText.length * 6.5;
    if (menuTickerX < -approxTextW) menuTickerX = W;

    ctx.restore();
}

// ── Character select screen ───────────────────────────────────

// Names/subtitles shown on select screen
const CHAR_META = {
    harold: { name: 'HAROLD', sub: 'THE HOMEBOY' },
    disco: { name: 'DISCO DAVE', sub: 'THE GROOVE MASTER' },
    jane: { name: 'JANE', sub: 'THE CHEERLEADER' },
    frank: { name: 'FRANK', sub: 'THE SUIT' },
    wendy: { name: 'WENDY', sub: 'THE ROCKER' }
};

function drawCharCard(x, y, w, h, char) {
    const owned = playerData.ownedChars.includes(char);
    const selected = selectedCharacter === char;
    const hovered = selectHovered === char;
    const active = selected || hovered;

    // Card background — unowned cards are noticeably darker
    ctx.fillStyle = owned
        ? active
            ? 'rgba(40,60,120,0.9)'
            : 'rgba(18,22,38,0.88)'
        : 'rgba(8,9,16,0.95)';
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, 8);
    ctx.fill();

    // Diagonal stripe overlay for unowned cards
    if (!owned) {
        ctx.save();
        ctx.beginPath();
        ctx.roundRect(x, y, w, h, 8);
        ctx.clip();
        ctx.strokeStyle = 'rgba(255,255,255,0.06)';
        ctx.lineWidth = 6;
        for (let d = -h; d < w + h; d += 16) {
            ctx.beginPath();
            ctx.moveTo(x + d, y);
            ctx.lineTo(x + d + h, y + h);
            ctx.stroke();
        }
        ctx.restore();
    }

    // Border
    ctx.strokeStyle = selected ? '#88aaff' : hovered ? '#5566aa' : owned ? '#2a3050' : '#1a1e28';
    ctx.lineWidth = selected ? 2.5 : 1.5;
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, 8);
    ctx.stroke();

    // Portrait
    const portH = h - 52;
    const portY = y + 8;
    const cx2 = x + w / 2;

    if (char === 'harold') {
        if (imgHaroldFace.complete && imgHaroldFace.naturalWidth > 0) {
            const scale = Math.min((w - 16) / imgHaroldFace.width, portH / imgHaroldFace.height);
            const pw = Math.round(imgHaroldFace.width * scale);
            const ph = Math.round(imgHaroldFace.height * scale);
            ctx.drawImage(imgHaroldFace, cx2 - pw / 2, portY, pw, ph);
        }
    } else {
        const img = charImg(char);
        const fd = charFrameData(char);
        const sw = charSheetW(char);
        if (img.complete && img.naturalWidth > 0) {
            const [fsy, fsh] = fd[0];
            const scale = Math.min((w - 16) / sw, portH / fsh);
            const pw = Math.round(sw * scale);
            const ph = Math.round(fsh * scale);
            ctx.drawImage(img, 0, fsy, sw, fsh, cx2 - pw / 2, portY + 4, pw, ph);
        }
    }

    // Price label for unowned chars
    if (!owned) {
        ctx.font = '7px Bangers, monospace';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'alphabetic';
        ctx.fillStyle = '#ffcc44';
        ctx.fillText('500 COINS', cx2, y + portH - 2);
    }

    // Name plate
    const nameY = y + h - 34;
    const meta = CHAR_META[char] || { name: char.toUpperCase(), sub: '' };
    ctx.textAlign = 'center';
    ctx.textBaseline = 'alphabetic';
    ctx.font = '10px Bangers, Impact, monospace';
    ctx.fillStyle = selected ? '#aaddff' : owned ? '#8899aa' : '#556677';
    ctx.fillText(meta.name, cx2, nameY);
    ctx.font = '7px Bangers, Impact, monospace';
    ctx.fillStyle = selected ? '#6688bb' : '#445566';
    ctx.fillText(meta.sub, cx2, nameY + 11);

    // Play/Select button
    const btnY2 = y + h - 18;
    const btnW2 = w - 16;
    const btnX2 = x + 8;
    const canPlay = owned;
    ctx.fillStyle = canPlay
        ? selected
            ? hovered
                ? '#6688ee'
                : '#4466cc'
            : 'rgba(50,60,100,0.6)'
        : 'rgba(60,30,30,0.6)';
    ctx.beginPath();
    ctx.roundRect(btnX2, btnY2, btnW2, 14, 4);
    ctx.fill();
    ctx.font = '7px Bangers, Impact, monospace';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = canPlay ? (selected ? '#ffffff' : '#445577') : '#665544';
    ctx.fillText(canPlay ? (selected ? '▶  PLAY' : 'SELECT') : 'LOCKED', cx2, btnY2 + 7);

    // Store hit bounds
    selectButtons[char] = { x, y, w, h };
}

function drawCharacterSelect() {
    drawBackground();
    drawWalls();

    const cx = LW / 2;

    // Title
    ctx.textAlign = 'center';
    ctx.font = '20px Bangers, Impact, monospace';
    ctx.lineJoin = 'round';
    ctx.lineWidth = 5;
    ctx.strokeStyle = '#000';
    ctx.strokeText('CHOOSE YOUR CHARACTER', cx, 46);
    const tg = ctx.createLinearGradient(cx - 100, 26, cx + 100, 46);
    tg.addColorStop(0, '#88ccff');
    tg.addColorStop(0.5, '#ffffff');
    tg.addColorStop(1, '#88ccff');
    ctx.fillStyle = tg;
    ctx.shadowColor = '#2255aa';
    ctx.shadowBlur = 8;
    ctx.fillText('CHOOSE YOUR CHARACTER', cx, 46);
    ctx.shadowBlur = 0;

    // 5 chars in a 3+2 grid
    const cardW = 100,
        cardH = 132,
        gap = 8;
    const row1Chars = ['harold', 'disco', 'jane'];
    const row2Chars = ['frank', 'wendy'];
    const row1W = row1Chars.length * cardW + (row1Chars.length - 1) * gap;
    const row2W = row2Chars.length * cardW + (row2Chars.length - 1) * gap;
    const row1X = Math.round(cx - row1W / 2);
    const row2X = Math.round(cx - row2W / 2);
    const row1Y = 55,
        row2Y = row1Y + cardH + gap;

    row1Chars.forEach((ch, i) => drawCharCard(row1X + i * (cardW + gap), row1Y, cardW, cardH, ch));
    row2Chars.forEach((ch, i) => drawCharCard(row2X + i * (cardW + gap), row2Y, cardW, cardH, ch));

    // Controls hint
    ctx.font = '7px monospace';
    ctx.fillStyle = '#3a4860';
    ctx.fillText('CLICK TO SELECT  |  SPACE / ENTER TO PLAY', cx, row2Y + cardH + 30);
}

// ── Game loop ────────────────────────────────────────────────

let lastTime = 0;
let accumulator = 0;

function gameLoop(timestamp) {
    if (!lastTime) lastTime = timestamp;
    let deltaTime = timestamp - lastTime;
    lastTime = timestamp;
    if (deltaTime > 250) deltaTime = 250;
    accumulator += deltaTime;

    while (accumulator >= FRAME_TIME) {
        if (gamePhase === 'playing' && !gameOver) updateGame();
        accumulator -= FRAME_TIME;
    }

    // Show/hide mobile gamepad overlay (only updates DOM when state changes)
    if (mobileControlsEl && isTouchDevice) {
        const shouldShow = gamePhase === 'playing' && !gameOver;
        if (shouldShow !== _mcVisible) {
            mobileControlsEl.style.display = shouldShow ? 'block' : 'none';
            _mcVisible = shouldShow;
        }
    }

    // Scale context so all drawing uses logical LW×LH coordinates
    ctx.save();
    ctx.scale(_scaleX, _scaleY);
    ctx.clearRect(0, 0, LW, LH);

    if (gamePhase === 'menu') {
        drawMainMenu();
    } else if (gamePhase === 'select') {
        drawCharacterSelect();
    } else if (gamePhase === 'loadout') {
        drawLoadout();
    } else if (gamePhase === 'shop') {
        drawShop();
    } else {
        drawBackground();
        drawWalls();
        drawGround();
        platforms.forEach(drawPlatform);
        platforms.forEach((p) => {
            if (p.enemy) drawEnemy(p.enemy, p.y - p.enemy.height);
            if (p.star) drawStarPowerup(p);
            if (p.spring) drawSpring(p);
            if (p.coin) drawCoin(p);
        });
        drawProjectiles();
        if (loadedGhostData) drawGhost();
        drawPlayer();
        drawHUD();
        if (camMode) drawCamDebug();
        if (gameOver) drawGameOver();
    }

    ctx.restore();
    requestAnimationFrame(gameLoop);
}

initSprites();
requestAnimationFrame(gameLoop);

// Start menu music on the very first user interaction anywhere on the page
function _onFirstInteraction() {
    startMenuMusic();
    document.removeEventListener('click', _onFirstInteraction);
    document.removeEventListener('keydown', _onFirstInteraction);
    document.removeEventListener('touchstart', _onFirstInteraction);
}
document.addEventListener('click', _onFirstInteraction);
document.addEventListener('keydown', _onFirstInteraction);
document.addEventListener('touchstart', _onFirstInteraction);
