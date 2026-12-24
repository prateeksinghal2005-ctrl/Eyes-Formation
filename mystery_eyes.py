import os, time
import cv2
import numpy as np

# -------- SETTINGS (yahan number badlo) --------
ZOOM = 1.5             # 1.0 = poora frame, 2.0 = zyada zoom
LEFT_RIGHT = 60        # 0 = video ka baayan kinara, 100 = daayan
UP_DOWN = 50           # 0 = sabse upar, 100 = sabse neeche
SCREEN_WIDTH = 1920     # window ki chaudai
SCREEN_HEIGHT = 1080    # window ki lambai
VIDEO = ""                  # video ka naam; khali = folder ki pehli video
INTRO = 5                 # formation kitne second ka
# --------------------------
W, H, B = 1280, 720, 8

folder = os.path.dirname(os.path.abspath(__file__))
found = sorted(os.path.join(folder, f) for f in os.listdir(folder)
               if f.lower().endswith((".mp4", ".mov", ".mkv", ".avi", ".webm"))
               and f.lower() not in ("reel.mp4", "silent.mp4"))
path = os.path.join(folder, VIDEO) if VIDEO else (found[0] if found else "")
cap = cv2.VideoCapture(path)
ok, first = cap.read()
if not ok:
    raise SystemExit("Is folder me apni video rakho: " + folder)
fps = cap.get(cv2.CAP_PROP_FPS) or 30
fh, fw = first.shape[:2]
view = [LEFT_RIGHT / 100, UP_DOWN / 100, ZOOM]
default = view[:]

def crop(f):
    k = view[2] * min(W / fw, H / fh)          # 16:9 screen me fit, bina pichkaye
    move = np.float32([[k, 0, W / 2 - k * view[0] * fw], [0, k, H / 2 - k * view[1] * fh]])
    return cv2.warpAffine(f, move, (W, H), flags=cv2.INTER_CUBIC)

def adjust(key):
    """Z = zoom in, X = zoom out, W A S D = khiskao, 0 = reset"""
    k = chr(key).lower() if key < 128 else ""
    if not k or k not in "wasdzx0":
        return
    step = 0.03 / view[2]
    if k in "ad": view[0] += step if k == "d" else -step
    if k in "ws": view[1] += step if k == "s" else -step
    if k in "zx": view[2] = min(max(view[2] * (1.1 if k == "z" else 1 / 1.1), 0.5), 8.0)
    if k == "0": view[:] = default
    print(f"ZOOM = {view[2]:.2f}   LEFT_RIGHT = {view[0]*100:.0f}   UP_DOWN = {view[1]*100:.0f}")

vy, vx = np.mgrid[-1:1:H * 1j, -1:1:W * 1j]
vignette = np.clip(1.25 - 0.55 * (vx ** 2 + vy ** 2), 0, 1).astype(np.float32)[..., None]

MODE = 1        # 1 = black & white dots, 2 = green matrix, 3 = neon lines
G = 10          # dot ka size: bada = pehchanna aur mushkil
clahe = cv2.createCLAHE(2.0, (8, 8))
yy, xx = np.mgrid[0:G, 0:G]
dist = np.hypot(yy - (G - 1) / 2, xx - (G - 1) / 2)
circles = np.stack([(dist <= k * 0.55) for k in range(10)]).astype(np.float32)

def style(f):
    gray = clahe.apply(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
    if MODE == 3:
        edges = cv2.Canny(cv2.GaussianBlur(gray, (0, 0), 3), 25, 70)
        edges = cv2.dilate(edges, np.ones((3, 3), np.uint8)).astype(np.float32)
        light = edges + cv2.GaussianBlur(edges, (0, 0), 7) * 1.5
        out = light[..., None] * np.array([1.0, 0.45, 0.9], np.float32)
    else:
        small = cv2.resize(gray, (W // G, H // G), interpolation=cv2.INTER_AREA) / 255.0
        level = np.clip((small - 0.12) * 1.3, 0, 1) ** 1.3
        idx = (level * 9).astype(int)
        mask = circles[idx].transpose(0, 2, 1, 3).reshape(H, W)
        tint = (255, 255, 255) if MODE == 1 else (90, 255, 60)
        out = mask[..., None] * np.array(tint, np.float32)
    return np.clip(out * vignette, 0, 255).astype(np.uint8)

rows, cols = H // B, W // B
gy, gx = np.mgrid[0:rows, 0:cols]
tx, ty = gx.ravel() * B + B // 2, gy.ravel() * B + B // 2     # har pixel ki manzil
n = tx.size
radius, angle = np.hypot(tx - W / 2, ty - H / 2), np.arctan2(ty - H / 2, tx - W / 2)
rng = np.random.default_rng()

def reset():
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    start_r = rng.uniform(450, 850, n)                          # bahar se aayenge
    start_a = angle + rng.normal(2.8, 0.35, n)                  # galaxy jaisa ghumao
    delay = radius / radius.max() * 0.3 + rng.uniform(0, 0.1, n)  # beech se pehle
    return start_r, start_a, delay, time.time(), -1, None, np.zeros((H, W, 3), np.float32)

sr, sa, delay, t0, index, frame, trail = reset()
cv2.namedWindow("Eyes", cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
cv2.resizeWindow("Eyes", SCREEN_WIDTH, SCREEN_HEIGHT)

while True:
    s = time.time() - t0
    while index < int(s * fps):
        ok, f = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, f = cap.read()
        frame, index = f, index + 1
    art = style(crop(frame))

    if s < INTRO + 0.7:
        p = np.clip((s / INTRO - delay) / 0.6, 0, 1)
        e = 1 - (1 - p) ** 3                                    # aaram se rukna
        rad = sr * (1 - e) + radius * e
        ang = sa * (1 - e) + angle * e
        px = np.clip(W / 2 + rad * np.cos(ang), 0, W - 3).astype(int)
        py = np.clip(H / 2 + rad * np.sin(ang), 0, H - 3).astype(int)
        small = cv2.resize(art, (cols, rows), interpolation=cv2.INTER_AREA).reshape(n, 3)
        trail *= 0.72                                           # peeche roshni ki lakeer
        colour = np.minimum(small * 1.25 + 25, 255)
        for dy in range(3):
            for dx in range(3):
                trail[py + dy, px + dx] = colour
        glow = cv2.GaussianBlur(trail, (0, 0), 4)
        screen = np.clip(trail + glow * 1.3, 0, 255)
        mix = np.clip((s - INTRO * 0.85) / (INTRO * 0.15 + 0.7), 0, 1)
        screen = (screen * (1 - mix) + art * mix).astype(np.uint8)   # dheere se video me badlo
    else:
        screen = art

    cv2.imshow("Eyes", screen)
    key = cv2.waitKey(10) & 0xFF
    adjust(key)
    if key == ord("r"):
        sr, sa, delay, t0, index, frame, trail = reset()
    if key in (ord("1"), ord("2"), ord("3")):
        MODE = int(chr(key))
    if key in (27, ord("q")) or cv2.getWindowProperty("Eyes", cv2.WND_PROP_VISIBLE) < 1:
        break

cap.release()
cv2.destroyAllWindows()
