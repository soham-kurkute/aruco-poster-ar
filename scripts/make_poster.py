"""Draw a simple mountain-lake poster procedurally (no copyright issues).

Replace assets/poster.jpg with any picture you like.
"""
from pathlib import Path

import cv2
import numpy as np

W, H = 1500, 1000
rng = np.random.default_rng(7)
y = np.linspace(0, 1, H)[:, None, None]
img = np.zeros((H, W, 3), np.float32)
# sky gradient (BGR)
img[:] = (1 - y) * np.array([235, 200, 150]) + y * np.array([200, 170, 255])
horizon = int(0.6 * H)

def ridge(base, amp, rough, seed):
    r = np.random.default_rng(seed)
    x = np.linspace(0, 1, W)
    h = np.zeros(W)
    for k in range(1, 7):
        h += amp / k ** rough * np.sin(2 * np.pi * (k * x * r.uniform(0.7, 1.3) + r.uniform()))
    return (base - h).astype(int)

for base, amp, col, seed in [(0.35, 0.10, (150, 120, 110), 1), (0.45, 0.07, (110, 95, 80), 2),
                             (0.55, 0.04, (70, 90, 60), 3)]:
    top = ridge(base * H, amp * H, 1.2, seed)
    for x in range(W):
        img[top[x]:horizon, x] = col
        snow = top[x] + int(0.025 * H)
        if base < 0.4:
            img[top[x]:min(snow, horizon), x] = (245, 245, 250)
# lake = mirrored land/sky, darker and slightly bluish
refl = img[2 * horizon - H:horizon][::-1] * 0.75 + np.array([40, 20, 0])
img[horizon:] = refl
img += rng.normal(0, 3, img.shape)
img = np.clip(img, 0, 255).astype(np.uint8)
cv2.rectangle(img, (0, 0), (W - 1, H - 1), (255, 255, 255), 12)   # white frame
out = Path(__file__).resolve().parents[1] / "assets" / "poster.jpg"
cv2.imwrite(str(out), img)
print("wrote", out)
