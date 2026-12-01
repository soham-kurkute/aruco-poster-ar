"""Render a synthetic test scene: a tiled wall with one ArUco marker (DICT_6X6_250, id 0),
photographed at an oblique angle by a virtual pinhole camera.

The scene is fully generated, so the repository can show the method without
publishing course photos. Real photos give the numbers in the README.

    python scripts/make_demo_scene.py data/demo/wall.png
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from cv2 import aruco

PX = 40                                   # texture pixels per 10 cm on the wall
W, H = 40 * PX, 25 * PX                   # 4.0 m x 2.5 m wall
wall = np.full((H, W, 3), (205, 214, 222), np.uint8)
for x in range(0, W, 3 * PX):             # vertical panel joints every 30 cm
    cv2.line(wall, (x, 0), (x, H), (120, 128, 136), 3)
for y in range(0, H, 2 * PX):             # horizontal joints every 20 cm
    cv2.line(wall, (0, y), (W, y), (120, 128, 136), 3)
cv2.rectangle(wall, (0, H - PX), (W, H), (60, 70, 85), -1)          # skirting board

side = 2 * PX                             # 20 cm marker with white border
m = aruco.generateImageMarker(aruco.getPredefinedDictionary(aruco.DICT_6X6_250), 0, side)
pad = PX // 4
mx, my = W // 2 - side // 2, int(H * 0.42)
cv2.rectangle(wall, (mx - pad, my - pad), (mx + side + pad, my + side + pad), (255, 255, 255), -1)
wall[my:my + side, mx:mx + side] = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)

# Virtual camera: wall plane z = 0 (metres), camera 2.6 m away, yawed 35 deg, pitched 8 deg
s = 0.1 / PX                              # metres per texture pixel
K = np.array([[1400, 0, 960], [0, 1400, 640], [0, 0, 1]], float)
rvec = np.array([np.deg2rad(8), np.deg2rad(-35), 0.0])
R, _ = cv2.Rodrigues(rvec)
t = np.array([[-2.0], [-1.25], [2.6]])
A = np.array([[s, 0, 0], [0, s, 0], [0, 0, 1]])        # texture px -> wall metres (x, y, 1)
Hcam = K @ np.hstack([R[:, :2], t]) @ A
img = cv2.warpPerspective(wall, Hcam, (1920, 1280), borderValue=(70, 60, 55))
img = cv2.GaussianBlur(img, (3, 3), 0)
rng = np.random.default_rng(0)
img = np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)

out = Path(sys.argv[1] if len(sys.argv) > 1 else "data/demo/wall.png")
out.parent.mkdir(parents=True, exist_ok=True)
cv2.imwrite(str(out), img)
print("wrote", out)
