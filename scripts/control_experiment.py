"""Does the evaluation actually catch wrong placements?

For every image we evaluate three ways of mapping the wall to the image:
  homography  - full perspective (our method)
  affine      - best affine fit to the 4 marker corners (no perspective foreshortening)
  similarity  - "copy-paste": only scale, rotation, shift
If the check is meaningful, only the homography should pass.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aruco_ar.core import MARKER_SQUARE, PosterLayout, detect_markers, make_detector, marker_homography, project_points, poster_to_wall  # noqa: E402
from aruco_ar.evaluate import evaluate_homography  # noqa: E402

folder, out = Path(sys.argv[1]), Path(sys.argv[2])
det = make_detector()
poster_shape = cv2.imread(str(Path(__file__).resolve().parents[1] / "assets" / "poster.jpg")).shape
layout = PosterLayout()
rows = []
for p in sorted(folder.glob("*.jpg")):
    img = cv2.imread(str(p))
    ms = detect_markers(img, det)
    if not ms:
        continue
    c = max(ms, key=lambda m: m.side_px).corners
    src = MARKER_SQUARE.astype(np.float32)
    maps = {"homography": marker_homography(c),
            "affine": np.vstack([cv2.estimateAffine2D(src, c.astype(np.float32))[0], [0, 0, 1]]),
            "similarity": np.vstack([cv2.estimateAffinePartial2D(src, c.astype(np.float32))[0], [0, 0, 1]])}
    for name, H in maps.items():
        ph, pw = poster_shape[:2]
        pc = project_points(H @ poster_to_wall(poster_shape, layout), np.array([[0, 0], [pw, 0], [pw, ph], [0, ph]], float))
        ev = evaluate_homography(img, H, c, pc)
        rows.append(dict(image=p.name, model=name, horiz_dev_deg=ev.horizontal.median_dev_deg,
                         vert_dev_deg=ev.vertical.median_dev_deg, accepted=ev.accepted))
df = pd.DataFrame(rows)
df.to_csv(out, index=False)
print(df.groupby("model").agg(images=("image", "count"), accepted=("accepted", "sum"),
                              median_horiz=("horiz_dev_deg", "median"),
                              median_vert=("vert_dev_deg", "median")).round(2))
