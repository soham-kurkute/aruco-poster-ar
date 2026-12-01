# Augmented reality poster with a single ArUco marker

Hang a virtual poster on a real wall in photos: detect one printed **ArUco**
marker, compute the **homography** between the wall and the image from its 4
corners, warp a poster onto the wall with correct perspective, and then **check
automatically** whether the perspective is right, using the room's own straight
lines (a perspective-drawing test).

Course project, Computer Vision, RWU Hochschule Ravensburg-Weingarten (task 1),
OpenCV ArUco module + NumPy.

| Augmented image | Perspective check |
|---|---|
| ![](docs/demo_augmented.jpg) | ![](docs/demo_check.jpg) |

Shown on a **synthetic** test scene (`scripts/make_demo_scene.py`: a tiled wall
with one marker, rendered by a virtual camera at 35° yaw), because the course
photos cannot be published. On it the check reports 0.05° (horizontal) and
0.59° (vertical). Right: the cyan grid is the wall grid predicted by the
homography, extended over the whole image. Red/green are real line segments of
the scene it is compared with. The numbers below are from the real course photos.

## Results on the course data ("Room with ArUco Markers", 11 photos)

* Marker found in **10 / 10** photos that contain one (DICT_6X6_250, id 0); the
  11th photo has no marker and correctly gets no poster.
* Automatic perspective check (both line families within 1.5°): **6 / 10 accepted**.
  Median angle error 1.1° for horizontal and 0.24° for vertical wall lines.
* Control experiment: replacing the homography by simpler models fails the same
  test on oblique views, which shows the test can tell good from bad:

  | Model used to place the poster | Accepted | Median error, horizontal | Median error, vertical |
  |---|---|---|---|
  | Homography (this project) | 6 / 10 | **1.1°** | **0.24°** |
  | Affine (no perspective) | 3 / 10 | 5.1° | 0.61° |
  | "Copy-paste" (scale + rotation only) | 2 / 10 | 2.2° | 0.66° |

* Sensitivity: if the marker corners are off by 0.5 px, the poster corners move
  by 22–27 px (2–4 % of the poster size) for typical shots, because the poster is
  8 times wider than the marker and every error is extrapolated.

Per-image numbers: `results/room/results.csv` (the output images are not
published, since they contain the course photos).

### Why 4 photos were not accepted

| Photo | Error | Reason |
|---|---|---|
| 113319, 113346 | ~2–2.4° horizontal | Near-frontal shots: the perspective part of H comes from a ~110–130 px marker and is poorly determined; the poster's top/bottom edges are slightly tilted against the rail. An affine model scores better here. |
| 113412 | 5.4° vertical | Only 7–8 usable lines, and the strongest "vertical" is the flip-chart, which stands at an angle and is not parallel to the wall. The test itself is unreliable here. |
| 113437 | 1.9° horizontal | Close-up at a grazing angle; lines of the window wall (perpendicular to our wall) end up in the horizontal family. |

So 2 of the 4 rejections are real (but small) placement errors and 2 are cases
where the check does not have clean evidence. A human look at the `check/` image
confirms each case.

## How it works

**1. Marker detection.** `cv2.aruco.ArucoDetector` finds the black square,
reads its bit pattern (which also gives its orientation) and returns the 4
corners in a fixed order (top-left, top-right, bottom-right, bottom-left).
Sub-pixel refinement is on, because corner errors get amplified (see above).

**2. Homography from 4 points.** The marker lies flat on the wall, so marker and
wall are one plane. A plane is mapped to an image by a 3×3 homography H with 8
degrees of freedom; each corner gives 2 equations, so 4 corners determine H
exactly. I define wall coordinates in marker widths, marker corners at
(0,0), (1,0), (1,1), (0,1), and compute H with `cv2.getPerspectiveTransform`.

**3. Placing the poster.** H is valid for the whole wall, not just the marker.
The poster is a rectangle on the wall, 8 marker widths wide, centred on the
marker. A scale-and-shift matrix S maps poster pixels to wall coordinates, so

    image point = H · S · poster point
    cv2.warpPerspective(poster, H @ S)

Points used: the 4 marker corners (to compute H) and the 4 poster corners
(0,0), (w,0), (w,h), (0,h) (mapped through H·S).

**4. Upright output.** The photos have no orientation tag and most are sideways.
The marker hangs upright, so its top edge tells where "up" is; the output is
rotated by a multiple of 90°.

**5. Evaluation (perspective drawing).** Parallel lines in 3D meet in one
vanishing point in the image. The first two columns of H are exactly the
vanishing points of the wall's horizontal and vertical direction. So H predicts,
for every place in the image, the direction a wall line must have there. The
check:

1. detect line segments with OpenCV's LSD (long ones only, not the marker's own
   edges, only in the poster's neighbourhood),
2. for each segment, measure the signed angle between it and the direction H
   predicts at that spot,
3. per family (horizontal, vertical) take the length-weighted median: long real
   lines dominate and short clutter cancels out,
4. accept the image if both are below 1.5°.

This works for lines that are only *parallel* to the wall (table edges, chair
legs) as well, since they share the vanishing points.

## Run it

```bash
pip install -r requirements.txt
python run.py --images data/room --out results/room             # course photos
python run.py --images data/own --out results/own --dict DICT_4X4_50   # your own photos
python scripts/control_experiment.py data/room results/room/control_experiment.csv
python scripts/make_demo_scene.py data/demo/wall.png && python run.py --images data/demo --out results/demo
pytest tests
```

Options: `--poster my_picture.jpg`, `--width 10` (poster width in marker
widths), `--max-err 1.5` (acceptance threshold). `scripts/make_poster.py`
draws the default poster procedurally, so there are no image rights issues.

## Code map

| File | What it does |
|---|---|
| `aruco_ar/core.py` | marker detection, homography, poster layout and warping, upright rotation |
| `aruco_ar/evaluate.py` | line segments, perspective check, corner-noise sensitivity, check image |
| `run.py` | processes a folder, writes images, `results.csv`, `summary.json` |
| `scripts/control_experiment.py` | same check with affine and similarity models |
| `scripts/make_demo_scene.py` | renders the synthetic wall scene used for the images above |

## Limitations and next steps

* The phone camera is not calibrated, so lens distortion bends long lines a bit.
  Calibrating it (`cv2.calibrateCamera` with a checkerboard) and undistorting
  first would make both placement and check more accurate, and would allow the
  full 3D pose with `cv2.solvePnP`.
* A bigger marker, or several markers on the wall fitted together
  (`cv2.findHomography` with all corners), would reduce the extrapolation error.
* Reference: Garrido-Jurado et al., *Automatic generation and detection of
  highly reliable fiducial markers under occlusion*, Pattern Recognition 47(6), 2014.

The course photos are not included in this repository.
