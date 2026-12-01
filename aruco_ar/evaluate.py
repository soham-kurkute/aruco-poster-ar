"""Check whether the homography is right, using only what is visible in the photo.

Perspective-drawing argument
----------------------------
H maps wall coordinates to the image, so H^-1 "undoes" the perspective: it
maps the image back onto a front-parallel view of the wall (rectification).

In that rectified view, every straight line of the room that is parallel to
the wall must become exactly horizontal or exactly vertical:

* horizontal wall lines (rail, panel seams, table edges along the wall) all
  meet in the image in one vanishing point; a correct H sends that point to
  the wall direction (1, 0) at infinity -> rectified lines are horizontal.
* vertical lines (panel seams, chair/table legs) -> rectified lines vertical.

This holds even for lines that are not ON the wall but only parallel to it,
because parallel 3D lines share a vanishing point.

So the test is: detect line segments, map their end points with H^-1, and
measure how many degrees the dominant direction of each family deviates from
horizontal / vertical. A perspective error shows up as tilted rectified lines.

The marker's own edges are excluded (H was computed from them, the check
would be circular).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .core import MARKER_SQUARE, marker_homography, project_points


def detect_segments(image: np.ndarray, work_width: int = 1600) -> np.ndarray:
    """Line segments (N x 4: x1, y1, x2, y2) in full-resolution pixel coordinates."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    scale = work_width / gray.shape[1]
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    segs = cv2.createLineSegmentDetector().detect(small)[0]
    if segs is None:
        return np.zeros((0, 4))
    return segs.reshape(-1, 4) / scale


def signed_residuals(segs: np.ndarray, vp: np.ndarray) -> np.ndarray:
    """Signed angle (deg) from the direction H predicts at each segment to the segment.

    At a segment's midpoint m, a wall line of this family must point towards
    the vanishing point vp predicted by H (vp is homogeneous; vp[2] = 0 means
    the lines stay parallel in the image). 0 = the segment runs exactly along
    the predicted perspective grid.
    """
    mid = (segs[:, :2] + segs[:, 2:]) / 2
    d_seg = segs[:, 2:] - segs[:, :2]
    d_pred = vp[:2][None, :] - mid * vp[2]
    # orient both directions into the same half-plane, then take the signed angle
    flip = np.sign((d_seg * d_pred).sum(1))
    d_seg = d_seg * flip[:, None]
    cross = d_pred[:, 0] * d_seg[:, 1] - d_pred[:, 1] * d_seg[:, 0]
    dot = (d_pred * d_seg).sum(1)
    return np.degrees(np.arctan2(cross, dot))


def weighted_median(x: np.ndarray, w: np.ndarray) -> float:
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    return float(x[o][np.searchsorted(cw, cw[-1] / 2)])


@dataclass
class AxisResult:
    n_segments: int
    median_dev_deg: float        # |dominant rectified direction - ideal direction|, degrees
    spread_deg: float            # how scattered the segments are around it


@dataclass
class Evaluation:
    horizontal: AxisResult
    vertical: AxisResult
    corner_jitter_px: float        # poster-corner RMS shift for 0.5 px marker-corner noise
    corner_jitter_pct: float       # same, as % of poster diagonal in the image
    accepted: bool
    inliers: dict


def select_segments(image, marker_corners, poster_corners, min_len_frac=0.03, region=1.0):
    h, w = image.shape[:2]
    segs = detect_segments(image)
    length = np.linalg.norm(segs[:, 2:] - segs[:, :2], axis=1)
    segs = segs[length >= min_len_frac * np.hypot(h, w)]
    mids = (segs[:, :2] + segs[:, 2:]) / 2
    # drop the marker's own edges
    centre = marker_corners.mean(0)
    radius = 1.5 * np.linalg.norm(marker_corners - centre, axis=1).max()
    keep = np.linalg.norm(mids - centre, axis=1) > radius
    # keep the poster's neighbourhood (box grown by `region` x its size): the
    # part of the wall we care about, and less affected by lens distortion
    if region is not None:
        lo, hi = poster_corners.min(0), poster_corners.max(0)
        pad = region * (hi - lo)
        keep &= np.all((mids >= lo - pad) & (mids <= hi + pad), axis=1)
    return segs[keep]


def evaluate_homography(image: np.ndarray, H: np.ndarray, marker_corners: np.ndarray,
                        poster_corners: np.ndarray, gate_deg: float = 10.0,
                        max_median_dev_deg: float = 1.5, min_support: int = 5) -> Evaluation:
    segs = select_segments(image, marker_corners, poster_corners)
    # H's first/second column = image of the wall directions (1,0) and (0,1)
    # = the vanishing points of horizontal and vertical wall lines
    signed_h = signed_residuals(segs, H[:, 0])
    signed_v = signed_residuals(segs, H[:, 1])
    valid = np.ones(len(segs), bool)
    length = np.linalg.norm(segs[:, 2:] - segs[:, :2], axis=1)
    res, inl = {}, {}
    for name, dev in (("horizontal", signed_h), ("vertical", signed_v)):
        # the wide gate only decides which family a segment belongs to and
        # drops lines that are not parallel to the wall at all
        m = valid & (np.abs(dev) <= gate_deg)
        inl[name] = segs[m]
        if not m.any():
            res[name] = AxisResult(0, float("nan"), float("nan"))
            continue
        # Dominant offset of the family = length-weighted median of the signed
        # residuals. Long, real lines dominate; short clutter lines spread out
        # on both sides and cancel. Its size is the angular error of H there.
        dom = weighted_median(dev[m], length[m])
        spread = weighted_median(np.abs(dev[m] - dom), length[m])
        res[name] = AxisResult(int(m.sum()), abs(dom), spread)

    jitter = corner_jitter(marker_corners, H, poster_corners)
    diag = np.linalg.norm(poster_corners[2] - poster_corners[0])
    ok = all(r.n_segments >= min_support and r.median_dev_deg <= max_median_dev_deg for r in res.values())
    return Evaluation(res["horizontal"], res["vertical"], jitter, 100 * jitter / diag, ok, inl)


def corner_jitter(marker_corners, H, poster_corners, sigma=0.5, n=200, seed=0) -> float:
    """How far the poster corners move if each marker corner is off by ~sigma px.

    Shows why a small marker far away gives a shaky poster: the corner error
    is multiplied by roughly (poster size / marker size).
    """
    rng = np.random.default_rng(seed)
    wall = project_points(np.linalg.inv(H), poster_corners)       # poster corners in wall coords
    moves = []
    for _ in range(n):
        noisy = marker_corners + rng.normal(0, sigma, marker_corners.shape)
        moves.append(project_points(marker_homography(noisy), wall) - poster_corners)
    moves = np.array(moves)                                        # n x 4 x 2
    return float(np.sqrt((moves ** 2).sum(-1).mean()))


def draw_perspective_check(image: np.ndarray, H: np.ndarray, ev: Evaluation, extent: float = 30.0,
                           step: float = 2.0) -> np.ndarray:
    """Extend the wall grid predicted by H across the photo (thin cyan lines)
    and draw the real segments used for the check (red: horizontal family,
    green: vertical family). If H is right, the grid runs parallel to them."""
    out = image.copy()
    t = max(2, image.shape[1] // 800)
    for k in np.arange(-extent, extent + 1e-9, step):
        for a, b in (((k, -extent), (k, extent)), ((-extent, k), (extent, k))):
            pts = np.linspace(a, b, 200)
            img_pts = project_points(H, pts)
            depth = (np.c_[pts, np.ones(len(pts))] @ H.T)[:, 2]     # keep the part in front of the camera
            img_pts = img_pts[(depth > 0) & (np.abs(img_pts).max(1) < 1e5)]
            if len(img_pts) > 1:
                cv2.polylines(out, [img_pts.astype(np.int32).reshape(-1, 1, 2)], False, (255, 255, 0), 1,
                              cv2.LINE_AA)
    for name, col in (("horizontal", (0, 0, 255)), ("vertical", (0, 200, 0))):
        for s in ev.inliers[name]:
            cv2.line(out, tuple(map(int, s[:2])), tuple(map(int, s[2:])), col, 3 * t, cv2.LINE_AA)
    sq = project_points(H, MARKER_SQUARE).astype(np.int32)
    cv2.polylines(out, [sq.reshape(-1, 1, 2)], True, (255, 0, 255), 2 * t)
    return out
