"""Place a virtual poster on a wall using a single ArUco marker.

Geometry in one paragraph
-------------------------
The marker is a flat square glued to the wall, so the marker and the wall are
the SAME plane. Between a plane in the world and its image there is a
homography H (3x3, 8 degrees of freedom). Each point correspondence gives 2
equations, so the 4 marker corners are exactly enough to compute H.

We put a 2D coordinate system on the wall, measured in "marker widths":

    marker corners  TL=(0,0)  TR=(1,0)  BR=(1,1)  BL=(0,1)     (y points down)

H_marker maps these wall coordinates to image pixels. Because H is valid for
the WHOLE plane, not only for the marker, any rectangle on the wall can be
mapped to the image with it. The poster is such a rectangle, e.g. 8 marker
widths wide and centred on the marker. A second, simple matrix S maps poster
pixels to wall coordinates (scale + shift), so

    poster pixel  --S-->  wall coordinates  --H_marker-->  image pixel
    H_total = H_marker @ S

and cv2.warpPerspective(poster, H_total) draws it with correct perspective.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from cv2 import aruco

# Unit square in wall coordinates, in the corner order OpenCV returns:
# top-left, top-right, bottom-right, bottom-left (of the printed marker).
MARKER_SQUARE = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float64)


@dataclass
class MarkerDetection:
    marker_id: int
    corners: np.ndarray      # 4x2 image points, TL, TR, BR, BL

    @property
    def side_px(self) -> float:
        c = self.corners
        return float(np.mean([np.linalg.norm(c[i] - c[(i + 1) % 4]) for i in range(4)]))


def make_detector(dictionary: int = aruco.DICT_6X6_250) -> aruco.ArucoDetector:
    params = aruco.DetectorParameters()
    # Sub-pixel corner refinement matters: the poster is much bigger than the
    # marker, so any corner error is magnified when we extrapolate.
    params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
    return aruco.ArucoDetector(aruco.getPredefinedDictionary(dictionary), params)


def detect_markers(image: np.ndarray, detector: aruco.ArucoDetector) -> list[MarkerDetection]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        return []
    return [MarkerDetection(int(i), c.reshape(4, 2).astype(np.float64)) for c, i in zip(corners, ids.ravel())]


def marker_homography(corners: np.ndarray) -> np.ndarray:
    """H that maps wall coordinates (in marker widths) to image pixels."""
    return cv2.getPerspectiveTransform(MARKER_SQUARE.astype(np.float32), corners.astype(np.float32))


@dataclass
class PosterLayout:
    """Where the poster sits on the wall, in marker widths, relative to the marker."""
    width: float = 8.0          # poster width in marker widths
    center: tuple = (0.5, 0.5)  # poster centre in wall coordinates (marker centre by default)

    def rect(self, aspect_hw: float):
        """Poster corners on the wall (TL, TR, BR, BL) for a poster of height/width = aspect_hw."""
        w, h = self.width, self.width * aspect_hw
        cx, cy = self.center
        return np.array([[cx - w / 2, cy - h / 2], [cx + w / 2, cy - h / 2],
                         [cx + w / 2, cy + h / 2], [cx - w / 2, cy + h / 2]])


def poster_to_wall(poster_shape, layout: PosterLayout) -> np.ndarray:
    """S: poster pixel -> wall coordinates (a scale and a shift)."""
    ph, pw = poster_shape[:2]
    tl = layout.rect(ph / pw)[0]
    s = layout.width / pw
    return np.array([[s, 0, tl[0]], [0, s, tl[1]], [0, 0, 1.0]])


def project_points(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    p = np.c_[pts, np.ones(len(pts))] @ H.T
    return p[:, :2] / p[:, 2:3]


def render_poster(image: np.ndarray, poster: np.ndarray, H_marker: np.ndarray,
                  layout: PosterLayout) -> tuple[np.ndarray, np.ndarray]:
    """Warp the poster into the image. Returns (augmented image, poster corners in image)."""
    H_total = H_marker @ poster_to_wall(poster.shape, layout)
    h, w = image.shape[:2]
    warped = cv2.warpPerspective(poster, H_total, (w, h), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.full(poster.shape[:2], 255, np.uint8), H_total, (w, h))
    out = image.copy()
    out[mask > 0] = warped[mask > 0]
    ph, pw = poster.shape[:2]
    corners = project_points(H_total, np.array([[0, 0], [pw, 0], [pw, ph], [0, ph]], float))
    return out, corners


def upright_rotation(corners: np.ndarray) -> int:
    """Number of 90-degree clockwise turns that make the marker's 'up' point up.

    The phone photos have no EXIF orientation, so some arrive sideways. The
    marker hangs upright on the wall, so its top edge tells us where up is.
    """
    up = (corners[0] + corners[1]) / 2 - (corners[3] + corners[2]) / 2
    angle = np.degrees(np.arctan2(-up[1], up[0]))       # 90 = already upright
    # a clockwise turn rotates every direction by -90 degrees
    return int(np.round(((angle - 90) % 360) / 90)) % 4


def rotate_cw(image: np.ndarray, k: int) -> np.ndarray:
    return np.rot90(image, -k).copy() if k else image
