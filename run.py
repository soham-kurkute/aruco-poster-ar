"""Augment every photo in a folder with a poster placed via its ArUco marker.

    python run.py --images data/room --out results/room
    python run.py --images data/my_recordings --out results/own --dict DICT_4X4_50
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from cv2 import aruco

from aruco_ar.core import (PosterLayout, detect_markers, make_detector, marker_homography,
                           render_poster, rotate_cw, upright_rotation)
from aruco_ar.evaluate import draw_perspective_check, evaluate_homography


def small(img, width=1400):
    s = width / img.shape[1]
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--poster", default=str(Path(__file__).parent / "assets" / "poster.jpg"))
    ap.add_argument("--dict", default="DICT_6X6_250", help="ArUco dictionary name")
    ap.add_argument("--width", type=float, default=8.0, help="poster width in marker widths")
    ap.add_argument("--max-err", type=float, default=1.5,
                    help="accept an image if both line families deviate less than this (degrees)")
    a = ap.parse_args()

    out = Path(a.out)
    for sub in ("augmented", "check"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    poster = cv2.imread(a.poster)
    detector = make_detector(getattr(aruco, a.dict))
    layout = PosterLayout(width=a.width)

    rows = []
    for path in sorted(p for p in Path(a.images).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")):
        img = cv2.imread(str(path))
        markers = detect_markers(img, detector)
        row = dict(image=path.name, markers_found=len(markers))
        if not markers:
            row.update(accepted=False, note="no marker visible")
            rows.append(row)
            print(f"{path.name}: no marker")
            continue
        m = max(markers, key=lambda d: d.side_px)          # use the biggest marker
        H = marker_homography(m.corners)
        aug, poster_corners = render_poster(img, poster, H, layout)
        ev = evaluate_homography(img, H, m.corners, poster_corners, max_median_dev_deg=a.max_err)
        k = upright_rotation(m.corners)

        cv2.imwrite(str(out / "augmented" / f"{path.stem}.jpg"), small(rotate_cw(aug, k)), [cv2.IMWRITE_JPEG_QUALITY, 90])
        check = draw_perspective_check(aug, H, ev)
        cv2.imwrite(str(out / "check" / f"{path.stem}.jpg"), small(rotate_cw(check, k)), [cv2.IMWRITE_JPEG_QUALITY, 90])

        row.update(marker_id=m.marker_id, marker_side_px=round(m.side_px, 1),
                   poster_in_image_pct=round(100 * float(np.mean(
                       (poster_corners[:, 0] >= 0) & (poster_corners[:, 0] < img.shape[1]) &
                       (poster_corners[:, 1] >= 0) & (poster_corners[:, 1] < img.shape[0]))), 0),
                   horiz_segments=ev.horizontal.n_segments, horiz_err_deg=round(ev.horizontal.median_dev_deg, 2),
                   horiz_spread_deg=round(ev.horizontal.spread_deg, 2),
                   vert_segments=ev.vertical.n_segments, vert_err_deg=round(ev.vertical.median_dev_deg, 2),
                   vert_spread_deg=round(ev.vertical.spread_deg, 2),
                   corner_jitter_px=round(ev.corner_jitter_px, 1), corner_jitter_pct=round(ev.corner_jitter_pct, 2),
                   rotated_cw_90=k, accepted=ev.accepted)
        rows.append(row)
        print(f"{path.name}: marker {m.side_px:.0f}px  horizontal err {ev.horizontal.median_dev_deg:.2f} deg "
              f"(n={ev.horizontal.n_segments}), vertical {ev.vertical.median_dev_deg:.2f} deg (n={ev.vertical.n_segments})"
              f"  -> {'OK' if ev.accepted else 'CHECK'}")

    df = pd.DataFrame(rows)
    df.to_csv(out / "results.csv", index=False)
    det = df[df.markers_found > 0]
    summary = dict(images=len(df), with_marker=int(len(det)), accepted=int(det.accepted.sum()),
                   median_horiz_err_deg=float(det.horiz_err_deg.median()),
                   median_vert_err_deg=float(det.vert_err_deg.median()),
                   max_err_deg=float(det[["horiz_err_deg", "vert_err_deg"]].max().max()),
                   accept_threshold_deg=a.max_err,
                   median_corner_jitter_pct=float(det.corner_jitter_pct.median()))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
