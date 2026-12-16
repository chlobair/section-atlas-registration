"""
export_atlas_plates.py - Allen CCFv3 coronal plates as SVG (no yaw, no pitch, both hemispheres).
Also provides the contour helpers used by fp_schematic.py.

These are the atlas itself, not warped to any section: one straight coronal plane per AP,
at true physical scale (viewBox in um, size in mm), for schematic panels in figures.

Layers (named groups, so you can hide / restyle in Illustrator):
    all_regions       thin grey boundaries of every Allen region in the plane
    <structure groups> the landmark structures and the region's subdivisions, in the tool colors
    labels            structure acronyms (right hemisphere), small text
    midline           dashed vertical line at the CCF midline
Lines are smoothed by 15 um (atlas voxels are 25 um).

AP values: by default the planes used for the sections of a registration folder
(--from-records), otherwise --ap 10600 10700 ...

Usage:
    python export_atlas_plates.py --region CEA --ap 6200 6400 6600 --out plates
    python export_atlas_plates.py --region LC --from-records "<oriented folder>/_register" --out plates
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
from scipy import ndimage as ndi
from skimage import measure

import reg_model as R

GRID = 5.0          # um
GRID_ALL = 10.0     # um, for the all-regions layer


def contours(mask, grid, smooth_um, min_area_um2=2000, tol=0.3):
    sig = smooth_um / grid
    f = np.pad(mask, 1).astype(np.float32)
    if sig > 0:
        f = ndi.gaussian_filter(f, sig)
    out = []
    for c in measure.find_contours(f, 0.5):
        c = c - 1
        if len(c) < 4:
            continue
        area = 0.5 * abs(np.dot(c[:, 0], np.roll(c[:, 1], 1)) - np.dot(c[:, 1], np.roll(c[:, 0], 1)))
        if area * grid ** 2 < min_area_um2:
            continue
        c = measure.approximate_polygon(c, tolerance=tol)
        out.append(np.column_stack([(c[:, 1] + 0.5) * grid, (c[:, 0] + 0.5) * grid]))   # x, y in um
    return out


def path_d(xy):
    return "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in xy) + " Z"


def plate(atlas, ap_um, smooth_um=15.0, stroke=12.0):
    plane = {"ap_um": ap_um, "yaw_deg": 0.0, "pitch_deg": 0.0}
    H, W = atlas.shape[1] * R.RES, atlas.shape[2] * R.RES
    dv, ml = np.meshgrid(np.arange(0, H, GRID) + GRID / 2, np.arange(0, W, GRID) + GRID / 2, indexing="ij")
    ids = atlas.ids_at(dv, ml, plane)
    g = atlas.group_of(ids)
    parts = ['<?xml version="1.0" encoding="UTF-8"?>',
             f'<svg xmlns="http://www.w3.org/2000/svg" width="{W / 1000:.3f}mm" height="{H / 1000:.3f}mm" '
             f'viewBox="0 0 {W:.0f} {H:.0f}">',
             f'<title>Allen CCFv3 coronal plate, AP {ap_um:.0f} um (~bregma {R.bregma_mm(ap_um):+.2f} mm)</title>',
             f'<desc>{escape(json.dumps({"ap_um": ap_um, "bregma_mm_approx": round(float(R.bregma_mm(ap_um)), 3), "yaw_deg": 0, "pitch_deg": 0, "atlas": "Allen CCFv3 25 um (brainglobe allen_mouse_25um)", "bregma_convention": "(5400 - AP)/1000, AP_histology/SHARP-Track", "viewBox_units": "um", "smooth_um": smooth_um}))}</desc>',
             f'<rect id="plate_frame" x="0" y="0" width="{W:.0f}" height="{H:.0f}" fill="none" stroke="none"/>']
    # all regions, thin grey (coarser grid - many regions)
    ids_c = ids[:: int(GRID_ALL / GRID), :: int(GRID_ALL / GRID)]
    parts.append(f'<g id="all_regions" fill="none" stroke="#9a9a9a" stroke-width="{stroke / 3:.1f}" stroke-linejoin="round">')
    for rid in np.unique(ids_c):
        if rid == 0:
            continue
        for xy in contours(ids_c == rid, GRID_ALL, smooth_um, min_area_um2=4000):
            parts.append(f'<path d="{path_d(xy)}"/>')
    parts.append("</g>")
    # structure groups
    labels = []
    for k, (_acr, name, col) in enumerate(R.GROUPS, start=1):
        m = ids > 0 if name == "brain outline" else g == k
        if not m.any():
            continue
        gid = name.replace("/", "_").replace(" ", "_").replace("(", "").replace(")", "").replace(".", "")
        parts.append(f'<g id="{gid}" fill="none" stroke="{col}" stroke-width="{stroke}" stroke-linejoin="round">')
        for xy in contours(m, GRID, smooth_um):
            parts.append(f'<path d="{path_d(xy)}"/>')
        parts.append("</g>")
        if name != "brain outline":
            right = m.copy(); right[:, : m.shape[1] // 2] = False       # label one hemisphere
            if right.sum() * GRID ** 2 > 5000:
                cy, cx = ndi.center_of_mass(right)
                labels.append((cx * GRID, cy * GRID, name.split(" (")[0]))
    parts.append('<g id="labels" font-family="Arial" font-size="120" fill="#333333" text-anchor="middle">')
    for x, y, t in labels:
        parts.append(f'<text x="{x:.0f}" y="{y:.0f}">{escape(t)}</text>')
    parts.append("</g>")
    parts.append(f'<g id="midline"><line x1="{W / 2:.0f}" y1="0" x2="{W / 2:.0f}" y2="{H:.0f}" stroke="#888888" '
                 f'stroke-width="{stroke / 2:.1f}" stroke-dasharray="{4 * stroke},{3 * stroke}"/></g>')
    parts.append("</svg>")
    return "\n".join(parts)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--region", required=True, help=f"Allen acronym(s), e.g. {R.EXAMPLES}")
    ap.add_argument("--landmarks", choices=list(R.LANDMARK_SETS), default=None)
    ap.add_argument("--ap", type=float, nargs="*", default=None)
    ap.add_argument("--from-records", default=None, help="folder of registration JSONs; uses their AP values")
    ap.add_argument("--out", default=None)
    ap.add_argument("--smooth-um", type=float, default=15.0)
    args = ap.parse_args()
    try:
        R.configure(args.region, args.landmarks)
    except ValueError as e:
        raise SystemExit(str(e))
    aps = list(args.ap or [])
    if args.from_records:
        aps += [json.load(open(f))["plane"]["ap_um"] for f in glob.glob(str(Path(args.from_records) / "*.json"))
                if not Path(f).name.startswith("_")]
    aps = sorted({round(a / R.RES) * R.RES for a in aps})
    if not aps:
        raise SystemExit("give --ap values or --from-records")
    out = Path(args.out) if args.out else Path(".")
    out.mkdir(parents=True, exist_ok=True)
    atlas = R.Atlas()
    for a in aps:
        f = out / f"CCF_AP{a:.0f}_bregma{R.bregma_mm(a):+.2f}.svg"
        f.write_text(plate(atlas, a, args.smooth_um), encoding="utf-8")
        print(f.name)


if __name__ == "__main__":
    main()
