"""
export_overlay_svg.py - the fitted atlas outlines of each section as an SVG, for figures.

For every oriented section that has a registration record, writes next to its TIFF:

    <oriented folder>/<section>_atlas_overlay.svg

The outlines are exactly the ones register_count.py draws (same plane, starting fit,
nudges and landmarks), in the PIXEL coordinates of the oriented TIFF
(viewBox = "0 0 <tif width> <tif height>"), and the SVG opens at the section's true
physical size in mm. It contains an invisible rectangle, "image_frame", exactly the
size of the whole TIFF, so the SVG's bounding box IS the image. In Illustrator:

    1. File > Place the TIFF (or a crop-free export of it).
    2. File > Place the SVG.
    3. Make the SVG exactly as wide as the TIFF (lock proportions) and align their
       top-left corners (Align panel, or type the same X/Y with the top-left reference
       point). They now line up exactly. Group them, then scale/crop together.

Each structure is its own named group (brain outline, ventricles, tracts, the counted
region's subdivisions, ...) so it can be hidden, recolored or restroked.

Lines are smoothed by a Gaussian of --smooth-um (default 15 um) before contouring; the
atlas itself is 25 um voxels, so this removes the voxel staircase without moving any
boundary by more than the atlas resolution. --smooth-um 0 gives the raw staircase.

Sections whose boundaries are not locked yet are still exported but marked
"NOT LOCKED" in the SVG and in the printout - re-run after you finish them.

Usage:
    python export_overlay_svg.py <oriented folder>
    python export_overlay_svg.py <oriented folder> --only <section>.tif --stroke 4
    python export_overlay_svg.py <oriented folder> --with-image   # adds a hidden low-res DAPI layer
"""
from __future__ import annotations

import argparse
import base64
import io
import json
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import tifffile
from scipy import ndimage as ndi
from skimage import measure

import orient_common as O
import reg_model as R
from register_count import setup_region

GRID_UM = 5.0            # sampling grid for the outlines


def section_paths(atlas, rec, W_px, H_px, px_um, smooth_um, grid_um=GRID_UM):
    """{group name: [polyline (N,2) in TIFF pixel x,y]} for one section."""
    T = R.Transform(np.array(rec["A0"]), rec["landmarks"])
    h, w = int(H_px * px_um / grid_um), int(W_px * px_um / grid_um)
    ids = R.render_ids(atlas, T, rec["plane"], 0, 0, grid_um, h, w)
    g = atlas.group_of(ids)
    out = {}
    sig = smooth_um / grid_um
    for k, (_acr, name, _c) in enumerate(R.GROUPS, start=1):
        m = ids > 0 if name == "brain outline" else g == k
        if not m.any():
            continue
        f = ndi.gaussian_filter(np.pad(m, 1).astype(np.float32), sig) if sig > 0 else np.pad(m, 1).astype(np.float32)
        polys = []
        for c in measure.find_contours(f, 0.5):
            c = c - 1                                   # undo pad
            if len(c) < 4:
                continue
            area = 0.5 * abs(np.dot(c[:, 0], np.roll(c[:, 1], 1)) - np.dot(c[:, 1], np.roll(c[:, 0], 1)))
            if area * grid_um ** 2 < 2000:              # specks < 0.002 mm2
                continue
            c = measure.approximate_polygon(c, tolerance=0.3)
            # grid index -> section um -> TIFF pixel;  (row, col) -> (x, y)
            xy = np.column_stack([(c[:, 1] + 0.5) * grid_um / px_um, (c[:, 0] + 0.5) * grid_um / px_um])
            polys.append(xy)
        if polys:
            out[name] = polys
    return out


def preview_png_b64(thumb_dapi):
    from PIL import Image
    d = thumb_dapi.astype(np.float32)
    lo, hi = np.percentile(d, (1, 99.8))
    img = Image.fromarray((np.clip((d - lo) / (hi - lo + 1e-9), 0, 1) * 255).astype(np.uint8))
    buf = io.BytesIO(); img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def write_svg(path, paths, W_px, H_px, meta, stroke, preview_b64=None):
    colors = {g[1]: g[2] for g in R.GROUPS}
    wmm, hmm = W_px * meta["px_um"] / 1000, H_px * meta["px_um"] / 1000
    L = ['<?xml version="1.0" encoding="UTF-8"?>',
         f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
         f'width="{wmm:.4f}mm" height="{hmm:.4f}mm" viewBox="0 0 {W_px} {H_px}">',
         f'<title>{escape(meta["file"])} atlas overlay</title>',
         f'<desc>{escape(json.dumps(meta))}</desc>',
         # invisible frame = the TIFF's full extent, so the artwork's bounding box IS the image
         f'<rect id="image_frame" x="0" y="0" width="{W_px}" height="{H_px}" fill="none" stroke="none"/>']
    if preview_b64:
        L.append(f'<g id="DAPI_preview_hidden" style="display:none"><image x="0" y="0" width="{W_px}" '
                 f'height="{H_px}" preserveAspectRatio="none" xlink:href="data:image/png;base64,{preview_b64}"/></g>')
    for name, polys in paths.items():
        gid = name.replace("/", "_").replace(" ", "_")
        L.append(f'<g id="{gid}" fill="none" stroke="{colors[name]}" stroke-width="{stroke}" '
                 f'stroke-linejoin="round" stroke-linecap="round">')
        for xy in polys:
            d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in xy) + " Z"
            L.append(f'<path d="{d}"/>')
        L.append("</g>")
    L.append("</svg>")
    path.write_text("\n".join(L), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="folder of oriented TIFFs with a _register subfolder")
    ap.add_argument("--out", default=None, help="output folder (default: next to the TIFFs)")
    ap.add_argument("--region", default=None, help="override the region saved in _register/_settings.json")
    ap.add_argument("--only", default=None, help="one section file name")
    ap.add_argument("--smooth-um", type=float, default=15.0)
    ap.add_argument("--stroke", type=float, default=20.0, help="line width in TIFF pixels (0.65 um each)")
    ap.add_argument("--with-image", action="store_true", help="embed a hidden low-res DAPI layer for checking")
    args = ap.parse_args()

    folder = Path(args.folder)
    out_dir = Path(args.out) if args.out else folder
    if not setup_region(folder, args.region):
        raise SystemExit("no region set: run register_count.py on this folder first, or pass --region")
    out_dir.mkdir(parents=True, exist_ok=True)
    atlas = R.Atlas()
    tifs = sorted(folder.glob("*.tif"))
    if args.only:
        tifs = [t for t in tifs if t.name == args.only]
    for tif in tifs:
        rp = folder / "_register" / (tif.stem + ".json")
        if not rp.exists():
            print(f"{tif.name}: no registration record - skipped")
            continue
        rec = json.loads(rp.read_text(encoding="utf-8"))
        with tifffile.TiffFile(tif) as t:
            H_px, W_px = t.series[0].shape[-2:]
        _names, px_um = O.read_meta(tif)
        paths = section_paths(atlas, rec, W_px, H_px, px_um, args.smooth_um)
        pl = rec["plane"]
        meta = {"file": tif.name, "locked": bool(rec.get("locked")), "px_um": px_um,
                "ap_um": pl["ap_um"], "bregma_mm_approx": round(float(R.bregma_mm(pl["ap_um"])), 3),
                "yaw_deg": pl["yaw_deg"], "pitch_deg": pl["pitch_deg"],
                "n_landmarks": sum(1 for l in rec["landmarks"] if l.get("enabled", True)),
                "smooth_um": args.smooth_um, "atlas": "Allen CCFv3 25 um (brainglobe allen_mouse_25um)",
                "record_saved": rec.get("saved"), "exported": datetime.now().isoformat(timespec="seconds")}
        prev = None
        if args.with_image:
            prev = preview_png_b64(np.load(folder / "_register" / "thumbs" / (tif.stem + ".npy"))[0])
        out = out_dir / (tif.stem + "_atlas_overlay.svg")
        write_svg(out, paths, W_px, H_px, meta, args.stroke, prev)
        n = sum(len(v) for v in paths.values())
        print(f"{out.name}: {len(paths)} structures, {n} outlines" + ("" if meta["locked"] else "   NOT LOCKED"))


if __name__ == "__main__":
    main()
