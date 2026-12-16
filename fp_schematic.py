"""
fp_schematic.py - fiber placement schematic from fp_placement.py records (atlas outlines, no tissue).

One Allen CCFv3 coronal plate (--ap; default the centre of the targeted region), one hemisphere:
    region boundaries   thin light grey
    key structures      the targeted region's subdivisions and the landmark structures, darker grey, labelled
    GCaMP               translucent fill per mouse (overlaps stay visible), same color as its tip
    fiber tips          one dot per mouse
    legend              mouse, color, and the tip's real AP (~bregma)
Every placement is projected onto this plate: its DV and ML (from the atlas registration) are
kept, its AP is not - the legend gives each tip's true level. All mirrored to the same side.

Per mouse: the marked tip CLOSEST to the plate's AP; the GCaMP area from that same section.
No fiber tracks.

Writes <folder>/_fp/results/fp_placement_schematic.svg (+ .png preview, + _table.csv)

Usage:
    python fp_schematic.py <folder of TIFFs> [--ap 6500] [--include-not-done] [--exclude MOUSE ...]

The targeted region is read from <folder>/_fp/_settings.json (written by fp_placement.py).
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

import fp_common as C
import reg_model as R

from export_atlas_plates import contours, path_d, GRID, GRID_ALL

COLORS = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00", "#a65628", "#f781bf", "#17becf",
          "#bcbd22", "#666666", "#1b9e77", "#d95f02"]
LABEL = {"BLA/LA/BMA": "BLA", "MEA": "MEA", "striatum": "CP", "pallidum/SI": "GP/SI", "hippocampus": "HPF",
         "thalamus": "TH", "hypothalamus": "HY", "cerebellum": "CB", "4th ventricle": "V4", "PB": "PB", "LC": "LC", "CEA": "CEA"}


def densify(poly, step=10.0):
    p = np.vstack([poly, poly[:1]])
    out = [p[0]]
    for a, b in zip(p[:-1], p[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        out += [a + (b - a) * k / n for k in range(1, n + 1)]
    return np.array(out[:-1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="folder of histology TIFFs with an _fp subfolder")
    ap.add_argument("--ap", type=float, default=None,
                    help="plate AP, CCF um (default: centre of the targeted region; 6500 = ~bregma -1.10)")
    ap.add_argument("--region", default=None, help="override the region saved in _fp/_settings.json")
    ap.add_argument("--include-not-done", action="store_true", help="also use sections not marked done")
    ap.add_argument("--exclude", nargs="*", default=[], help="mouse IDs to leave out")
    args = ap.parse_args()
    folder = Path(args.folder); inv = C.inventory(folder)
    if not C.setup_region(folder, args.region):
        raise SystemExit("no region set: run fp_placement.py on this folder first, or pass --region")
    atlas = R.Atlas(); MLC = atlas.ML_C
    plate_ap = round((args.ap if args.ap is not None else R.DEFAULT_AP_UM) / R.RES) * R.RES
    key = list(R.TARGETS) + [g[1] for g in R.GROUPS if g[1] != "brain outline" and g[1] not in R.TARGETS]
    label = {**LABEL, **{t: t for t in R.TARGETS}}
    plane0 = {"ap_um": plate_ap, "yaw_deg": 0.0, "pitch_deg": 0.0}

    # ---- one placement per mouse
    cand = {}
    for p in sorted((folder / "_fp").glob("*__s*.json")):
        r = C.load_json(p)
        if not r.get("tip") or r.get("A0") is None or not (r.get("done") or args.include_not_done):
            continue
        T = R.Transform(np.array(r["A0"]), r["landmarks"])
        q = T(np.array([r["tip"]]))[0]
        tip_ap = float(atlas.ap_of(q[0], q[1], r["plane"]))
        flip = q[1] < MLC
        mir = (lambda a: np.column_stack([a[:, 0], 2 * MLC - a[:, 1]])) if flip else (lambda a: a)
        gcs = [mir(T(densify(np.asarray(g, float)))) for g in r.get("gcamp", []) if len(g) >= 3]
        tip = mir(q[None])[0]
        mouse = inv.get(r["file"], {}).get("mouse", r["mouse"])
        if mouse in args.exclude:
            continue
        cand.setdefault(mouse, []).append({"section": p.stem, "tip": tip, "tip_ap": tip_ap, "gcamp": gcs,
                                           "flip": flip})
    mice = sorted(cand)
    pick = {m: min(v, key=lambda c: abs(c["tip_ap"] - plate_ap)) for m, v in cand.items()}
    col = {m: COLORS[i % len(COLORS)] for i, m in enumerate(mice)}

    # ---- plate geometry
    H, W = atlas.shape[1] * R.RES, atlas.shape[2] * R.RES
    dv, ml = np.meshgrid(np.arange(0, H, GRID) + GRID / 2, np.arange(0, W, GRID) + GRID / 2, indexing="ij")
    ids = atlas.ids_at(dv, ml, plane0)
    ids[:, : int(round(MLC / GRID))] = 0          # one hemisphere only: real geometry, no clipping mask
    g = atlas.group_of(ids)
    brain = ids > 0
    rows_, cols_ = np.where(brain.any(1))[0], np.where(brain.any(0))[0]
    y0, y1 = rows_[0] * GRID - 150, rows_[-1] * GRID + 150
    x0, x1 = MLC - 100, cols_[-1] * GRID + 150                 # one hemisphere (the ml > midline side)
    vb = f"{x0:.0f} {y0:.0f} {x1 - x0:.0f} {y1 - y0:.0f}"
    sw = 8.0
    svg = ['<?xml version="1.0" encoding="UTF-8"?>',
           f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" width="{(x1 - x0) / 1000:.3f}mm" height="{(y1 - y0) / 1000:.3f}mm" viewBox="{vb}">',
           f'<title>FP placements, Allen CCFv3 AP {plate_ap:.0f} um (~bregma {R.bregma_mm(plate_ap):+.2f} mm)</title>',
           f'<rect id="frame" x="{x0:.0f}" y="{y0:.0f}" width="{x1 - x0:.0f}" height="{y1 - y0:.0f}" fill="#ffffff" stroke="none"/>']
    def layer(name, extra=""):
        return f'<g id="{name}" inkscape:groupmode="layer" inkscape:label="{name}"{extra}>'
    geo = {"regions": [], "key": {}, "outline": []}
    # all region boundaries
    ids_c = ids[:: int(GRID_ALL / GRID), :: int(GRID_ALL / GRID)]
    svg.append(layer("regions_all", f' fill="none" stroke="#d0d0d0" stroke-width="{sw * 0.6}"'))
    for rid in np.unique(ids_c):
        if rid:
            for xy in contours(ids_c == rid, GRID_ALL, 15.0, min_area_um2=4000):
                svg.append(f'<path d="{path_d(xy)}"/>'); geo["regions"].append(xy)
    svg.append("</g>")
    # key structures
    names = [gr[1] for gr in R.GROUPS]
    svg.append(layer("key_structures", f' fill="none" stroke="#555555" stroke-width="{sw * 1.3}" stroke-linejoin="round"'))
    labels = []
    for nm in key:
        k = names.index(nm) + 1; m = g == k
        if not m.any():
            continue
        polys = contours(m, GRID, 15.0)
        geo["key"][nm] = polys
        svg.append(f'<g id="{escape(nm.replace("/", "_").replace(" ", "_"))}">' + "".join(f'<path d="{path_d(xy)}"/>' for xy in polys) + "</g>")
        if nm in label:
            right = m.copy(); right[:, : int(MLC / GRID)] = False
            if right.sum() * GRID ** 2 > 20000:
                from scipy import ndimage as ndi
                cy, cx = ndi.center_of_mass(right); labels.append((cx * GRID, cy * GRID, label[nm]))
    svg.append("</g>")
    for xy in contours(brain, GRID, 15.0):
        geo["outline"].append(xy)
    svg.append(layer("brain_outline", f' fill="none" stroke="#000000" stroke-width="{sw * 2}"')
               + "".join(f'<path d="{path_d(xy)}"/>' for xy in geo["outline"]) + "</g>")
    svg.append(layer("midline") + f'<line x1="{MLC:.0f}" y1="{y0:.0f}" x2="{MLC:.0f}" y2="{y1:.0f}" stroke="#999999" '
               f'stroke-width="{sw}" stroke-dasharray="60,40"/></g>')
    # GCaMP + tips
    svg.append(layer("GCaMP"))
    for m in mice:
        c = pick[m]
        svg.append(layer(f"GCaMP_{m}") + "".join(
            '<path d="M' + " L".join(f"{x:.0f},{y:.0f}" for y, x in gp) + f' Z" fill="{col[m]}" fill-opacity="0.22" '
            f'stroke="{col[m]}" stroke-opacity="0.6" stroke-width="{sw}"/>' for gp in c["gcamp"]) + "</g>")
    svg.append("</g>")
    svg.append(layer("fiber_tips"))
    for m in mice:
        y, x = pick[m]["tip"]
        svg.append(layer(f"tip_{m}") + f'<circle cx="{x:.0f}" cy="{y:.0f}" r="70" fill="{col[m]}" stroke="#000000" stroke-width="{sw * 1.5}"/></g>')
    svg.append("</g>")
    svg.append(layer("labels", ' font-family="Arial" font-size="170" fill="#444444" text-anchor="middle"')
               + "".join(f'<text x="{x:.0f}" y="{y:.0f}">{t}</text>' for x, y, t in labels) + "</g>")
    lx, ly = x1 - 2300, y0 + 250
    svg.append(layer("legend", ' font-family="Arial" font-size="150"'))
    svg.append(f'<text x="{lx:.0f}" y="{ly:.0f}" font-weight="bold">~bregma {R.bregma_mm(plate_ap):+.2f} mm</text>')
    for i, m in enumerate(mice):
        yy = ly + 230 * (i + 1)
        svg.append(f'<circle cx="{lx + 60:.0f}" cy="{yy - 50:.0f}" r="55" fill="{col[m]}" stroke="#000" stroke-width="10"/>'
                   f'<text x="{lx + 160:.0f}" y="{yy:.0f}">{m} ({R.bregma_mm(pick[m]["tip_ap"]):+.2f})</text>')
    svg.append("</g></svg>")
    out = folder / "_fp" / "results"; out.mkdir(parents=True, exist_ok=True)
    (out / "fp_placement_schematic.svg").write_text("\n".join(svg), encoding="utf-8")

    with open(out / "fp_placement_schematic_table.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["mouse", "color", "section_used", "tip_bregma_AP_mm", "tip_DV_ccf_um", "tip_ML_from_midline_mm",
                    "region_at_tip_on_plate", "sections_with_tips"])
        for m in mice:
            c = pick[m]; y, x = c["tip"]
            reg = atlas.id2acr.get(int(atlas.ids_at(np.array([y]), np.array([x]), plane0)[0]), "?")
            w.writerow([m, col[m], c["section"], round(float(R.bregma_mm(c["tip_ap"])), 3), round(y), round((x - MLC) / 1000, 3),
                        reg, len(cand[m])])

    # ---- PNG preview (same geometry)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 8))
    for xy in geo["regions"]:
        ax.plot(xy[:, 0], xy[:, 1], color="#d0d0d0", lw=0.4)
    for polys in geo["key"].values():
        for xy in polys:
            ax.plot(xy[:, 0], xy[:, 1], color="#555555", lw=0.9)
    for xy in geo["outline"]:
        ax.plot(xy[:, 0], xy[:, 1], color="k", lw=1.4)
    for m in mice:
        for gp in pick[m]["gcamp"]:
            ax.fill(gp[:, 1], gp[:, 0], color=col[m], alpha=0.22, ec=col[m], lw=0.6)
    for m in mice:
        y, x = pick[m]["tip"]
        ax.scatter(x, y, s=55, color=col[m], edgecolor="k", lw=0.8, zorder=5,
                   label=f"{m} ({R.bregma_mm(pick[m]['tip_ap']):+.2f})")
    for x, y, t in labels:
        ax.text(x, y, t, fontsize=7, color="#444", ha="center")
    ax.set_xlim(MLC, x1); ax.set_ylim(y1, y0); ax.set_aspect("equal"); ax.axis("off")
    ax.legend(fontsize=7, loc="upper right", title=f"~bregma {R.bregma_mm(plate_ap):+.2f} mm", title_fontsize=8)
    fig.savefig(out / "fp_placement_schematic.png", dpi=200, bbox_inches="tight"); plt.close(fig)
    print("mice:", len(mice))
    for m in mice:
        print(f"  {m}: {pick[m]['section']}  tip ~bregma {R.bregma_mm(pick[m]['tip_ap']):+.2f}")
    print("->", out / "fp_placement_schematic.svg")


if __name__ == "__main__":
    main()
