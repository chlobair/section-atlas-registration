"""
export_counts.py - collect the cells counted in register_count.py into tables and QC images.

Reads   <oriented>/_register/*.json and _settings.json (the counted region)
Writes  <oriented>/_register/results/
          cells.csv              one row per clicked cell: section, animal, position, atlas
                                 coordinates, ~bregma, Allen region, subdivision of the
                                 counted region (blank if outside it), side
          counts_by_section.csv  per section: cells in each subdivision (injected side),
                                 total within, around (outside the region), contralateral,
                                 bregma, audit flags
          counts_by_animal.csv   the same summed per animal, with fractions
          counts_by_region.csv   per section and side: cells in every Allen region that
                                 has any, i.e. the counts around the region
          qc/<section>.png       close-up: DAPI + FITC, atlas outlines, cells colored by
                                 subdivision; check every one before trusting the numbers
        <oriented>/_register/animals.csv   section -> animal. Written once with the file
                                 name up to the first underscore; edit it if that is
                                 wrong (it is never overwritten).

Only locked sections with at least one clicked cell are counted (sections without
cells were not analysed, not "zero cells"). A section whose boundaries were edited after
FITC was shown is still counted but flagged (edited_after_fitc = 1).

Usage:
    python export_counts.py <oriented folder>
    python export_counts.py <oriented folder> --exclude <section>.tif --out results
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

import reg_model as R
from register_count import Section, setup_region


def hex_rgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def guess_animal(name: str) -> str:
    return Path(name).stem.split("_")[0]


def animal_map(reg_dir: Path, names):
    p = reg_dir / "animals.csv"
    known = {}
    if p.exists():
        with open(p, newline="") as fh:
            known = {r["section"]: r["animal"] for r in csv.DictReader(fh)}
    added = [n for n in names if n not in known]
    for n in added:
        known[n] = guess_animal(n)
    if added:
        with open(p, "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["section", "animal"])
            for n in sorted(known):
                w.writerow([n, known[n]])
    return known


def qc_png(s: Section, T, cells, cls, out_png: Path):
    from PIL import Image, ImageDraw
    from skimage.segmentation import find_boundaries
    box = s.rec["crop_um"]
    ds = 2                                         # 1.3 um/px in the PNG
    d = s.read_crop("DAPI", box)[::ds, ::ds].astype(np.float32)
    f = s.read_crop("FITC", box)[::ds, ::ds].astype(np.float32)

    def nm(x, p):
        lo, hi = np.percentile(x, p); return np.clip((x - lo) / (hi - lo + 1e-9), 0, 1)
    d, f = nm(d, (1, 99.8)) * 0.7, nm(f, (50, 99.99))
    rgb = np.dstack([d, np.maximum(d, f), d])
    # atlas outlines on the PNG grid
    y0, y1, x0, x1 = box
    step = s.px_um * ds
    h, w = rgb.shape[:2]
    g = s.atlas.group_of(R.render_ids(s.atlas, T, s.rec["plane"], y0, x0, step, h, w))
    edge = find_boundaries(g, mode="inner")
    col = np.zeros((h, w, 3))
    for k, hexc in s.atlas.group_colors.items():
        c = np.array([int(hexc[i:i + 2], 16) for i in (1, 3, 5)]) / 255
        col[g == k] = c
    rgb[edge] = col[edge]
    img = Image.fromarray((rgb * 255).astype(np.uint8))
    dr = ImageDraw.Draw(img)
    r = 10 / step
    sub_colors = {name: hex_rgb(col) for _acr, name, col in R.GROUPS if name in R.TARGETS}
    for (y, x), (_acr, sub, hemi) in zip(cells, cls):
        cy, cx = (y - y0) / step, (x - x0) / step
        c = sub_colors.get(sub, (255, 255, 255)) if hemi == "injected" else (128, 128, 128)
        dr.ellipse([cx - r, cy - r, cx + r, cy + r], outline=c, width=2)
    counts = {p: sum(1 for c in cls if c[1] == p and c[2] == "injected") for p in R.TARGETS}
    dr.text((10, 10), f"{s.name}   ~bregma {R.bregma_mm(s.rec['plane']['ap_um']):+.2f}   "
                      + "  ".join(f"{k} {v}" for k, v in counts.items()), fill=(255, 255, 0))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="folder of oriented TIFFs with a _register subfolder")
    ap.add_argument("--region", default=None, help="override the region saved in _register/_settings.json")
    ap.add_argument("--landmarks", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--no-qc", action="store_true")
    ap.add_argument("--out", default=None, help="results folder (default <oriented>/_register/results)")
    ap.add_argument("--exclude", nargs="*", default=[], help="section file names to leave out (reason goes in the log)")
    args = ap.parse_args()
    folder = Path(args.folder)
    reg_dir = folder / "_register"
    out = Path(args.out) if args.out else reg_dir / "results"
    out.mkdir(parents=True, exist_ok=True)
    recs = sorted(p for p in reg_dir.glob("*.json") if not p.name.startswith("_"))
    names = [json.loads(p.read_text(encoding="utf-8"))["file"] for p in recs]
    for x in args.exclude:
        if x in names:
            print(f"{x}: excluded on the command line")
    names = [n for n in names if n not in set(args.exclude)]
    animals = animal_map(reg_dir, names)
    if not setup_region(folder, args.region, args.landmarks):
        raise SystemExit("no region set: run register_count.py on this folder first, or pass --region")
    print("region:", R.describe())
    atlas = R.Atlas()

    cell_rows, sec_rows, region_rows = [], [], []
    T_ = R.TARGETS
    inside = {atlas.id2acr[i] for i in atlas.target_ids if i in atlas.id2acr}
    for name in names:
        s = Section(folder, name, atlas, {"ap_um": R.DEFAULT_AP_UM, "yaw_deg": 0, "pitch_deg": 0})
        r = s.rec
        if not r.get("locked"):
            print(f"{name}: not locked - skipped")
            continue
        if not r.get("cells"):
            print(f"{name}: no cells clicked - skipped (only sections with cells are analysed)")
            continue
        T = s.transform()
        cells = np.array(r["cells"], float).reshape(-1, 2)
        cls = s.classify_cells(T, cells)
        pl = T(cells) if len(cells) else np.zeros((0, 2))
        aps = atlas.ap_of(pl[:, 0], pl[:, 1], r["plane"]) if len(cells) else np.zeros(0)
        for k, ((y, x), (dv, ml), apu, (acr, sub, hemi)) in enumerate(zip(cells, pl, aps, cls)):
            cell_rows.append({"animal": animals[name], "section": name, "cell": k + 1,
                              "x_um": round(x, 1), "y_um": round(y, 1), "dv_um": round(dv, 1),
                              "ml_um": round(ml, 1), "ap_um": round(float(apu), 1),
                              "bregma_mm": round(float(R.bregma_mm(apu)), 3), "region": acr,
                              "subdivision": sub, "side": hemi})
        tally = {}
        for acr, _sub, hemi in cls:
            tally[(hemi, acr)] = tally.get((hemi, acr), 0) + 1
        for (hemi, acr), k in sorted(tally.items(), key=lambda kv: (kv[0][0] != "injected", -kv[1], kv[0][1])):
            region_rows.append({"animal": animals[name], "section": name, "side": hemi, "region": acr,
                                "in_counted_region": int(acr in inside), "cells": k})
        inj = [c for c in cls if c[2] == "injected"]
        n = {p: sum(1 for c in inj if c[1] == p) for p in T_}
        # boundaries set with FITC already seen: unlocked after FITC, or re-fitted after a flip
        edited_after = int(any(h["event"] in ("unlock_after_fitc_shown", "flipped_lr") for h in r["history"]))
        box = r["crop_um"]
        cy, cx = (box[0] + box[1]) / 2, (box[2] + box[3]) / 2
        c_pl = T(np.array([[cy, cx]]))[0]
        sec_rows.append({"animal": animals[name], "section": name,
                         "bregma_mm_at_region": round(float(R.bregma_mm(atlas.ap_of(c_pl[0], c_pl[1], r["plane"]))), 3),
                         **n, "within_total": sum(n.values()), "around": len(inj) - sum(n.values()),
                         "contralateral": len(cls) - len(inj),
                         "n_landmarks": sum(1 for l in r["landmarks"] if l.get("enabled", True)),
                         "edited_after_fitc": edited_after})
        if not args.no_qc:
            qc_png(s, T, cells, cls, out / "qc" / (Path(name).stem + ".png"))
        print(f"{name}: {len(cells)} cells  " + "  ".join(f"{p} {v}" for p, v in n.items())
              + ("   [edited after FITC]" if edited_after else ""))

    def write(path, rows):
        if not rows:
            return
        try:
            fh = open(path, "w", newline="")
        except PermissionError:          # file open in another program
            path = path.with_name(path.stem + "_NEW" + path.suffix)
            print(f"{path.name.replace('_NEW', '')} is locked - wrote {path.name} instead")
            fh = open(path, "w", newline="")
        with fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    write(out / "cells.csv", cell_rows)
    write(out / "counts_by_section.csv", sec_rows)
    write(out / "counts_by_region.csv", region_rows)
    keys = list(T_) + ["within_total", "around", "contralateral"]
    by_animal = {}
    for row in sec_rows:
        a = by_animal.setdefault(row["animal"], {"animal": row["animal"], "sections": 0, **{k: 0 for k in keys}})
        a["sections"] += 1
        for k in keys:
            a[k] += row[k]
    for a in by_animal.values():
        for p in T_:
            a[f"frac_{p}"] = round(a[p] / a["within_total"], 3) if a["within_total"] else ""
    write(out / "counts_by_animal.csv", sorted(by_animal.values(), key=lambda a: a["animal"]))
    print(f"\n{len(sec_rows)} locked sections, {len(cell_rows)} cells -> {out}")
    print(f"check the section -> animal mapping in {reg_dir / 'animals.csv'}")


if __name__ == "__main__":
    main()
