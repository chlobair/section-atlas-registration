"""
apply_orientation.py - write full-resolution oriented TIFFs from the table that
orient_slices.py saved (<folder>/_orient/orientation.csv).

For every image marked reviewed and not excluded:
    <folder>/oriented/<same name>.tif   ImageJ hyperstack, chosen channels only,
                                        same pixel size, oriented exactly as previewed
The source TIFFs are never modified. Oriented copies of images you later exclude are
moved to oriented/_excluded/ (not deleted).

Flips and 90-degree turns move pixels without changing them. A fine angle
interpolates (bilinear) and grows the canvas; the new corners are 0.

Re-running only rewrites images whose orientation changed since the last run
(tracked in oriented/_applied.csv). It also writes oriented/_contact_sheet.png
so you can check at a glance that every section is dorsal-up, injected-right.

Usage:
    python apply_orientation.py <folder of TIFFs>                       # DAPI + FITC
    python apply_orientation.py <folder of TIFFs> --channels DAPI,FITC,CY5
"""
from __future__ import annotations

import argparse
import csv
import os
import time
from pathlib import Path

import numpy as np
import tifffile

import orient_common as O


def key(o: O.Orientation, chans) -> str:
    o = o.normalized()
    return f"{o.flip_lr}|{o.k90}|{o.angle:.2f}|{','.join(chans)}"


def contact_sheet(folder: Path, table, names, out_png: Path, peak=()):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(names)
    cols = min(8, max(n, 1)); rows = int(np.ceil(n / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(3 * cols, 2.4 * rows), squeeze=False)
    for ax in axs.flat:
        ax.axis("off")
    for ax, name in zip(axs.flat, names):
        th = O.get_thumb(folder, name, peak)
        ch = [c.upper() for c in O.read_meta(folder / name)[0]]
        d = O.orient_plane(th[ch.index("DAPI")].astype(np.float32), table[name]) if "DAPI" in ch else None
        g = O.orient_plane(th[ch.index("FITC")].astype(np.float32), table[name]) if "FITC" in ch else None

        def nm(x, p):
            lo, hi = np.percentile(x, p); return np.clip((x - lo) / (hi - lo + 1e-9), 0, 1)
        d = nm(d, (1, 99.8)) * 0.6 if d is not None else 0
        g = nm(g, (90, 99.95)) if g is not None else 0
        ax.imshow(np.dstack([d, np.maximum(d, g), d]))
        ax.axvline(ax.get_xlim()[1] / 2, color="y", lw=0.5, alpha=0.6)
        ax.set_title(name[:-4], fontsize=7)
    fig.suptitle("oriented: dorsal up, injected (FITC) side on the RIGHT", fontsize=10)
    plt.tight_layout()
    fig.savefig(out_png, dpi=80)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="folder of TIFFs with an _orient/orientation.csv")
    ap.add_argument("--channels", default="DAPI,FITC", help="channels to keep, by name")
    ap.add_argument("--out", default=None, help="output folder (default <folder>/oriented)")
    ap.add_argument("--peak", default="", help="as in orient_slices.py, for the contact sheet only")
    args = ap.parse_args()

    folder = Path(args.folder)
    out = Path(args.out) if args.out else folder / "oriented"
    out.mkdir(parents=True, exist_ok=True)
    want = [c.strip().upper() for c in args.channels.split(",") if c.strip()]
    table = O.load_table(folder)
    todo = [n for n in sorted(table) if table[n].reviewed and not table[n].exclude]
    skipped = [n for n in sorted(table) if not table[n].reviewed]
    excluded = [n for n in sorted(table) if table[n].exclude]

    applied_csv = out / "_applied.csv"
    applied = {}
    if applied_csv.exists():
        with open(applied_csv, newline="") as fh:
            applied = {r["file"]: r["key"] for r in csv.DictReader(fh)}

    written = 0
    for i, name in enumerate(todo, 1):
        o = table[name].normalized()
        names, px_um = O.read_meta(folder / name)
        names = [c.upper() for c in names]
        idx = [names.index(c) for c in want if c in names]
        chans = [names[j] for j in idx]
        k = key(o, chans)
        dst = out / name
        if dst.exists() and applied.get(name) == k:
            print(f"[{i}/{len(todo)}] {name}: unchanged, skipping")
            continue
        t0 = time.time()
        src = tifffile.memmap(str(folder / name), mode="r")
        if src.ndim == 2:
            src = src[None]
        arr = np.stack([O.orient_plane(np.asarray(src[j]), o, order=1) for j in idx])
        del src
        tmp = dst.with_suffix(".tif.partial")
        tifffile.imwrite(tmp, arr, imagej=True,
                         resolution=(1 / px_um, 1 / px_um) if px_um else None,
                         metadata={"axes": "CYX", "unit": "um", "mode": "composite", "Labels": chans,
                                   "Info": f"source={name} flip_lr={o.flip_lr} k90={o.k90} angle={o.angle}"})
        os.replace(tmp, dst)
        applied[name] = k
        with open(applied_csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["file", "key"])
            w.writeheader()
            for f, kk in sorted(applied.items()):
                w.writerow({"file": f, "key": kk})
        written += 1
        print(f"[{i}/{len(todo)}] {name}: {arr.shape[2]}x{arr.shape[1]} {'+'.join(chans)}  "
              f"flip={o.flip_lr} rot90={o.k90 * 90} fine={o.angle:+.1f}  ({time.time() - t0:.0f}s)")

    # oriented copies of images since excluded are moved aside (not deleted) so oriented/
    # holds only the sections in use; un-reviewed ones are left in place but reported
    moved = []
    for name in excluded:
        if (out / name).exists():
            (out / "_excluded").mkdir(exist_ok=True)
            os.replace(out / name, out / "_excluded" / name)
            applied.pop(name, None)
            moved.append(name)
    if moved:
        with open(applied_csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["file", "key"])
            w.writeheader()
            for f, kk in sorted(applied.items()):
                w.writerow({"file": f, "key": kk})
        print("moved to oriented/_excluded (now excluded):", ", ".join(moved))
    stale = sorted(set(p.name for p in out.glob("*.tif")) - set(todo))
    contact_sheet(folder, table, todo, out / "_contact_sheet.png",
                  tuple(c.strip().upper() for c in args.peak.split(",") if c.strip()))
    print(f"\n{written} written, {len(todo) - written} unchanged, {len(excluded)} excluded, "
          f"{len(skipped)} not yet reviewed.  Contact sheet: {out / '_contact_sheet.png'}")
    if skipped:
        print("not reviewed yet:", ", ".join(skipped))
    if stale:
        print("oriented files exist for images now excluded or unreviewed:", ", ".join(stale))


if __name__ == "__main__":
    main()
