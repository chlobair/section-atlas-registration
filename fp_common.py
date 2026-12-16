"""
fp_common.py - shared pieces for the fiber-placement tools (fp_placement.py, fp_schematic.py).

Inventory (<folder>/_fp/files.csv, written once; edit it if anything is wrong):
    file, mouse, px_um, px_source, dapi_ch, gcamp_ch, meta_source, warning
  mouse      the file name up to the first underscore
  px_um      from the ImageJ 'Calibration #1' line, else the TIFF resolution tag, else 0.65 (flagged)
  dapi_ch / gcamp_ch  channel indices from the channel names (GCaMP = FITC/GFP/EGFP); else guessed
             (DAPI = channel with the higher median) and flagged
  meta_source  the original file the image came from, per its own metadata

Sections: one file can hold several brain sections; each boxed section is its own record
<folder>/_fp/<file stem>__s<N>.json  (crop in raw pixels, orientation, atlas fit, marks).
"""
from __future__ import annotations

import csv
import json
import os
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import tifffile

import orient_common as O

OVERVIEW_UM = 8.0          # overview pixel size
SECTION_UM = 2.6           # section display pixel size (fit + marking)
DEFAULT_PX = 0.65


def now():
    return datetime.now().isoformat(timespec="seconds")


def mouse_from_name(name: str) -> str:
    return Path(name).stem.split("_")[0]


def cache_dir(folder: Path) -> Path:
    return folder / "_fp" / "cache"


def setup_region(folder: Path, region=None, landmarks=None, ask=None):
    """Configure reg_model for this folder (the region the fibers target): --region, else the
    saved _fp/_settings.json, else ask(). Returns False if no region was given."""
    import reg_model as R
    saved = R.load_settings(folder / "_fp" / "_settings.json")
    while True:
        r = region or saved.get("region") or (ask() if ask else None)
        if not r:
            return False
        try:
            R.configure(r, landmarks or (saved.get("landmarks") if r == saved.get("region") else None))
            return True
        except ValueError as e:
            if not ask or region:
                raise SystemExit(str(e))
            print(e)
            saved = {}


def _meta(path: Path):
    with tifffile.TiffFile(path) as t:
        ij = t.imagej_metadata or {}
        info = ij.get("Info", "") or ""
        shape = t.series[0].shape
        xr = t.pages[0].tags.get("XResolution")
        res = xr.value[0] / xr.value[1] if xr and xr.value[1] else None
    return info, ij, shape, res


def inspect(path: Path) -> dict:
    """One inventory row for a TIFF."""
    row = {"file": path.name, "mouse": mouse_from_name(path.name), "px_um": DEFAULT_PX, "px_source": "default 0.65",
           "dapi_ch": "", "gcamp_ch": "", "meta_source": "", "warning": ""}
    try:
        info, ij, shape, res = _meta(path)
        if len(shape) == 2:
            shape = (1,) + tuple(shape)
        tifffile.memmap(str(path), mode="r")
    except Exception as e:
        row["warning"] = f"unreadable: {str(e)[:80]}"
        return row
    cal = re.search(r"Calibration #1 = \(([\d.]+)", info)
    if cal:
        row["px_um"], row["px_source"] = round(float(cal.group(1)), 5), "metadata Calibration #1"
    elif res and 0.5 < res < 10 and ij.get("unit") in ("micron", "um", "µm"):
        row["px_um"], row["px_source"] = round(1 / res, 5), "TIFF resolution"
    names = {}
    for k, nm in re.findall(r"Channel name #(\d+) = (\S+)", info):
        names[int(k) - 1] = nm.upper()
    if not names and ij.get("Labels"):
        names = {i: str(nm).upper() for i, nm in enumerate(ij["Labels"])}
    nC = shape[0]
    dapi = [i for i, n in names.items() if n == "DAPI" and i < nC]
    gc = [i for i, n in names.items() if n in ("FITC", "GFP", "EGFP") and i < nC]
    warn = []
    if dapi and gc:
        row["dapi_ch"], row["gcamp_ch"] = dapi[0], gc[0]
    else:
        m = tifffile.memmap(str(path), mode="r")
        if m.ndim == 2:
            row["dapi_ch"], row["gcamp_ch"] = 0, 0
            warn.append("single channel")
        else:
            med = [float(np.median(np.asarray(m[c, ::97, ::97]))) for c in range(m.shape[0])]
            d = int(np.argmax(med)); g = [c for c in range(m.shape[0]) if c != d][0]
            row["dapi_ch"], row["gcamp_ch"] = d, g
            warn.append("channels guessed (no names)")
        del m
    loc = re.search(r"Location = (.+)", info)
    if loc:
        row["meta_source"] = loc.group(1).strip()
    if row["px_source"].startswith("default"):
        warn.append("pixel size assumed 0.65")
    row["warning"] = "; ".join(warn)
    return row


def inventory(folder: Path, refresh=False):
    """Read or create <folder>/_fp/files.csv; new TIFFs are appended, existing rows never overwritten."""
    p = folder / "_fp" / "files.csv"
    rows = {}
    if p.exists():
        with open(p, newline="") as fh:
            rows = {r["file"]: r for r in csv.DictReader(fh)}
    added = False
    gone = [f for f in rows if not (folder / f).exists()]       # moved / deleted files drop out
    for f in gone:
        rows.pop(f); added = True
    for f in sorted(folder.glob("*.tif")):
        old = rows.get(f.name)
        if old is None or refresh or (old.get("stamp") and old.get("stamp") != _stamp(f)):
            new = {k: str(v) for k, v in inspect(f).items()}
            if old and not refresh:          # keep a hand-edited mouse ID
                new["mouse"] = old.get("mouse", new["mouse"])
            rows[f.name] = new
            added = True
        if not rows[f.name].get("stamp"):
            rows[f.name]["stamp"] = _stamp(f); added = True
    if added:
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["file", "mouse", "px_um", "px_source", "dapi_ch", "gcamp_ch",
                                               "meta_source", "warning", "stamp"])
            w.writeheader()
            for r in sorted(rows.values(), key=lambda r: r["file"]):
                r.setdefault("stamp", _stamp(folder / r["file"]))
                w.writerow(r)
    return rows


def _blockmean(m, ch, y0, y1, x0, x1, f):
    H, W = m.shape[-2:]                       # boxes drawn past the image edge are clipped to it
    y0, x0 = max(0, int(y0)), max(0, int(x0)); y1, x1 = min(H, int(y1)), min(W, int(x1))
    y1 = y0 + (y1 - y0) // f * f; x1 = x0 + (x1 - x0) // f * f
    out = np.zeros(((y1 - y0) // f, (x1 - x0) // f), np.float32)
    for y in range(y0, y1, f * 256):
        ye = min(y + f * 256, y1)
        b = np.asarray(m[ch, y:ye, x0:x1] if m.ndim == 3 else m[y:ye, x0:x1], np.float32)
        out[(y - y0) // f:(ye - y0) // f] = b.reshape((ye - y) // f, f, (x1 - x0) // f, f).mean((1, 3))
    return out


def _stamp(path: Path) -> str:
    st = path.stat()
    return f"{st.st_size}_{int(st.st_mtime)}"


def overview(folder: Path, row: dict):
    """(DAPI, GCaMP) of the whole file at ~OVERVIEW_UM per pixel, cached; returns (img, um_per_px)."""
    px = float(row["px_um"]); f = max(1, int(round(OVERVIEW_UM / px)))
    cache = cache_dir(folder); cache.mkdir(parents=True, exist_ok=True)
    cp = cache / f"{Path(row['file']).stem}__{_stamp(folder / row['file'])}__ov{f}.npy"
    if cp.exists():
        return np.load(cp), px * f
    m = tifffile.memmap(str(folder / row["file"]), mode="r")
    H, W = m.shape[-2:]
    img = np.stack([_blockmean(m, int(row[c]), 0, H, 0, W, f) for c in ("dapi_ch", "gcamp_ch")])
    del m
    np.save(cp, img)
    return img, px * f


def section_image(folder: Path, row: dict, crop_px, orient: dict):
    """(DAPI, GCaMP) of one boxed section at ~SECTION_UM per pixel, oriented; returns (img, um_per_px)."""
    px = float(row["px_um"]); f = max(1, int(round(SECTION_UM / px)))
    y0, y1, x0, x1 = [int(v) for v in crop_px]
    cache = cache_dir(folder); cache.mkdir(parents=True, exist_ok=True)
    cp = cache / f"{Path(row['file']).stem}__{_stamp(folder / row['file'])}__{y0}_{y1}_{x0}_{x1}__d{f}.npy"
    if cp.exists():
        raw = np.load(cp)
    else:
        m = tifffile.memmap(str(folder / row["file"]), mode="r")
        raw = np.stack([_blockmean(m, int(row[c]), y0, y1, x0, x1, f) for c in ("dapi_ch", "gcamp_ch")])
        del m
        np.save(cp, raw)
    o = O.Orientation("x", int(orient.get("flip_lr", 0)), int(orient.get("k90", 0)), float(orient.get("angle", 0.0)))
    return np.stack([O.orient_plane(c, o) for c in raw]), px * f


def section_paths(folder: Path, file: str):
    return sorted((folder / "_fp").glob(f"{Path(file).stem}__s*.json"))


def load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def save_json(p: Path, rec: dict):
    p.parent.mkdir(parents=True, exist_ok=True)
    rec["saved"] = now()
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    os.replace(tmp, p)
