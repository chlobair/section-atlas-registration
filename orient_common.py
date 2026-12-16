"""
orient_common.py - image orientation shared by the preview (orient_slices.py) and
the full-resolution writer (apply_orientation.py), so the written image matches
the preview.

An orientation is three numbers, always applied in this order to the RAW image:

    1. flip_lr   mirror left<->right            (lossless)
    2. k90       k quarter-turns counterclockwise (lossless)
    3. angle     fine rotation in degrees, counterclockwise positive
                 (interpolated; canvas grows so nothing is cropped, padding = 0)

Buttons in the GUI act on what is currently DISPLAYED; the compose_* functions
below convert "flip/rotate the displayed image" into the new (flip, k, angle)
triple for the raw image. Run this file to check that algebra.
"""
from __future__ import annotations

import csv
import os
from dataclasses import dataclass, asdict, fields
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage

THUMB_FACTOR = 16          # 0.65 um/px -> ~10.4 um/px previews
ORIENT_DIR = "_orient"     # per-folder: orientation.csv + thumbs/


@dataclass
class Orientation:
    file: str
    flip_lr: int = 0
    k90: int = 0
    angle: float = 0.0
    exclude: int = 0
    reviewed: int = 0
    note: str = ""

    def normalized(self):
        a = ((self.angle + 180.0) % 360.0) - 180.0
        return Orientation(self.file, int(self.flip_lr) % 2, int(self.k90) % 4, round(a, 2),
                           int(self.exclude), int(self.reviewed), self.note)


# ---- the transform ---------------------------------------------------------

def orient_plane(img: np.ndarray, o: Orientation, order: int = 1) -> np.ndarray:
    """Apply orientation to one 2D plane."""
    out = np.fliplr(img) if o.flip_lr else img
    out = np.rot90(out, o.k90 % 4)
    if abs(o.angle) > 1e-6:
        # ndimage.rotate with positive angle turns the image counterclockwise
        # as displayed (y down) - verified in self_test().
        out = ndimage.rotate(out, o.angle, reshape=True, order=order, mode="constant", cval=0,
                             prefilter=False)
    return np.ascontiguousarray(out)


def orient_stack(arr: np.ndarray, o: Orientation, order: int = 1) -> np.ndarray:
    """arr is (C, Y, X)."""
    return np.stack([orient_plane(p, o, order) for p in arr])


# ---- composing display-level operations -------------------------------------

def compose_rot(o: Orientation, quarter_turns_ccw: int) -> Orientation:
    return Orientation(o.file, o.flip_lr, o.k90 + quarter_turns_ccw, o.angle, o.exclude, o.reviewed, o.note).normalized()


def compose_flip_lr(o: Orientation) -> Orientation:
    # H . F(a) . R_k . H^f  =  F(-a) . R_-k . H^(f+1)
    return Orientation(o.file, 1 - o.flip_lr, -o.k90, -o.angle, o.exclude, o.reviewed, o.note).normalized()


def compose_flip_ud(o: Orientation) -> Orientation:
    # V = R_2 . H  ->  F(-a) . R_(2-k) . H^(f+1)
    return Orientation(o.file, 1 - o.flip_lr, 2 - o.k90, -o.angle, o.exclude, o.reviewed, o.note).normalized()


# ---- thumbnails -------------------------------------------------------------

def read_meta(path: Path):
    with tifffile.TiffFile(path) as t:
        ij = t.imagej_metadata or {}
        labels = ij.get("Labels") or []
        s = t.series[0]
        nC = s.shape[0] if len(s.shape) == 3 else 1
        xr = t.pages[0].tags.get("XResolution")
        px_um = xr.value[1] / xr.value[0] if xr else None
    names = list(labels[:nC]) if labels else [f"C{i+1}" for i in range(nC)]
    return names, px_um


def make_thumb(path: Path, factor: int = THUMB_FACTOR, peak_channels=()) -> np.ndarray:
    """Block-mean downsample of every channel, read in strips via memmap.

    Channels named in peak_channels use the 99th percentile of each block instead of
    the mean: thin axons (1-2 um) vanish in a 16x16 mean but survive a high percentile."""
    names = [c.upper() for c in read_meta(path)[0]]
    peak = {names.index(c) for c in peak_channels if c in names}
    m = tifffile.memmap(str(path), mode="r")
    if m.ndim == 2:
        m = m[None]
    C, H, W = m.shape
    h, w = H // factor, W // factor
    out = np.zeros((C, h, w), np.float32)
    rows = factor * 64
    for c in range(C):
        for y0 in range(0, h * factor, rows):
            y1 = min(y0 + rows, h * factor)
            blk = np.asarray(m[c, y0:y1, : w * factor], dtype=np.float32)
            blk = blk.reshape((y1 - y0) // factor, factor, w, factor)
            if c in peak:
                blk = blk.transpose(0, 2, 1, 3).reshape(blk.shape[0], w, -1)
                out[c, y0 // factor: y1 // factor] = np.percentile(blk, 99, axis=2)
            else:
                out[c, y0 // factor: y1 // factor] = blk.mean(axis=(1, 3))
    del m
    return out.astype(np.uint16)


def thumb_path(folder: Path, name: str, peak_channels=()) -> Path:
    sub = "thumbs" + ("_peak_" + "_".join(sorted(peak_channels)) if peak_channels else "")
    return folder / ORIENT_DIR / sub / (Path(name).stem + ".npy")


def get_thumb(folder: Path, name: str, peak_channels=()) -> np.ndarray:
    tp = thumb_path(folder, name, peak_channels)
    if tp.exists():
        return np.load(tp)
    t = make_thumb(folder / name, peak_channels=peak_channels)
    tp.parent.mkdir(parents=True, exist_ok=True)
    np.save(tp, t)
    return t


# ---- table ------------------------------------------------------------------

def csv_path(folder: Path) -> Path:
    return folder / ORIENT_DIR / "orientation.csv"


def list_images(folder: Path):
    return sorted(p.name for p in folder.glob("*.tif"))


def load_table(folder: Path) -> dict[str, Orientation]:
    table = {n: Orientation(n) for n in list_images(folder)}
    cp = csv_path(folder)
    if cp.exists():
        with open(cp, newline="") as fh:
            for row in csv.DictReader(fh):
                if row["file"] in table:
                    table[row["file"]] = Orientation(
                        row["file"], int(row["flip_lr"]), int(row["k90"]), float(row["angle"]),
                        int(row["exclude"]), int(row["reviewed"]), row.get("note", ""))
    return table


def save_table(folder: Path, table: dict[str, Orientation]):
    cp = csv_path(folder)
    cp.parent.mkdir(parents=True, exist_ok=True)
    tmp = cp.with_suffix(".tmp")
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=[f.name for f in fields(Orientation)])
        w.writeheader()
        for n in sorted(table):
            w.writerow(asdict(table[n].normalized()))
    os.replace(tmp, cp)


# ---- self test --------------------------------------------------------------

def self_test():
    rng = np.random.default_rng(0)
    img = rng.random((37, 53)).astype(np.float32)
    o = Orientation("x")
    ops = [("rot+", lambda d: np.rot90(d, 1), lambda s: compose_rot(s, 1)),
           ("rot-", lambda d: np.rot90(d, -1), lambda s: compose_rot(s, -1)),
           ("flipLR", np.fliplr, compose_flip_lr),
           ("flipUD", np.flipud, compose_flip_ud)]
    for step in range(200):
        name, disp_op, state_op = ops[rng.integers(len(ops))]
        before = orient_plane(img, o)
        o = state_op(o)
        after = orient_plane(img, o)
        assert np.array_equal(disp_op(before), after), (step, name, o)
    print("lossless composition: OK (200 random steps)")

    # direction of fine rotation: a dot right of centre, +90 deg CCW -> dot above centre
    d = np.zeros((101, 101), np.float32); d[50, 90] = 1
    r = orient_plane(d, Orientation("x", angle=90.0), order=0)
    yx = np.unravel_index(r.argmax(), r.shape)
    assert yx[0] < 30 and abs(yx[1] - 50) < 3, yx
    print("positive angle = counterclockwise on screen: OK")

    # flips with a fine angle: compare against direct display op (interpolated -> tolerance)
    big = ndimage.gaussian_filter(rng.random((120, 160)).astype(np.float32), 4)
    o = Orientation("x", flip_lr=0, k90=1, angle=12.0)
    for disp_op, state_op in [(np.fliplr, compose_flip_lr), (np.flipud, compose_flip_ud)]:
        a = disp_op(orient_plane(big, o)); b = orient_plane(big, state_op(o))
        hh, ww = min(a.shape[0], b.shape[0]), min(a.shape[1], b.shape[1])
        err = np.abs(a[:hh, :ww] - b[:hh, :ww]).max()
        assert a.shape == b.shape and err < 1e-3, (a.shape, b.shape, err)
    print("flip with fine angle: OK")


if __name__ == "__main__":
    self_test()
