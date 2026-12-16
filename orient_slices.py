"""
orient_slices.py - flip / rotate each slide-scanner image so every section has the
same orientation (dorsal up) and the INJECTED side (FITC) on the RIGHT.

Nothing is written to the images here. Each decision is saved as one row of
<folder>/_orient/orientation.csv; apply_orientation.py then writes the
full-resolution oriented TIFFs from that table using the same transform.

WHAT YOU SEE
  FITC (green, the injection colour) over DAPI (grey), ~10 um/px preview.
  A yellow cross starts on the centre of the tissue: vertical line = midline,
  horizontal line = level. Move it to wherever helps you judge:
      Shift + click   put the vertical line here   (e.g. on the brain's midline)
      Ctrl  + click   put the horizontal line here
  The guide is only a visual aid - it is not saved and does not change the image.
  "FITC hint" under the buttons says which side of the vertical line has more
  bright FITC. Autofluorescence and edge artefacts can fool it.

CONTROLS  (buttons, or keys with the mouse over the image)
  [  /  ]        rotate 90 deg counter-clockwise / clockwise
  h              flip left <-> right   (use this to put the injected side right)
  v              flip up <-> down
  ,  /  .        fine rotate -0.5 / +0.5 deg to level the section (or type an angle in the box)
  0              reset this image
  x              toggle "exclude" (image not usable)
  Enter          mark reviewed + next image
  n  /  p        next / previous image without marking

  Every change is saved to the CSV immediately; you can close and resume.
  The list on the right shows  [ok] reviewed, [x] excluded, [ ] not yet done.

Channels are found by name (ImageJ channel labels), so the TIFFs need labels such as
DAPI and FITC. For thin axons add --peak FITC: FITC is then previewed by the
brightest pixels of each block instead of the block mean.

Usage:
  python orient_slices.py <folder of TIFFs>
  python orient_slices.py <folder of TIFFs> --channels DAPI,FITC,CY5
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import orient_common as O

COLORS = {"DAPI": "gray", "FITC": "green", "CY5": "magenta", "CY3": "red", "TRITC": "red"}


def tissue_mask(dapi: np.ndarray) -> np.ndarray:
    d = dapi.astype(np.float32)
    return d > max(np.percentile(d, 30), 1)


def tissue_centre(dapi: np.ndarray):
    """(y, x) centre of the tissue's bounding box, or the canvas centre if none found."""
    t = tissue_mask(dapi)
    if t.sum() < 100:
        return dapi.shape[0] / 2, dapi.shape[1] / 2
    ys, xs = np.where(t.any(axis=1))[0], np.where(t.any(axis=0))[0]
    return (ys[0] + ys[-1]) / 2, (xs[0] + xs[-1]) / 2


def fitc_hint(dapi: np.ndarray, fitc: np.ndarray, mid: float) -> str:
    """Which side of x = mid has more of the brightest FITC pixels."""
    tissue = tissue_mask(dapi)
    if tissue.sum() < 100:
        return "FITC hint: (no tissue found)"
    f = fitc.astype(np.float32)
    thr = np.percentile(f[tissue], 99.5)
    hot = (f > thr) & tissue
    cols = np.where(hot)[1]
    left, right = int((cols < mid).sum()), int((cols >= mid).sum())
    if left + right == 0:
        return "FITC hint: none"
    side = "RIGHT" if right >= left else "LEFT"
    frac = max(left, right) / (left + right)
    return f"FITC hint: brighter on {side}  ({frac:.0%} of hot pixels)"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="folder of slide-scanner TIFFs (one section per file)")
    ap.add_argument("--channels", default="DAPI,FITC", help="channels to display (by name)")
    ap.add_argument("--start", default=None, help="file name to open first")
    ap.add_argument("--peak", default="", help="channels previewed by block 99th percentile instead of mean, "
                                               "e.g. FITC for thin axons")
    args = ap.parse_args()

    import napari
    from qtpy.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
                                QDoubleSpinBox, QCheckBox, QLineEdit, QListWidget)

    folder = Path(args.folder)
    table = O.load_table(folder)
    names = sorted(table)
    if not names:
        raise SystemExit(f"no .tif files in {folder}")
    show = [c.strip().upper() for c in args.channels.split(",") if c.strip()]
    peak = tuple(c.strip().upper() for c in args.peak.split(",") if c.strip())

    st = {"i": 0, "raw": None, "chnames": None, "clims": None, "guide": None}  # guide = (y, x) or None = auto
    if args.start in names:
        st["i"] = names.index(args.start)
    else:  # resume at first unreviewed image
        todo = [k for k, n in enumerate(names) if not table[n].reviewed]
        st["i"] = todo[0] if todo else 0

    viewer = napari.Viewer(title="orient slices")
    layers = {}
    guide = None

    # ---- dock widget ------------------------------------------------------
    w = QWidget(); lay = QVBoxLayout(w)
    title = QLabel(); title.setWordWrap(True); lay.addWidget(title)

    def row(*btns):
        h = QHBoxLayout()
        for b in btns:
            h.addWidget(b)
        lay.addLayout(h)

    b_ccw, b_cw = QPushButton("rotate 90 CCW  [ "), QPushButton("rotate 90 CW  ]")
    b_h, b_v = QPushButton("flip L<->R  (h)"), QPushButton("flip up/down  (v)")
    row(b_ccw, b_cw); row(b_h, b_v)
    angle = QDoubleSpinBox(); angle.setRange(-180, 180); angle.setSingleStep(0.5); angle.setDecimals(1)
    angle.setSuffix(" deg fine"); row(QLabel("level:"), angle)
    b_reset = QPushButton("reset (0)"); excl = QCheckBox("exclude (x)"); row(b_reset, excl)
    note = QLineEdit(); note.setPlaceholderText("note (optional)"); lay.addWidget(note)
    hint = QLabel(); hint.setWordWrap(True); lay.addWidget(hint)
    b_prev, b_next = QPushButton("< prev (p)"), QPushButton("next (n) >")
    b_ok = QPushButton("reviewed, next  (Enter)"); b_ok.setStyleSheet("font-weight: bold")
    row(b_prev, b_next); lay.addWidget(b_ok)
    progress = QLabel(); lay.addWidget(progress)
    lst = QListWidget(); lay.addWidget(lst, 1)
    viewer.window.add_dock_widget(w, name="orientation", area="right")

    def cur() -> O.Orientation:
        return table[names[st["i"]]]

    def save():
        O.save_table(folder, table)

    def refresh_list():
        lst.blockSignals(True)
        lst.clear()
        for n in names:
            o = table[n]
            tag = "[x] " if o.exclude else ("[ok]" if o.reviewed else "[  ]")
            lst.addItem(f"{tag} {n}")
        lst.setCurrentRow(st["i"])
        lst.blockSignals(False)
        done = sum(1 for n in names if table[n].reviewed)
        progress.setText(f"{done} / {len(names)} reviewed")

    def redraw(reset_view=False):
        nonlocal guide
        o = cur()
        planes = {}
        for c, name in enumerate(st["chnames"]):
            if name in show:
                planes[name] = O.orient_plane(st["raw"][c].astype(np.float32), o)
        for name, img in planes.items():
            if name in layers:
                layers[name].data = img
                layers[name].contrast_limits = st["clims"][name]
            else:
                layers[name] = viewer.add_image(img, name=name, colormap=COLORS.get(name, "gray"),
                                                blending="additive", contrast_limits=st["clims"][name])
        for name in list(layers):
            if name not in planes:
                viewer.layers.remove(layers.pop(name))
        H, W = next(iter(planes.values())).shape
        ref = planes.get("DAPI", next(iter(planes.values())))
        if st["guide"] is None:
            st["guide"] = tissue_centre(ref)
        gy, gx = st["guide"]
        lines = [np.array([[0, gx], [H, gx]]), np.array([[gy, 0], [gy, W]])]
        if guide is None:
            guide = viewer.add_shapes(lines, shape_type="line", edge_color="yellow", edge_width=1.5,
                                      opacity=0.6, name="centre guide")
            guide.editable = False
        else:
            guide.data = lines
            guide.shape_type = ["line", "line"]
        # keep the guide on top and the image layers selectable underneath
        viewer.layers.move(viewer.layers.index(guide), len(viewer.layers) - 1)
        # select an image layer so shapes-layer shortcuts (p, n, ...) never fire on the guide
        viewer.layers.selection.active = next(iter(layers.values()))
        if "FITC" in planes and "DAPI" in planes:
            hint.setText(fitc_hint(planes["DAPI"], planes["FITC"], gx))
        else:
            hint.setText("")
        flag = "  EXCLUDED" if o.exclude else ("  (reviewed)" if o.reviewed else "")
        title.setText(f"<b>{names[st['i']]}</b>  [{st['i'] + 1}/{len(names)}]{flag}<br>"
                      f"flip={o.flip_lr}  rot90={o.k90 * 90} deg  fine={o.angle:+.1f} deg")
        viewer.title = f"orient slices - {names[st['i']]}"
        angle.blockSignals(True); angle.setValue(o.angle); angle.blockSignals(False)
        excl.blockSignals(True); excl.setChecked(bool(o.exclude)); excl.blockSignals(False)
        note.blockSignals(True); note.setText(o.note); note.blockSignals(False)
        if reset_view:
            viewer.reset_view()
        refresh_list()

    def load(i):
        st["i"] = i % len(names)
        n = names[st["i"]]
        st["raw"] = O.get_thumb(folder, n, peak)
        st["chnames"] = [c.upper() for c in O.read_meta(folder / n)[0]]
        cl = {}
        for c, name in enumerate(st["chnames"]):
            p = st["raw"][c].astype(np.float32)
            lo, hi = np.percentile(p, (90, 99.95) if name == "FITC" else (1, 99.8))
            cl[name] = (float(lo), float(max(hi, lo + 1)))
        st["clims"] = cl
        st["guide"] = None
        redraw(reset_view=True)

    def update(new: O.Orientation, reset_view=False):
        table[names[st["i"]]] = new.normalized()
        save()
        redraw(reset_view)

    def rot(q): st["guide"] = None; update(O.compose_rot(cur(), q), reset_view=True)
    def fliph(): st["guide"] = None; update(O.compose_flip_lr(cur()))
    def flipv(): st["guide"] = None; update(O.compose_flip_ud(cur()))

    def fine(d):
        o = cur(); update(O.Orientation(o.file, o.flip_lr, o.k90, o.angle + d, o.exclude, o.reviewed, o.note))

    def set_angle(v):
        o = cur(); update(O.Orientation(o.file, o.flip_lr, o.k90, v, o.exclude, o.reviewed, o.note))

    def reset():
        st["guide"] = None
        o = cur(); update(O.Orientation(o.file, exclude=o.exclude, note=o.note), reset_view=True)

    def toggle_excl(checked=None):
        o = cur()
        v = (1 - o.exclude) if checked is None else int(bool(checked))
        update(O.Orientation(o.file, o.flip_lr, o.k90, o.angle, v, o.reviewed, o.note))

    def set_note():
        o = cur(); o.note = note.text().replace(",", ";"); save()

    def mark_next():
        o = cur(); o.reviewed = 1; save()
        load(st["i"] + 1)

    b_ccw.clicked.connect(lambda: rot(1)); b_cw.clicked.connect(lambda: rot(-1))
    b_h.clicked.connect(fliph); b_v.clicked.connect(flipv)
    angle.valueChanged.connect(set_angle); b_reset.clicked.connect(reset)
    excl.toggled.connect(toggle_excl); note.editingFinished.connect(set_note)
    b_prev.clicked.connect(lambda: load(st["i"] - 1)); b_next.clicked.connect(lambda: load(st["i"] + 1))
    b_ok.clicked.connect(mark_next)
    lst.currentRowChanged.connect(lambda r: r >= 0 and r != st["i"] and load(r))

    keys = {"[": lambda: rot(1), "]": lambda: rot(-1), "h": fliph, "v": flipv,
            ",": lambda: fine(-0.5), ".": lambda: fine(0.5),
            "0": reset, "x": toggle_excl, "Enter": mark_next,
            "n": lambda: load(st["i"] + 1), "p": lambda: load(st["i"] - 1)}
    for k, fn in keys.items():
        viewer.bind_key(k, (lambda f: (lambda v: f()))(fn), overwrite=True)

    def place_guide(viewer_, event):
        mods = set(event.modifiers)
        if not ({"Shift", "Control"} & mods):
            return
        y, x = event.position[-2], event.position[-1]
        gy, gx = st["guide"]
        st["guide"] = (gy, x) if "Shift" in mods else (y, gx)
        redraw()
    viewer.mouse_drag_callbacks.append(place_guide)

    load(st["i"])
    napari.run()


if __name__ == "__main__":
    main()
