"""
register_count.py - register oriented coronal sections to the Allen CCFv3 (25 um) and
count labelled cells in a brain region of your choice and around it.

The region is any Allen acronym (CEA, BLA, PVH, LC, ...). It is asked for the first
time a folder is opened (or give --region) and saved in <folder>/_register/_settings.json.
A region with Allen subdivisions is counted per subdivision (CEA -> CEAc, CEAl, CEAm);
every cell outside it is labelled with the Allen region it falls in.

The atlas outlines are drawn on the section, seed points are placed on those
outlines, and the wrong ones are dragged onto the real boundary. Model and
landmark semantics: reg_model.py.

STEPS FOR EACH SECTION  (the panel on the right follows this order)

  1  PLANE      Set AP (and, if needed, yaw / pitch for the cutting angle) until
                the ventricles, tracts and other landmarks match the section.
                "fit box" scales the atlas to the tissue's bounding box.
  2  COARSE     "seed" puts points on the checked structures in the right
                (injected, analysed) hemisphere and just across the midline.
                Drag the wrong ones (select mode), then "apply drags". Repeat
                until the large landmarks line up.
  3  CLOSE-UP   "load close-up" shows full-resolution DAPI around the region on
                the injected side. Switch the stage to "fine", seed the region
                and its neighbours, drag, apply. Judge on DAPI only.
  4  COUNT      "lock boundaries & show FITC" freezes the atlas and only then
                loads FITC. Click each labelled cell (the cells layer is in add
                mode; select + Backspace deletes). Counts update live.

FITC is not loaded until the boundaries are locked, so the position of labelled
cells cannot influence where region borders are drawn. Unlocking afterwards is
allowed but recorded in the section's history.

Every change is saved to
    <oriented folder>/_register/<section>.json
(plane, landmarks, cells and an append-only history). Reopening resumes.
Tables across sections: export_counts.py.

Usage:
    python register_count.py <oriented folder>
    python register_count.py <oriented folder> --region BLA
    python register_count.py <oriented folder> --start <section>.tif
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import tifffile

import orient_common as O
import reg_model as R

CLOSEUP_STEP_UM = 5.0          # atlas outline grid in the close-up
CLOSEUP_MARGIN_UM = 700.0
SEED_SPACING = {"coarse": 450.0, "fine": 90.0}
SEED_MIN_AREA = {"coarse": 0.15e6, "fine": 0.01e6}     # um^2
MIDLINE_STRIP_UM = 400.0       # coarse seeds reach this far left of the midline (ventricles, 3V)
SCHEMA = 1


def now():
    return datetime.now().isoformat(timespec="seconds")


def tissue_mask(dapi):
    """Tissue vs slide background: Otsu on log DAPI, cleaned, large pieces only.
    (A percentile threshold picks up the scanner's dim background.)"""
    from scipy import ndimage as ndi
    from skimage.filters import threshold_otsu
    sm = ndi.gaussian_filter(dapi.astype(np.float32), 2)
    v = sm[sm > 0]
    if v.size < 100:
        return np.ones_like(sm, bool)
    m = np.log1p(sm) > threshold_otsu(np.log1p(v))
    m = ndi.binary_fill_holes(ndi.binary_closing(ndi.binary_opening(m, iterations=2), iterations=3))
    lab, n = ndi.label(m)
    if n == 0:
        return np.ones_like(m, bool)
    sz = ndi.sum(m, lab, range(1, n + 1))
    return np.isin(lab, np.where(sz >= 0.05 * sz.max())[0] + 1)


def settings_path(folder: Path) -> Path:
    return Path(folder) / "_register" / "_settings.json"


def setup_region(folder: Path, region=None, landmarks=None, ask=None):
    """Configure reg_model for this folder: --region / --landmarks, else the saved settings,
    else ask(). Returns False if no region was given."""
    saved = R.load_settings(settings_path(folder))
    if region and saved.get("region") and region != saved["region"]:
        print(f"note: this folder was set up for {saved['region']}; now using {region}")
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


def adjust_affine(A0, centre, sy=1.0, sx=1.0, dy=0.0, dx=0.0):
    """Change the starting fit as seen on screen.

    sy, sx > 1 make the drawn atlas SMALLER (M(x) = A0(c + S (x - c)) samples the
    atlas farther out); dy, dx move the drawn atlas by that many um (down/right)."""
    A0 = np.asarray(A0, float); L, b = A0[:, :2], A0[:, 2]
    c = np.asarray(centre, float)
    Ls = L @ np.diag([sy, sx])
    b2 = L @ c - Ls @ c + b - L @ np.array([dy, dx])
    return np.hstack([Ls, b2[:, None]])


# ---------------------------------------------------------------------------
# per-section record
# ---------------------------------------------------------------------------
class Section:
    def __init__(self, folder: Path, name: str, atlas: R.Atlas, default_plane: dict):
        self.folder, self.name, self.atlas = folder, name, atlas
        self.path = folder / name
        self.reg_dir = folder / "_register"
        self.json_path = self.reg_dir / (Path(name).stem + ".json")
        chn, px = O.read_meta(self.path)
        self.chn = [c.upper() for c in chn]
        self.px_um = px
        self.thumb = self._thumb()
        self.step = self.px_um * O.THUMB_FACTOR          # overview pixel, um
        self.rec = self._load(default_plane)

    def _thumb(self):
        tp = self.reg_dir / "thumbs" / (Path(self.name).stem + ".npy")
        if tp.exists():
            return np.load(tp)
        t = O.make_thumb(self.path)
        tp.parent.mkdir(parents=True, exist_ok=True)
        np.save(tp, t)
        return t

    def plane_img(self, ch):
        return self.thumb[self.chn.index(ch)].astype(np.float32)

    def tissue_box_um(self):
        m = tissue_mask(self.plane_img("DAPI"))
        r, c = np.where(m.any(1))[0], np.where(m.any(0))[0]
        return r[0] * self.step, r[-1] * self.step, c[0] * self.step, c[-1] * self.step

    def _load(self, default_plane):
        if self.json_path.exists():
            rec = json.loads(self.json_path.read_text(encoding="utf-8"))
            if rec.get("schema") != SCHEMA:
                raise ValueError(f"{self.json_path}: schema {rec.get('schema')}")
            return rec
        rec = {"schema": SCHEMA, "file": self.name, "px_um": self.px_um,
               "plane": dict(default_plane), "A0": None, "landmarks": [], "crop_um": None,
               "locked": False, "fitc_shown": False, "cells": [], "history": [],
               "created": now()}
        rec["A0"] = self.box_affine(rec["plane"]).tolist()
        return rec

    def box_affine(self, plane):
        bb = self.atlas.plane_brain_bbox(plane)
        return R.box_affine(self.tissue_box_um(), bb)

    def log(self, event, **detail):
        self.rec["history"].append({"time": now(), "event": event, **detail})

    def save(self):
        self.reg_dir.mkdir(parents=True, exist_ok=True)
        self.rec["saved"] = now()
        tmp = self.json_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.rec, indent=1), encoding="utf-8")
        os.replace(tmp, self.json_path)

    def transform(self):
        return R.Transform(np.array(self.rec["A0"]), self.rec["landmarks"])

    def read_crop(self, ch, box_um):
        y0, y1, x0, x1 = [int(round(v / self.px_um)) for v in box_um]
        m = tifffile.memmap(str(self.path), mode="r")
        out = np.asarray(m[self.chn.index(ch), y0:y1, x0:x1])
        del m
        return out

    def auto_crop(self, T):
        """Box around the counted region on the injected (right) half, from the current registration."""
        plane = self.rec["plane"]
        h, w = self.thumb.shape[1:]
        g = self.atlas.group_of(R.render_ids(self.atlas, T, plane, 0, 0, self.step, h, w))
        tgt = np.isin(g, [self.atlas.group_names.index(p) + 1 for p in R.FOCUS])
        y0t, y1t, x0t, x1t = self.tissue_box_um()
        xs_mid = (x0t + x1t) / 2 / self.step
        tgt[:, : int(xs_mid)] = False
        if tgt.any():
            r, c = np.where(tgt.any(1))[0], np.where(tgt.any(0))[0]
            box = [r[0] * self.step, r[-1] * self.step, c[0] * self.step, c[-1] * self.step]
        else:   # fall back to the ventral-lateral right quadrant
            box = [y0t + 0.55 * (y1t - y0t), y0t + 0.8 * (y1t - y0t), x0t + 0.65 * (x1t - x0t), x0t + 0.8 * (x1t - x0t)]
        H, W = h * self.step, w * self.step
        m = CLOSEUP_MARGIN_UM
        return [max(0, box[0] - m), min(H, box[1] + m), max(0, box[2] - m), min(W, box[3] + m)]

    def classify_cells(self, T, cells):
        """(region acronym, subdivision or '', hemisphere) per cell."""
        if len(cells) == 0:
            return []
        plane = self.rec["plane"]
        p = T(np.asarray(cells, float))
        ids = self.atlas.ids_at(p[:, 0], p[:, 1], plane)
        # which sign of (ml - midline) is the image's right (injected) side?
        y0, y1, x0, x1 = self.tissue_box_um()
        right = T(np.array([[(y0 + y1) / 2, x1]]))[0, 1] - self.atlas.ML_C
        out = []
        for (dv, ml), i in zip(p, ids):
            acr = self.atlas.id2acr.get(int(i), "?")
            sub = self.atlas.target_ids.get(int(i), "")
            hemi = "injected" if (ml - self.atlas.ML_C) * right > 0 else "contralateral"
            out.append((acr, sub, hemi))
        return out


# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="folder of oriented TIFFs (from apply_orientation.py)")
    ap.add_argument("--region", default=None,
                    help=f"Allen acronym(s) of the region to count, e.g. {R.EXAMPLES} (saved per folder)")
    ap.add_argument("--landmarks", choices=list(R.LANDMARK_SETS), default=None,
                    help="landmark set (default: chosen from the region)")
    ap.add_argument("--start", default=None, help="section file to open first")
    args = ap.parse_args()

    import napari
    import pandas as pd
    from napari.utils.colormaps import DirectLabelColormap
    from qtpy.QtCore import Qt
    from qtpy.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QDoubleSpinBox,
                                QListWidget, QListWidgetItem, QComboBox, QGroupBox, QCheckBox, QInputDialog)

    folder = Path(args.folder)
    names = sorted(p.name for p in folder.glob("*.tif"))
    if not names:
        raise SystemExit(f"no .tif in {folder}")

    viewer = napari.Viewer(title="register and count")
    viewer.scale_bar.visible = True

    def ask_region():
        text, ok = QInputDialog.getText(viewer.window._qt_window, "Region to count",
                                        f"Allen acronym of the brain region to count\n(e.g. {R.EXAMPLES}):")
        return text.strip() if ok else None

    print("loading atlas ...")
    if not setup_region(folder, args.region, args.landmarks, ask_region):
        raise SystemExit("no region chosen")
    R.save_settings(settings_path(folder))
    atlas = R.Atlas()
    last_plane = {"ap_um": R.DEFAULT_AP_UM, "yaw_deg": 0.0, "pitch_deg": 0.0}
    cmap = DirectLabelColormap(color_dict={None: "transparent", 0: "transparent", **atlas.group_colors})
    S = {"sec": None, "T": None, "i": 0, "dragging": False}
    L = {}          # layer handles

    # ---- panel ------------------------------------------------------------
    w = QWidget(); lay = QVBoxLayout(w)
    region_lbl = QLabel(f"Counting: <b>{R.describe()}</b>"); region_lbl.setWordWrap(True); lay.addWidget(region_lbl)
    title = QLabel(); title.setWordWrap(True); lay.addWidget(title)

    def hrow(*ws):
        h = QHBoxLayout()
        for x in ws:
            h.addWidget(x)
        return h

    g1 = QGroupBox("1  plane"); l1 = QVBoxLayout(g1)
    ap_spin = QDoubleSpinBox(); ap_spin.setRange(3000, 12500); ap_spin.setSingleStep(25); ap_spin.setDecimals(0)
    ap_spin.setSuffix(" um CCF AP"); ap_spin.setKeyboardTracking(False)
    bregma_lbl = QLabel()
    yaw = QDoubleSpinBox(); yaw.setRange(-15, 15); yaw.setSingleStep(0.5); yaw.setSuffix(" yaw"); yaw.setKeyboardTracking(False)
    pitch = QDoubleSpinBox(); pitch.setRange(-15, 15); pitch.setSingleStep(0.5); pitch.setSuffix(" pitch"); pitch.setKeyboardTracking(False)
    b_box = QPushButton("fit box")
    l1.addLayout(hrow(ap_spin, bregma_lbl)); l1.addLayout(hrow(yaw, pitch, b_box))
    nud = {k: QPushButton(k) for k in ("narrower", "wider", "shorter", "taller", "left", "right", "up", "down")}
    l1.addLayout(hrow(*(nud[k] for k in ("narrower", "wider", "shorter", "taller"))))
    l1.addLayout(hrow(*(nud[k] for k in ("left", "right", "up", "down"))))
    lay.addWidget(g1)

    g2 = QGroupBox("2-3  landmarks"); l2 = QVBoxLayout(g2)
    stage = QComboBox(); stage.addItems(["coarse: whole section", "fine: close-up"])
    groups = QListWidget(); groups.setMaximumHeight(170)
    for _, gname, col in R.GROUPS:
        it = QListWidgetItem(gname); it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
        it.setCheckState(Qt.Checked if gname in R.COARSE_DEFAULT else Qt.Unchecked)
        groups.addItem(it)
    b_seed, b_apply, b_clear = QPushButton("seed"), QPushButton("apply drags"), QPushButton("clear seeds")
    b_undo = QPushButton("undo last apply")
    b_close = QPushButton("load close-up")
    pin = QCheckBox("pin untouched seeds (they stay put)")
    pin.setToolTip("On apply, seeds you did NOT move become anchors: that boundary is declared correct "
                   "and will not shift when you correct others. Seed only structures you have checked.")
    l2.addWidget(stage); l2.addWidget(groups); l2.addLayout(hrow(b_seed, b_apply)); l2.addWidget(pin)
    l2.addLayout(hrow(b_clear, b_undo))
    l2.addWidget(b_close)
    lay.addWidget(g2)

    g4 = QGroupBox("4  count"); l4 = QVBoxLayout(g4)
    b_lock = QPushButton("lock boundaries && show FITC")
    b_lock.setStyleSheet("font-weight: bold")
    b_unlock = QPushButton("unlock boundaries (recorded)")
    counts = QLabel(); counts.setWordWrap(True)
    l4.addWidget(b_lock); l4.addWidget(b_unlock); l4.addWidget(counts)
    lay.addWidget(g4)

    status = QLabel(); status.setWordWrap(True); lay.addWidget(status)
    b_prev, b_next = QPushButton("< prev section"), QPushButton("next section >")
    lay.addLayout(hrow(b_prev, b_next))
    lst = QListWidget(); lay.addWidget(lst, 1)
    viewer.window.add_dock_widget(w, name="register and count", area="right")

    # ---- helpers ----------------------------------------------------------
    def sec() -> Section:
        return S["sec"]

    def checked_groups():
        return [groups.item(k).text() for k in range(groups.count()) if groups.item(k).checkState() == Qt.Checked]

    def set_checks(wanted):
        for k in range(groups.count()):
            it = groups.item(k)
            it.setCheckState(Qt.Checked if it.text() in wanted else Qt.Unchecked)

    def section_tag(n):
        p = folder / "_register" / (Path(n).stem + ".json")
        if not p.exists():
            return "[    ]"
        r = json.loads(p.read_text(encoding="utf-8"))
        if r.get("locked"):
            return f"[{len(r.get('cells', [])):>3} cells]"
        return f"[{len(r.get('landmarks', []))} lm]"

    def refresh_list():
        lst.blockSignals(True); lst.clear()
        for n in names:
            lst.addItem(f"{section_tag(n)}  {n}")
        lst.setCurrentRow(S["i"]); lst.blockSignals(False)

    def put_image(name, data, **kw):
        if name in L and L[name] in viewer.layers:
            L[name].data = data
            for k, v in kw.items():
                setattr(L[name], k, v)
        else:
            L[name] = viewer.add_image(data, name=name, units=("um", "um"), **kw)
        return L[name]

    def put_labels(name, data, scale, translate):
        if name in L and L[name] in viewer.layers:
            L[name].data = data; L[name].translate = translate; L[name].scale = scale
        else:
            L[name] = viewer.add_labels(data, name=name, scale=scale, translate=translate, opacity=0.9,
                                        units=("um", "um"))
            L[name].colormap = cmap
            L[name].contour = 1
            L[name].editable = False
        return L[name]

    def render():
        s = sec(); T = S["T"] = s.transform(); plane = s.rec["plane"]
        h, w_ = s.thumb.shape[1:]
        g = atlas.group_of(R.render_ids(atlas, T, plane, 0, 0, s.step, h, w_))
        put_labels("atlas", g.astype(np.uint8), (s.step, s.step), (0, 0))
        if s.rec["crop_um"]:
            y0, y1, x0, x1 = s.rec["crop_um"]
            hh, ww = int((y1 - y0) / CLOSEUP_STEP_UM), int((x1 - x0) / CLOSEUP_STEP_UM)
            gc = atlas.group_of(R.render_ids(atlas, T, plane, y0, x0, CLOSEUP_STEP_UM, hh, ww))
            put_labels("atlas close-up", gc.astype(np.uint8), (CLOSEUP_STEP_UM,) * 2, (y0, x0))
        for k in ("drag_me", "cells"):   # keep interactive layers on top
            if k in L and L[k] in viewer.layers:
                viewer.layers.move(viewer.layers.index(L[k]), len(viewer.layers) - 1)
        update_status()

    def update_status():
        s = sec(); T = S["T"]; r = s.rec
        res = T.residuals([l for l in r["landmarks"] if l.get("enabled", True)])
        h, w_ = s.thumb.shape[1:]
        jac = T.min_jacobian(0, 0, s.step * 8, h // 8, w_ // 8)
        fold = "  FOLDED - undo the last apply" if jac <= 0 else ""
        status.setText(f"landmarks: {T.n_coarse} coarse, {T.n_fine} fine; "
                       f"median miss {np.median(res) if len(res) else 0:.0f} um; min Jacobian {jac:.2f}{fold}")
        pl = r["plane"]
        bregma_lbl.setText(f"~ bregma {R.bregma_mm(pl['ap_um']):+.2f} mm")
        lock = "  LOCKED" if r["locked"] else ""
        title.setText(f"<b>{s.name}</b> [{S['i'] + 1}/{len(names)}]{lock}")
        for wdg in (ap_spin, yaw, pitch, b_box, b_seed, b_apply, b_undo, b_close, *nud.values()):
            wdg.setEnabled(not r["locked"])
        b_lock.setEnabled(not r["locked"] and bool(r["crop_um"]))
        b_unlock.setEnabled(r["locked"])
        update_counts()

    def update_counts():
        s = sec()
        if not s.rec["locked"]:
            counts.setText("FITC hidden until boundaries are locked." +
                           ("" if s.rec["crop_um"] else "  (load the close-up first)"))
            return
        cls = s.classify_cells(S["T"], s.rec["cells"])
        inj = [c for c in cls if c[2] == "injected"]
        n = {p: sum(1 for c in inj if c[1] == p) for p in R.TARGETS}
        out = len(inj) - sum(n.values())
        others = {}
        for c in inj:
            if not c[1]:
                others[c[0]] = others.get(c[0], 0) + 1
        top = ", ".join(f"{k} {v}" for k, v in sorted(others.items(), key=lambda kv: -kv[1])[:4])
        contra = len(cls) - len(inj)
        within = " &nbsp; ".join(f"{p} {v}" for p, v in n.items())
        counts.setText(f"<b>{len(s.rec['cells'])} cells</b> &nbsp; {within}<br>around {R.REGION}: {out}"
                       + (f" ({top})" if top else "") +
                       (f"<br>{contra} on the contralateral side" if contra else ""))

    def sync_plane_widgets():
        pl = sec().rec["plane"]
        for wdg, v in ((ap_spin, pl["ap_um"]), (yaw, pl["yaw_deg"]), (pitch, pl["pitch_deg"])):
            wdg.blockSignals(True); wdg.setValue(v); wdg.blockSignals(False)

    # ---- section loading -------------------------------------------------
    def clear_layers():
        for k in list(L):
            if L[k] in viewer.layers:
                viewer.layers.remove(L[k])
            L.pop(k)

    def load(i):
        nonlocal last_plane
        if S["sec"] is not None:
            S["sec"].save()
        S["i"] = i % len(names)
        clear_layers()
        s = S["sec"] = Section(folder, names[S["i"]], atlas, last_plane)
        d = s.plane_img("DAPI"); lo, hi = np.percentile(d, (1, 99.8))
        put_image("DAPI", d, scale=(s.step, s.step), colormap="gray", contrast_limits=(lo, hi), blending="additive")
        if s.rec["crop_um"]:
            show_closeup(reload_only=True)
        if s.rec["locked"]:
            show_fitc()
        sync_plane_widgets()
        render()
        viewer.reset_view()
        refresh_list()

    def show_closeup(reload_only=False):
        s = sec()
        if not reload_only:
            s.rec["crop_um"] = s.auto_crop(S["T"])
            s.log("closeup", crop_um=s.rec["crop_um"]); s.save()
        box = s.rec["crop_um"]
        d = s.read_crop("DAPI", box)
        lo, hi = np.percentile(d, (1, 99.8))
        # opaque: the close-up replaces the overview underneath it rather than adding to it
        put_image("DAPI close-up", d, scale=(s.px_um, s.px_um), translate=(box[0], box[2]),
                  colormap="gray", contrast_limits=(lo, hi), blending="opaque")

    def show_fitc():
        s = sec()
        f = s.plane_img("FITC"); lo, hi = np.percentile(f, (90, 99.95))
        box = s.rec["crop_um"]
        y0, y1, x0, x1 = [int(v / s.step) for v in box]
        f[y0:y1, x0:x1] = 0          # the full-resolution close-up shows this area
        put_image("FITC", f, scale=(s.step, s.step), colormap="green", contrast_limits=(lo, hi), blending="additive")
        fc = s.read_crop("FITC", box); lo, hi = np.percentile(fc, (50, 99.99))
        put_image("FITC close-up", fc, scale=(s.px_um, s.px_um), translate=(box[0], box[2]),
                  colormap="green", contrast_limits=(lo, hi), blending="additive")
        cells = np.array(s.rec["cells"], float).reshape(-1, 2)
        L["cells"] = viewer.add_points(cells, name="cells", size=14, face_color="transparent",
                                       border_color="yellow", border_width=0.15, units=("um", "um"))
        L["cells"].mode = "add"
        L["cells"].events.data.connect(on_cells)
        viewer.layers.selection.active = L["cells"]
        if not s.rec["fitc_shown"]:
            s.rec["fitc_shown"] = True; s.log("fitc_shown"); s.save()

    def on_cells(event=None):
        s = sec()
        s.rec["cells"] = [list(map(float, p)) for p in L["cells"].data]
        s.save(); update_counts()

    # ---- plane ------------------------------------------------------------
    def on_plane(_=None):
        nonlocal last_plane
        s = sec()
        s.rec["plane"] = {"ap_um": ap_spin.value(), "yaw_deg": yaw.value(), "pitch_deg": pitch.value()}
        last_plane = dict(s.rec["plane"])
        s.save(); render()

    def nudge(what):
        s = sec(); y0, y1, x0, x1 = s.tissue_box_um()
        f, d = 1.02, 50.0               # 2% per click, 50 um per click
        kw = {"narrower": dict(sx=f), "wider": dict(sx=1 / f), "shorter": dict(sy=f), "taller": dict(sy=1 / f),
              "left": dict(dx=-d), "right": dict(dx=d), "up": dict(dy=-d), "down": dict(dy=d)}[what]
        s.rec["A0"] = adjust_affine(s.rec["A0"], ((y0 + y1) / 2, (x0 + x1) / 2), **kw).tolist()
        s.log("nudge", what=what); s.save(); render()

    def fit_box():
        s = sec(); s.rec["A0"] = s.box_affine(s.rec["plane"]).tolist()
        s.log("fit_box", plane=s.rec["plane"]); s.save(); render()

    # ---- seeds ------------------------------------------------------------
    def kind():
        return "fine" if stage.currentIndex() == 1 else "coarse"

    def on_stage(_=None):
        set_checks(R.FINE_DEFAULT if kind() == "fine" else R.COARSE_DEFAULT)

    def seed():
        s = sec(); T = S["T"]; k = kind(); plane = s.rec["plane"]
        if k == "fine":
            if not s.rec["crop_um"]:
                status.setText("load the close-up first"); return
            y0, y1, x0, x1 = s.rec["crop_um"]
            hh, ww = int((y1 - y0) / CLOSEUP_STEP_UM), int((x1 - x0) / CLOSEUP_STEP_UM)
            g = atlas.group_of(R.render_ids(atlas, T, plane, y0, x0, CLOSEUP_STEP_UM, hh, ww))
            pts, grp = R.seed_points(g, checked_groups(), y0, x0, CLOSEUP_STEP_UM,
                                     SEED_SPACING[k], SEED_MIN_AREA[k])
        else:
            h, w_ = s.thumb.shape[1:]
            g = atlas.group_of(R.render_ids(atlas, T, plane, 0, 0, s.step, h, w_))
            # only the right (injected) hemisphere is analysed: seed it plus a strip across the midline
            ty0, ty1, tx0, tx1 = s.tissue_box_um()
            right = (-1e9, 1e9, (tx0 + tx1) / 2 - MIDLINE_STRIP_UM, 1e9)
            pts, grp = R.seed_points(g, checked_groups(), 0, 0, s.step, SEED_SPACING[k], SEED_MIN_AREA[k],
                                     bbox=right)
        t = T(pts) if len(pts) else np.zeros((0, 2))
        feats = pd.DataFrame({"sy": pts[:, 0], "sx": pts[:, 1], "tdv": t[:, 0], "tml": t[:, 1],
                              "group": pd.Categorical(grp, categories=[g_[1] for g_ in R.GROUPS])})
        if "drag_me" in L and L["drag_me"] in viewer.layers:
            viewer.layers.remove(L["drag_me"])
        size = 12 if k == "fine" else 45
        L["drag_me"] = viewer.add_points(pts, name="drag_me", features=feats, size=size,
                                         face_color="group", face_color_cycle=[g_[2] for g_ in R.GROUPS],
                                         border_color="white", border_width=0.1, units=("um", "um"))
        L["drag_me"].mode = "select"
        viewer.layers.selection.active = L["drag_me"]
        status.setText(f"{len(pts)} seeds on {', '.join(checked_groups())}. Drag the wrong ones, then 'apply drags'.")

    def apply_drags():
        s = sec()
        if "drag_me" not in L or L["drag_me"] not in viewer.layers:
            return
        lay_ = L["drag_me"]; f = lay_.features
        pos = np.asarray(lay_.data, float)
        seed0 = np.stack([f["sy"].to_numpy(float), f["sx"].to_numpy(float)], 1) if len(f) else np.zeros((0, 2))
        moved = np.linalg.norm(pos - seed0, axis=1) > 1.0 if len(pos) else np.zeros(0, bool)
        batch = 1 + max([l.get("batch", 0) for l in s.rec["landmarks"]] or [0])
        keep = np.where(moved | pin.isChecked())[0] if len(pos) else []
        new = [{"q": list(map(float, pos[j])), "t": [float(f["tdv"].iloc[j]), float(f["tml"].iloc[j])],
                "kind": kind(), "group": str(f["group"].iloc[j]), "batch": batch, "created": now(),
                "enabled": True, "pinned": bool(not moved[j])} for j in keep]
        if not any(moved):
            if not new:
                status.setText("no seed was moved - nothing to apply"); return
        s.rec["landmarks"].extend(new)
        bad = [c for c in R.contradictions(s.rec["landmarks"], s.rec["A0"])
               if c[0] >= len(s.rec["landmarks"]) - len(new) or c[1] >= len(s.rec["landmarks"]) - len(new)]
        if bad:
            i, j, dq, dt = bad[0]
            gi, gj = s.rec["landmarks"][i]["group"], s.rec["landmarks"][j]["group"]
            s.rec["landmarks"] = s.rec["landmarks"][: -len(new)]
            status.setText(f"refused: a {gi} point and a {gj} point are {dq:.0f} um apart but would need to be "
                           f"{dt:.0f} um apart in the atlas ({len(bad)} such pair(s)). Move one of them, or drag "
                           f"only one structure's points at a shared border.")
            return
        T = s.transform()
        h, w_ = s.thumb.shape[1:]
        if T.min_jacobian(0, 0, s.step * 8, h // 8, w_ // 8) <= 0:
            s.rec["landmarks"] = s.rec["landmarks"][: -len(new)]
            status.setText(f"refused: those {len(new)} drags would fold the map (contradictory moves?)")
            return
        s.log("apply", kind=kind(), n=len(new), moved=int(moved.sum()), pinned=len(new) - int(moved.sum()),
              batch=batch); s.save()
        viewer.layers.remove(lay_); L.pop("drag_me")
        render(); refresh_list()

    def clear_seeds():
        if "drag_me" in L and L["drag_me"] in viewer.layers:
            viewer.layers.remove(L.pop("drag_me"))

    def undo():
        s = sec(); lm = [l for l in s.rec["landmarks"] if l.get("enabled", True)]
        if not lm:
            return
        b = max(l.get("batch", 0) for l in lm)
        for l in s.rec["landmarks"]:
            if l.get("batch", 0) == b:
                l["enabled"] = False
        s.log("undo", batch=b); s.save(); render(); refresh_list()

    # ---- lock -------------------------------------------------------------
    def lock():
        s = sec(); clear_seeds()
        s.rec["locked"] = True; s.log("lock", n_landmarks=len(s.rec["landmarks"]))
        s.save()
        show_fitc(); render(); refresh_list()

    def unlock():
        s = sec()
        s.rec["locked"] = False
        s.log("unlock_after_fitc_shown", note="boundaries edited after FITC was visible")
        s.save(); update_status(); refresh_list()

    # ---- wiring -----------------------------------------------------------
    ap_spin.valueChanged.connect(on_plane); yaw.valueChanged.connect(on_plane); pitch.valueChanged.connect(on_plane)
    b_box.clicked.connect(fit_box)
    for k, b in nud.items():
        b.clicked.connect(lambda _=False, k=k: nudge(k))
    stage.currentIndexChanged.connect(on_stage)
    b_seed.clicked.connect(seed); b_apply.clicked.connect(apply_drags); b_clear.clicked.connect(clear_seeds)
    b_undo.clicked.connect(undo); b_close.clicked.connect(lambda: (show_closeup(), render()))
    b_lock.clicked.connect(lock); b_unlock.clicked.connect(unlock)
    b_prev.clicked.connect(lambda: load(S["i"] - 1)); b_next.clicked.connect(lambda: load(S["i"] + 1))
    lst.currentRowChanged.connect(lambda r: r >= 0 and r != S["i"] and load(r))

    start = names.index(args.start) if args.start in names else 0
    load(start)
    napari.run()
    if S["sec"] is not None:
        S["sec"].save()


if __name__ == "__main__":
    main()
