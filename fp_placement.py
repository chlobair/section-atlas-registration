"""
fp_placement.py - mark optic fiber tips, tracks and GCaMP expression on coronal sections
registered to the Allen CCFv3, for the placement schematic (fp_schematic.py).

The targeted region (Allen acronym, e.g. CEA) is asked for the first time a folder is
opened (or give --region) and saved in <folder>/_fp/_settings.json. It sets the starting
plane and which structures are drawn and seeded.

PER FILE (left list):
  The whole image opens at ~8 um/px (DAPI grey, GCaMP green). Press "box a section" and drag a
  rectangle around one brain section; repeat for every section you want. Click a section in the
  section list to open it ("open section"). Boxes can be removed with "delete section".

PER SECTION (opens at ~2.6 um/px, DAPI + GCaMP):
  1 ORIENT   rotate / flip / level until dorsal is up. (Left/right does not matter - placements are
             mirrored onto one hemisphere at export.) Orientation is locked once you fit or mark;
             "reset section" clears the fit and marks if you need to change it.
  2 ATLAS    AP (CCF um, ~bregma shown), yaw/pitch for the cutting angle, "fit box", nudge buttons,
             then "seed" + drag + "apply drags" as in register_count.py.
             Fit the hemisphere that has the fiber.
  3 MARK     "draw fiber track": click along the track, double-click to finish (several pieces ok).
             "mark fiber tip": click the tip (one point; a new click replaces it).
             "draw GCaMP area": polygon around the expression, double-click to close (several ok).
  "done" marks the section finished. Everything saves on every change to
  <folder>/_fp/<file>__s<N>.json.

Mouse IDs come from the file names (<folder>/_fp/files.csv; edit it to fix a mouse or pixel size).
A file may hold several sections and any channel order.

Usage:
    python fp_placement.py <folder of TIFFs>
    python fp_placement.py <folder of TIFFs> --start <file>.tif
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import fp_common as C
import reg_model as R
from register_count import tissue_mask, adjust_affine

SEED_SPACING, SEED_AREA = 300.0, 0.08e6
SCHEMA = 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="folder of histology TIFFs")
    ap.add_argument("--region", default=None, help=f"Allen acronym of the targeted region, e.g. {R.EXAMPLES}")
    ap.add_argument("--landmarks", choices=list(R.LANDMARK_SETS), default=None)
    ap.add_argument("--start", default=None, help="file to open first")
    args = ap.parse_args()
    folder = Path(args.folder)
    inv = C.inventory(folder)
    files = [f for f, r in inv.items() if not r["warning"].startswith("unreadable")]
    if not files:
        raise SystemExit(f"no readable .tif in {folder}")

    import napari
    import pandas as pd
    from napari.utils.colormaps import DirectLabelColormap
    from qtpy.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QDoubleSpinBox,
                                QListWidget, QGroupBox, QCheckBox, QScrollArea, QInputDialog)

    viewer = napari.Viewer(title="FP placement")
    viewer.scale_bar.visible = True

    def ask_region():
        text, ok = QInputDialog.getText(viewer.window._qt_window, "Targeted region",
                                        f"Allen acronym of the region the fibers target\n(e.g. {R.EXAMPLES}):")
        return text.strip() if ok else None

    if not C.setup_region(folder, args.region, args.landmarks, ask_region):
        raise SystemExit("no region chosen")
    R.save_settings(folder / "_fp" / "_settings.json")
    atlas = R.Atlas()
    cmap = DirectLabelColormap(color_dict={None: "transparent", 0: "transparent", **atlas.group_colors})
    S = {"file": None, "row": None, "secs": [], "sec_path": None, "rec": None, "img": None, "step": None,
         "T": None, "mode": "file", "last_plane": {"ap_um": R.DEFAULT_AP_UM, "yaw_deg": 0.0, "pitch_deg": 0.0}}
    L = {}

    # ---------------- panel
    w = QWidget(); lay = QVBoxLayout(w)
    title = QLabel(); title.setWordWrap(True); lay.addWidget(title)

    def row_(*ws):
        h = QHBoxLayout()
        for x in ws:
            h.addWidget(x)
        return h

    flist = QListWidget(); flist.setMaximumHeight(150); lay.addWidget(QLabel("files")); lay.addWidget(flist)
    gF = QGroupBox("sections in this file"); lF = QVBoxLayout(gF)
    slist = QListWidget(); slist.setMaximumHeight(90)
    b_box, b_open, b_del = QPushButton("box a section"), QPushButton("open section"), QPushButton("delete section")
    b_back = QPushButton("< back to whole file")
    lF.addWidget(slist); lF.addLayout(row_(b_box, b_open, b_del)); lF.addWidget(b_back)
    lay.addWidget(gF)

    g1 = QGroupBox("1 orient"); l1 = QVBoxLayout(g1)
    b_ccw, b_cw, b_flip = QPushButton("rot 90 CCW"), QPushButton("rot 90 CW"), QPushButton("flip L/R")
    ang = QDoubleSpinBox(); ang.setRange(-180, 180); ang.setSingleStep(1); ang.setSuffix(" deg level"); ang.setKeyboardTracking(False)
    l1.addLayout(row_(b_ccw, b_cw, b_flip)); l1.addWidget(ang)
    lay.addWidget(g1)

    g2 = QGroupBox("2 atlas"); l2 = QVBoxLayout(g2)
    ap_spin = QDoubleSpinBox(); ap_spin.setRange(3000, 12500); ap_spin.setSingleStep(25); ap_spin.setDecimals(0)
    ap_spin.setSuffix(" um CCF AP"); ap_spin.setKeyboardTracking(False)
    breg = QLabel()
    yaw = QDoubleSpinBox(); yaw.setRange(-15, 15); yaw.setSingleStep(0.5); yaw.setSuffix(" yaw"); yaw.setKeyboardTracking(False)
    pitch = QDoubleSpinBox(); pitch.setRange(-15, 15); pitch.setSingleStep(0.5); pitch.setSuffix(" pitch"); pitch.setKeyboardTracking(False)
    b_fit = QPushButton("fit box")
    nud = {k: QPushButton(k) for k in ("narrower", "wider", "shorter", "taller", "left", "right", "up", "down")}
    b_seed, b_apply, b_clear, b_undo = QPushButton("seed"), QPushButton("apply drags"), QPushButton("clear seeds"), QPushButton("undo apply")
    pin = QCheckBox("pin untouched seeds")
    l2.addLayout(row_(ap_spin, breg)); l2.addLayout(row_(yaw, pitch, b_fit))
    l2.addLayout(row_(*(nud[k] for k in ("narrower", "wider", "shorter", "taller"))))
    l2.addLayout(row_(*(nud[k] for k in ("left", "right", "up", "down"))))
    l2.addLayout(row_(b_seed, b_apply)); l2.addWidget(pin); l2.addLayout(row_(b_clear, b_undo))
    lay.addWidget(g2)

    g3 = QGroupBox("3 mark"); l3 = QVBoxLayout(g3)
    b_track, b_tip, b_gc = QPushButton("draw fiber track"), QPushButton("mark fiber tip"), QPushButton("draw GCaMP area")
    b_done, b_reset = QPushButton("done"), QPushButton("reset section")
    b_done.setStyleSheet("font-weight: bold")
    l3.addWidget(b_track); l3.addWidget(b_tip); l3.addWidget(b_gc); l3.addLayout(row_(b_done, b_reset))
    lay.addWidget(g3)
    status = QLabel(); status.setWordWrap(True); lay.addWidget(status)
    lay.addStretch(1)
    sc = QScrollArea(); sc.setWidget(w); sc.setWidgetResizable(True)
    viewer.window.add_dock_widget(sc, name="FP placement", area="right")

    # ---------------- helpers
    def clear_layers():
        for k in list(L):
            if L[k] in viewer.layers:
                viewer.layers.remove(L[k])
            L.pop(k)

    def add_img(name, data, step, **kw):
        L[name] = viewer.add_image(data, name=name, scale=(step, step), units=("um", "um"), **kw)

    def section_tag(p):
        r = C.load_json(p)
        marks = ("T" if r.get("tip") else "-") + ("t" if r.get("track") else "-") + ("G" if r.get("gcamp") else "-")
        return f"[{'ok' if r.get('done') else '..'} {marks}] section {r['section']}"

    def file_tag(f):
        secs = C.section_paths(folder, f)
        done = sum(1 for p in secs if C.load_json(p).get("done"))
        warn = inv[f]["warning"]
        return f"[{done}/{len(secs)}] {f}" + ("  !" if warn else "")

    def refresh_lists():
        flist.blockSignals(True); flist.clear()
        for f in files:
            flist.addItem(file_tag(f))
        if S["file"] in files:
            flist.setCurrentRow(files.index(S["file"]))
        flist.blockSignals(False)
        slist.blockSignals(True); slist.clear()
        S["secs"] = C.section_paths(folder, S["file"]) if S["file"] else []
        for p in S["secs"]:
            slist.addItem(section_tag(p))
        if S["sec_path"] in S["secs"]:
            slist.setCurrentRow(S["secs"].index(S["sec_path"]))
        slist.blockSignals(False)

    def set_mode(mode):
        S["mode"] = mode
        for g in (g1, g2, g3):
            g.setEnabled(mode == "section")
        b_back.setEnabled(mode == "section")
        b_box.setEnabled(mode == "file")

    # ---------------- file mode
    def open_file(f):
        save()
        S["file"], S["row"], S["sec_path"], S["rec"] = f, inv[f], None, None
        clear_layers()
        img, step = C.overview(folder, S["row"])
        d, g = img
        add_img("DAPI", d, step, colormap="gray", contrast_limits=tuple(np.percentile(d, (1, 99.8))), blending="additive")
        add_img("GCaMP", g, step, colormap="green", contrast_limits=tuple(np.percentile(g, (50, 99.9))), blending="additive")
        px = float(S["row"]["px_um"])
        boxes = []
        for p in C.section_paths(folder, f):
            y0, y1, x0, x1 = C.load_json(p)["crop_px"]
            boxes.append(np.array([[y0, x0], [y0, x1], [y1, x1], [y1, x0]], float) * px)
        L["sections"] = viewer.add_shapes(boxes, shape_type="rectangle", name="sections", edge_color="yellow",
                                          face_color="transparent", edge_width=step * 2, units=("um", "um"))
        L["sections"].events.data.connect(on_box)
        set_mode("file"); refresh_lists(); viewer.reset_view()
        warn = S["row"]["warning"]
        title.setText(f"<b>{f}</b> &nbsp; mouse <b>{S['row']['mouse']}</b> &nbsp; {px} um/px"
                      + (f"<br><span style='color:#e07070'>{warn}</span>" if warn else ""))
        status.setText("Box each brain section you want to use ('box a section'), then open it.")

    def on_box(event=None):
        if S["mode"] != "file":
            return
        lay_ = L["sections"]
        existing = C.section_paths(folder, S["file"])
        if len(lay_.data) <= len(existing):
            return
        px = float(S["row"]["px_um"])
        b = np.asarray(lay_.data[-1]) / px
        img_, st_ = C.overview(folder, S["row"])
        Hpx, Wpx = int(img_.shape[1] * st_ / px), int(img_.shape[2] * st_ / px)
        y0, x0 = np.maximum(b.min(0), 0).astype(int)
        y1, x1 = min(int(b.max(0)[0]), Hpx), min(int(b.max(0)[1]), Wpx)   # clip to the image
        n = 1 + max([int(p.stem.split("__s")[1]) for p in existing] or [0])
        p = folder / "_fp" / f"{Path(S['file']).stem}__s{n}.json"
        rec = {"schema": SCHEMA, "file": S["file"], "mouse": S["row"]["mouse"], "section": n,
               "crop_px": [int(y0), int(y1), int(x0), int(x1)], "orient": {"flip_lr": 0, "k90": 0, "angle": 0.0},
               "plane": dict(S["last_plane"]), "A0": None, "landmarks": [], "track": [], "tip": None, "gcamp": [],
               "done": False, "history": [{"time": C.now(), "event": "created"}]}
        C.save_json(p, rec)
        S["sec_path"] = p
        refresh_lists()
        status.setText(f"section {n} boxed. Box more, or 'open section'.")

    def box_mode():
        viewer.layers.selection.active = L["sections"]
        L["sections"].mode = "add_rectangle"
        status.setText("Drag a rectangle around one brain section.")

    def delete_section():
        r = slist.currentRow()
        if r < 0 or S["mode"] != "file":
            return
        p = S["secs"][r]
        p.rename(p.with_suffix(".deleted"))
        open_file(S["file"])

    # ---------------- section mode
    def rec():
        return S["rec"]

    def save():
        if S["rec"] is not None and S["sec_path"] is not None:
            C.save_json(S["sec_path"], S["rec"])

    def log(ev, **kw):
        rec()["history"].append({"time": C.now(), "event": ev, **kw})

    def fitted_or_marked():
        r = rec()
        return bool(r["landmarks"] or r["track"] or r["tip"] or r["gcamp"])

    def tbox_um():
        m = tissue_mask(S["img"][0])
        rr, cc = np.where(m.any(1))[0], np.where(m.any(0))[0]
        s = S["step"]
        return rr[0] * s, rr[-1] * s, cc[0] * s, cc[-1] * s

    def box_affine():
        return R.box_affine(tbox_um(), atlas.plane_brain_bbox(rec()["plane"]))

    def open_section(p):
        save()
        S["sec_path"] = p; S["rec"] = C.load_json(p)
        build_section(reset_view=True)
        set_mode("section"); refresh_lists()

    def build_section(reset_view=False):
        clear_layers()
        r = rec()
        S["img"], S["step"] = C.section_image(folder, S["row"], r["crop_px"], r["orient"])
        if r["A0"] is None:
            r["A0"] = box_affine().tolist(); save()
        d, g = S["img"]; s = S["step"]
        tm = tissue_mask(d)
        add_img("DAPI", d, s, colormap="gray", contrast_limits=tuple(np.percentile(d[tm], (1, 99.8))), blending="additive")
        add_img("GCaMP", g, s, colormap="green", contrast_limits=tuple(np.percentile(g[tm], (50, 99.9))), blending="additive")
        L["atlas"] = viewer.add_labels(np.zeros(d.shape, np.uint8), name="atlas", scale=(s, s), opacity=0.9, units=("um", "um"))
        L["atlas"].colormap = cmap; L["atlas"].contour = 1; L["atlas"].editable = False
        L["track"] = viewer.add_shapes([np.asarray(t) for t in r["track"]], shape_type="path", name="fiber track",
                                       edge_color="white", edge_width=15, units=("um", "um"))
        L["gcamp"] = viewer.add_shapes([np.asarray(q) for q in r["gcamp"]], shape_type="polygon", name="GCaMP area",
                                       edge_color="#ffcc00", face_color=[1, 0.8, 0, 0.12], edge_width=12, units=("um", "um"))
        L["tip"] = viewer.add_points(np.array([r["tip"]]) if r["tip"] else np.zeros((0, 2)), name="fiber tip", size=40,
                                     face_color="red", border_color="white", units=("um", "um"))
        L["track"].events.data.connect(lambda e=None: on_marks("track"))
        L["gcamp"].events.data.connect(lambda e=None: on_marks("gcamp"))
        L["tip"].events.data.connect(lambda e=None: on_marks("tip"))
        sync_widgets(); render()
        if reset_view:
            viewer.reset_view()

    def render():
        r = rec(); T = S["T"] = R.Transform(np.array(r["A0"]), r["landmarks"])
        h, w_ = S["img"].shape[1:]
        g = atlas.group_of(R.render_ids(atlas, T, r["plane"], 0, 0, S["step"], h, w_))
        L["atlas"].data = g.astype(np.uint8)
        for k in ("drag_me", "track", "gcamp", "tip"):
            if k in L and L[k] in viewer.layers:
                viewer.layers.move(viewer.layers.index(L[k]), len(viewer.layers) - 1)
        upd_status()

    def upd_status():
        r = rec()
        breg.setText(f"~ bregma {R.bregma_mm(r['plane']['ap_um']):+.2f} mm")
        title.setText(f"<b>{r['file']}</b> section {r['section']} &nbsp; mouse <b>{r['mouse']}</b>"
                      + ("  (done)" if r.get("done") else ""))
        locked = fitted_or_marked()
        for wd in (b_ccw, b_cw, b_flip, ang):
            wd.setEnabled(not locked)
        n_on = sum(1 for l in r["landmarks"] if l.get("enabled", True))
        tip_txt = "no tip"
        if r["tip"] and S["T"] is not None:
            p = S["T"](np.array([r["tip"]]))[0]
            acr = atlas.id2acr.get(int(atlas.ids_at(np.array([p[0]]), np.array([p[1]]), r["plane"])[0]), "?")
            tip_txt = f"tip in <b>{acr}</b>"
        status.setText(f"{n_on} landmarks; {len(r['track'])} track piece(s), {tip_txt}, {len(r['gcamp'])} GCaMP area(s)"
                       + (" &nbsp; [orientation locked]" if locked else ""))

    def sync_widgets():
        r = rec(); pl = r["plane"]
        for wd, v in ((ap_spin, pl["ap_um"]), (yaw, pl["yaw_deg"]), (pitch, pl["pitch_deg"]), (ang, r["orient"]["angle"])):
            wd.blockSignals(True); wd.setValue(v); wd.blockSignals(False)

    # orientation
    def orient(op):
        r = rec()
        if fitted_or_marked():
            status.setText("orientation is locked (fit or marks exist) - 'reset section' to change it"); return
        o = r["orient"]
        if op == "ccw":
            o["k90"] = (o["k90"] + 1) % 4
        elif op == "cw":
            o["k90"] = (o["k90"] - 1) % 4
        elif op == "flip":
            o["flip_lr"] = 1 - o["flip_lr"]; o["k90"] = (-o["k90"]) % 4; o["angle"] = -o["angle"]
        else:
            o["angle"] = float(ang.value())
        r["A0"] = None; log("orient", **o); save(); build_section(reset_view=True)

    # plane / fit
    def on_plane(_=None):
        r = rec()
        r["plane"] = {"ap_um": ap_spin.value(), "yaw_deg": yaw.value(), "pitch_deg": pitch.value()}
        S["last_plane"] = dict(r["plane"]); save(); render()

    def fit_box():
        rec()["A0"] = box_affine().tolist(); log("fit_box"); save(); render()

    def nudge(what):
        y0, y1, x0, x1 = tbox_um(); f, d = 1.02, 50.0
        kw = {"narrower": dict(sx=f), "wider": dict(sx=1 / f), "shorter": dict(sy=f), "taller": dict(sy=1 / f),
              "left": dict(dx=-d), "right": dict(dx=d), "up": dict(dy=-d), "down": dict(dy=d)}[what]
        rec()["A0"] = adjust_affine(rec()["A0"], ((y0 + y1) / 2, (x0 + x1) / 2), **kw).tolist()
        log("nudge", what=what); save(); render()

    # seeds
    def seed():
        r = rec(); T = S["T"]; h, w_ = S["img"].shape[1:]
        g = atlas.group_of(R.render_ids(atlas, T, r["plane"], 0, 0, S["step"], h, w_))
        wanted = list(dict.fromkeys(R.COARSE_DEFAULT + R.FINE_DEFAULT))
        pts, grp = R.seed_points(g, wanted, 0, 0, S["step"], SEED_SPACING, SEED_AREA)
        t = T(pts) if len(pts) else np.zeros((0, 2))
        feats = pd.DataFrame({"sy": pts[:, 0], "sx": pts[:, 1], "tdv": t[:, 0], "tml": t[:, 1],
                              "group": pd.Categorical(grp, categories=[g_[1] for g_ in R.GROUPS])})
        clear_seeds()
        L["drag_me"] = viewer.add_points(pts, name="drag_me", features=feats, size=24, face_color="group",
                                         face_color_cycle=[g_[2] for g_ in R.GROUPS], border_color="white",
                                         border_width=0.1, units=("um", "um"))
        L["drag_me"].mode = "select"; viewer.layers.selection.active = L["drag_me"]
        status.setText(f"{len(pts)} seeds. Drag the wrong ones onto the anatomy, then 'apply drags'.")

    def clear_seeds():
        if "drag_me" in L and L["drag_me"] in viewer.layers:
            viewer.layers.remove(L.pop("drag_me"))

    def apply_drags():
        r = rec()
        if "drag_me" not in L:
            return
        f = L["drag_me"].features; pos = np.asarray(L["drag_me"].data, float)
        seed0 = np.stack([f["sy"].to_numpy(float), f["sx"].to_numpy(float)], 1)
        moved = np.linalg.norm(pos - seed0, axis=1) > 1.0
        keep = np.where(moved | pin.isChecked())[0]
        if not moved.any():
            status.setText("no seed was moved"); return
        batch = 1 + max([l.get("batch", 0) for l in r["landmarks"]] or [0])
        new = [{"q": list(map(float, pos[j])), "t": [float(f["tdv"].iloc[j]), float(f["tml"].iloc[j])],
                "kind": "coarse", "group": str(f["group"].iloc[j]), "batch": batch, "enabled": True,
                "pinned": bool(not moved[j])} for j in keep]
        r["landmarks"].extend(new)
        bad = [c for c in R.contradictions(r["landmarks"], r["A0"]) if max(c[0], c[1]) >= len(r["landmarks"]) - len(new)]
        h, w_ = S["img"].shape[1:]
        if bad or R.Transform(np.array(r["A0"]), r["landmarks"]).min_jacobian(0, 0, S["step"] * 8, h // 8, w_ // 8) <= 0:
            r["landmarks"] = r["landmarks"][: -len(new)]
            status.setText("refused: contradictory or folding drags - move fewer points / one structure at a border")
            return
        log("apply", n=len(new), batch=batch); save(); clear_seeds(); render()

    def undo():
        r = rec(); on = [l for l in r["landmarks"] if l.get("enabled", True)]
        if not on:
            return
        b = max(l.get("batch", 0) for l in on)
        for l in r["landmarks"]:
            if l.get("batch", 0) == b:
                l["enabled"] = False
        log("undo", batch=b); save(); render()

    # marks
    def on_marks(kind):
        r = rec()
        if kind == "track":
            r["track"] = [np.asarray(p, float).tolist() for p in L["track"].data]
        elif kind == "gcamp":
            r["gcamp"] = [np.asarray(p, float).tolist() for p in L["gcamp"].data]
        else:
            d = np.asarray(L["tip"].data, float)
            if len(d) > 1:                       # one tip: keep the newest click
                L["tip"].events.data.disconnect(); L["tip"].data = d[-1:]
                L["tip"].events.data.connect(lambda e=None: on_marks("tip"))
                d = d[-1:]
            r["tip"] = d[0].tolist() if len(d) else None
        log("mark", kind=kind); save(); upd_status()

    def draw(kind):
        lay_ = L[kind]; viewer.layers.selection.active = lay_
        lay_.mode = {"track": "add_path", "gcamp": "add_polygon", "tip": "add"}[kind]
        status.setText({"track": "Click along the fiber track; double-click to finish.",
                        "gcamp": "Click around the GCaMP expression; double-click to close.",
                        "tip": "Click the fiber tip."}[kind])

    def done():
        rec()["done"] = True; log("done"); save(); refresh_lists()
        status.setText("section marked done.")

    def reset():
        r = rec()
        r["landmarks"], r["track"], r["tip"], r["gcamp"], r["A0"], r["done"] = [], [], None, [], None, False
        log("reset"); save(); build_section(reset_view=True)

    # ---------------- wiring
    flist.currentRowChanged.connect(lambda i: i >= 0 and open_file(files[i]))
    b_box.clicked.connect(box_mode); b_del.clicked.connect(delete_section)
    b_open.clicked.connect(lambda: slist.currentRow() >= 0 and open_section(S["secs"][slist.currentRow()]))
    slist.itemDoubleClicked.connect(lambda it: open_section(S["secs"][slist.row(it)]))
    b_back.clicked.connect(lambda: open_file(S["file"]))
    b_ccw.clicked.connect(lambda: orient("ccw")); b_cw.clicked.connect(lambda: orient("cw"))
    b_flip.clicked.connect(lambda: orient("flip")); ang.valueChanged.connect(lambda _: orient("angle"))
    for wd in (ap_spin, yaw, pitch):
        wd.valueChanged.connect(on_plane)
    b_fit.clicked.connect(fit_box)
    for k, b in nud.items():
        b.clicked.connect(lambda _=False, k=k: nudge(k))
    b_seed.clicked.connect(seed); b_apply.clicked.connect(apply_drags); b_clear.clicked.connect(clear_seeds)
    b_undo.clicked.connect(undo)
    b_track.clicked.connect(lambda: draw("track")); b_tip.clicked.connect(lambda: draw("tip"))
    b_gc.clicked.connect(lambda: draw("gcamp"))
    b_done.clicked.connect(done); b_reset.clicked.connect(reset)

    open_file(args.start if args.start in files else files[0])
    napari.run()
    save()


if __name__ == "__main__":
    main()
