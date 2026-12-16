"""
2D registration of a brain section to the Allen CCFv3 (25 um), used by
register_count.py and fp_placement.py.

REGION  configure(region) sets the counted region (any Allen acronym) and splits it
  into its subdivisions; the landmark set (forebrain or brainstem) is chosen from
  where the region sits in the Allen hierarchy unless given.

COORDINATES
  section   (y, x) in microns on the ORIENTED image (dorsal up, injected side right)
  plane     (dv, ml) in microns on one Allen CCFv3 coronal plane (25 um atlas)
  ap        microns from the front of the CCF; the plane may be tilted:
                ap(dv, ml) = ap0 + tan(yaw) * (ml - ML_C) + tan(pitch) * (dv - DV_C)
            yaw  = left and right hemispheres at different AP (cutting angle about DV)
            pitch = dorsal and ventral at different AP (cutting angle about ML)
  bregma    reported as (5400 - ap) / 1000 mm, the convention AP_histology/SHARP-Track
            use. It is an approximation of Paxinos bregma, not a measurement.

THE MAP  section -> plane:
    M(x) = A0 x  +  delta_coarse(x)  +  delta_fine(x)
  A0             the starting affine: "fit box" (tissue bbox -> atlas brain bbox) plus
                 the narrower/wider/.../up/down nudges. Landmarks never change it, so
                 landmarks clustered in one region cannot rescale the whole section.
  delta_coarse   Gaussian RBF through large-structure landmarks (sigma 700 um):
                 ventricles, hippocampus, tracts, brain edge, cortex, striatum...
  delta_fine     Gaussian RBF through small-structure landmarks (sigma 200 um):
                 the counted region and small neighbours (SMALL_GROUPS) - always,
                 whichever stage they were dragged in - so reshaping a small nucleus
                 never drags the hippocampus.
  Ridge 0.05, scaled up where landmarks are dense relative to sigma, so a row of
  pinned seeds smooths instead of oscillating. This is the Gaussian point-pair
  model of BigWarp (Bogovic et al. 2016).

CONTRADICTIONS  Two landmarks dropped at nearly the same place but pointing at
  different atlas positions (e.g. an MEA seed and a CEAm seed on their shared border,
  dragged to the same spot) cannot both hold; interpolating between them swings
  wildly. contradictions() finds them and the GUI refuses the apply.

A LANDMARK
  A seed is drawn ON a boundary at section point p. Dragging it to q says
  "the atlas point currently shown at p belongs at q":  M'(q) = M(p).
  Stored as q (section um) and t = M(p) (plane um), so a landmark stays valid
  when the fit around it changes.

Section -> atlas is the only direction ever needed: outlines are drawn by
sampling the atlas at M(every display pixel), cells are labelled at M(cell).
Nothing is inverted.
"""
from __future__ import annotations

import numpy as np

RES = 25.0                     # atlas voxel, um
BREGMA_AP_UM = 5400.0          # CCF AP of bregma (AP_histology / SHARP-Track convention)
SIGMA_COARSE, SIGMA_FINE = 700.0, 200.0
RIDGE = 0.05

# Landmark sets: structures drawn on the section and offered as seeds, by brain level.
# Order matters: later entries paint over earlier ones; the counted region goes last.
LANDMARK_SETS = {
    "forebrain": dict(
        groups=[("root", "brain outline", "#ffe066"),
                ("Isocortex", "cortex", "#bbbbbb"),
                ("HPF", "hippocampus", "#7fff00"),
                ("CP", "striatum", "#4cc9f0"),
                ("GPe,GPi,SI", "pallidum/SI", "#4895ef"),
                ("TH", "thalamus", "#9d8df1"),
                ("HY", "hypothalamus", "#b5838d"),
                ("VS", "ventricles", "#ff9e00"),
                ("int,opt,st,cc,fi,cpd,mfb", "tracts", "#ff3b6b"),
                ("BLA,LA,BMA", "BLA/LA/BMA", "#ffb703"),
                ("MEA", "MEA", "#c77dff"),
                ("CEA", "CEA", "#00b4d8")],
        coarse=["brain outline", "ventricles", "hippocampus", "tracts"],
        fine=["BLA/LA/BMA", "tracts", "striatum"],
        small={"MEA", "BLA/LA/BMA", "CEA"}),
    "brainstem": dict(
        groups=[("root", "brain outline", "#ffe066"),
                ("CB", "cerebellum", "#bbbbbb"),
                ("PRNr,PRNc,TRN", "pontine reticular", "#6c757d"),
                ("PSV,SUT,V", "trigeminal nuclei", "#4cc9f0"),
                ("MV,SUV,LAV", "vestibular nuclei", "#9d8df1"),
                ("PCG,LDT,DTN,B,SLD", "central gray/LDT", "#b5838d"),
                ("V4", "4th ventricle", "#ff9e00"),
                ("scp,mcp,icp,mlf", "peduncles/tracts", "#ff3b6b"),
                ("PB", "PB", "#ffb703"),
                ("LC", "LC", "#c77dff")],
        coarse=["brain outline", "4th ventricle", "cerebellum", "peduncles/tracts"],
        fine=["PB", "LC", "peduncles/tracts", "4th ventricle"],
        small={"PB", "LC"}),
}
REGION_COLORS = ["#00e5ff", "#00ff9f", "#ff4df0", "#ffd400", "#ff6b00", "#b388ff", "#00b0ff", "#76ff03",
                 "#ff8fab", "#ffffff"]
EXAMPLES = "CEA, BLA, PVH, LHA, PVT, LC"

# Current configuration. These defaults (CEA, forebrain landmarks) hold until configure() is called.
REGION, LANDMARKS = "CEA", "forebrain"
TARGETS = ("CEAc", "CEAl", "CEAm")    # the counted subdivisions of REGION
GROUPS = LANDMARK_SETS["forebrain"]["groups"] + [(t, t, c) for t, c in zip(TARGETS, REGION_COLORS)]
COARSE_DEFAULT = ["brain outline", "ventricles", "hippocampus", "tracts"]
FINE_DEFAULT = list(TARGETS) + ["BLA/LA/BMA", "tracts", "striatum"]
SMALL_GROUPS = set(TARGETS) | {"MEA", "BLA/LA/BMA"}     # always corrected locally
FOCUS = TARGETS                       # structures the close-up is centred on
DEFAULT_AP_UM = 6600.0

_BG = None


def brainglobe():
    global _BG
    if _BG is None:
        from brainglobe_atlasapi import BrainGlobeAtlas
        _BG = BrainGlobeAtlas("allen_mouse_25um", check_latest=False)
    return _BG


def subdivisions(region: str):
    """Allen acronyms counted for `region`.

    One acronym: its direct children in the Allen hierarchy (CEA -> CEAc, CEAl, CEAm), or the
    region itself if it has none. The region comes first if some voxels carry its own label.
    Several comma-separated acronyms: used as given."""
    a = brainglobe()
    parts = [x.strip() for x in region.split(",") if x.strip()]
    for x in parts:
        if x not in a.structures.acronym_to_id_map:
            raise ValueError(f"'{x}' is not an Allen acronym (examples: {EXAMPLES}).")
    if len(parts) > 1:
        return parts
    r = parts[0]
    depth = len(a.structures[r]["structure_id_path"])
    kids = [d for d in a.get_structure_descendants(r) if len(a.structures[d]["structure_id_path"]) == depth + 1]
    if not kids:
        return [r]
    own = bool(np.any(a.annotation == a.structures[r]["id"]))
    return ([r] if own else []) + kids


def configure(region: str, landmarks: str | None = None):
    """Set the counted region and the landmark set. Call before Atlas() is built."""
    global REGION, LANDMARKS, TARGETS, GROUPS, COARSE_DEFAULT, FINE_DEFAULT, SMALL_GROUPS, FOCUS, DEFAULT_AP_UM
    a = brainglobe()
    targets = subdivisions(region)
    hind = {a.structures[x]["id"] for x in ("HB", "CB")}
    if landmarks is None:
        path = a.structures[targets[0]]["structure_id_path"]
        landmarks = "brainstem" if hind & set(path) else "forebrain"
    if landmarks not in LANDMARK_SETS:
        raise ValueError(f"landmark set must be one of {', '.join(LANDMARK_SETS)}")
    base = LANDMARK_SETS[landmarks]

    # the region and its sub-structures are drawn as targets, not as landmark structures
    family = set(targets)
    for x in [y.strip() for y in region.split(",")] + targets:
        family |= {x, *a.get_structure_descendants(x)}
    groups, renamed = [], {}
    for acrs, name, col in base["groups"]:
        keep = [x for x in acrs.split(",") if x not in family]
        if not keep:
            continue
        new = name if len(keep) == len(acrs.split(",")) else "/".join(keep)
        renamed[name] = new
        groups.append((",".join(keep), new, col))
    groups += [(t, t, REGION_COLORS[k % len(REGION_COLORS)]) for k, t in enumerate(targets)]

    REGION, LANDMARKS, TARGETS, FOCUS = region, landmarks, tuple(targets), tuple(targets)
    GROUPS = groups
    COARSE_DEFAULT = [renamed[n] for n in base["coarse"] if n in renamed]
    FINE_DEFAULT = list(targets) + [renamed[n] for n in base["fine"] if n in renamed]
    SMALL_GROUPS = set(targets) | {renamed[n] for n in base["small"] if n in renamed}
    ids = [a.structures[t]["id"] for t in targets]
    ids += [a.structures[d]["id"] for t in targets for d in a.get_structure_descendants(t)]
    per_ap = np.isin(a.annotation, ids).sum(axis=(1, 2))
    DEFAULT_AP_UM = float(round((np.arange(len(per_ap)) * per_ap).sum() / per_ap.sum()) * RES)


def load_settings(path) -> dict:
    """Saved region / landmark set of a data folder ({} if none)."""
    import json
    from pathlib import Path
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def save_settings(path):
    import json
    from pathlib import Path
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"region": REGION, "landmarks": LANDMARKS, "subdivisions": list(TARGETS)}, indent=1),
                 encoding="utf-8")


def describe():
    sub = ", ".join(TARGETS)
    return f"{REGION}" + (f" ({sub})" if sub != REGION else "") + f"; {LANDMARKS} landmarks"


# ---------------------------------------------------------------------------
# atlas
# ---------------------------------------------------------------------------
class Atlas:
    def __init__(self):
        a = brainglobe()
        self.bg = a
        self.ann = a.annotation                       # (AP, DV, ML), asr
        self.shape = np.array(self.ann.shape)
        self.DV_C = self.shape[1] * RES / 2
        self.ML_C = self.shape[2] * RES / 2
        ids = np.unique(self.ann)
        self.id2acr = {int(i): (a.structures[int(i)]["acronym"] if i else "outside") for i in ids}
        # group of every annotation id, as a compact sorted table (Allen ids reach ~6e8,
        # so a direct lookup array would be 600 MB)
        self.uids = ids.astype(np.int64)
        self.ugroup = np.zeros(len(ids), np.uint8)
        self.group_names = [g[1] for g in GROUPS]
        self.group_colors = {k + 1: g[2] for k, g in enumerate(GROUPS)}
        for k, (acrs, _name, _c) in enumerate(GROUPS, start=1):
            for acr in acrs.split(","):
                if acr == "root":
                    self.ugroup[ids > 0] = k
                    continue
                members = [a.structures[acr]["id"]] + [a.structures[d]["id"] for d in a.get_structure_descendants(acr)]
                self.ugroup[np.isin(ids, members)] = k
        # annotation id -> counted subdivision (a parent listed first is overridden by its children)
        self.target_ids = {}
        for t in TARGETS:
            for d in [t] + list(a.get_structure_descendants(t)):
                self.target_ids[a.structures[d]["id"]] = t

    def group_of(self, id_img):
        """Display-group index (1-based, see GROUPS; 0 = outside) for annotation ids."""
        return self.ugroup[np.searchsorted(self.uids, id_img)]

    def ap_of(self, dv, ml, plane):
        ap0, yaw, pitch = plane["ap_um"], np.radians(plane["yaw_deg"]), np.radians(plane["pitch_deg"])
        return ap0 + np.tan(yaw) * (ml - self.ML_C) + np.tan(pitch) * (dv - self.DV_C)

    def ids_at(self, dv, ml, plane):
        """Annotation ids at plane points (arrays of um), nearest voxel, 0 outside."""
        ap = self.ap_of(dv, ml, plane)
        ijk = np.stack([np.rint(ap / RES), np.rint(dv / RES), np.rint(ml / RES)]).astype(int)
        ok = np.all((ijk >= 0) & (ijk < self.shape[:, None].reshape((3,) + (1,) * (ijk.ndim - 1))), axis=0)
        ijk = np.where(ok, ijk, 0)
        return np.where(ok, self.ann[ijk[0], ijk[1], ijk[2]], 0)

    def plane_brain_bbox(self, plane):
        """(dv0, dv1, ml0, ml1) um of the brain in this plane."""
        dv, ml = np.meshgrid(np.arange(self.shape[1]) * RES, np.arange(self.shape[2]) * RES, indexing="ij")
        m = self.ids_at(dv, ml, plane) > 0
        if not m.any():
            return None
        r, c = np.where(m.any(1))[0], np.where(m.any(0))[0]
        return r[0] * RES, r[-1] * RES, c[0] * RES, c[-1] * RES


def bregma_mm(ap_um):
    return (BREGMA_AP_UM - np.asarray(ap_um, float)) / 1000.0


# ---------------------------------------------------------------------------
# transform
# ---------------------------------------------------------------------------
def box_affine(sec_box, atl_box):
    """Affine (2x3) mapping section bbox (y0,y1,x0,x1) onto atlas bbox (dv0,dv1,ml0,ml1)."""
    y0, y1, x0, x1 = sec_box
    d0, d1, m0, m1 = atl_box
    sy, sx = (d1 - d0) / max(y1 - y0, 1), (m1 - m0) / max(x1 - x0, 1)
    return np.array([[sy, 0, d0 - sy * y0], [0, sx, m0 - sx * x0]], float)


def apply_affine(A, pts):
    pts = np.asarray(pts, float).reshape(-1, 2)
    return pts @ A[:, :2].T + A[:, 2]


def _gauss(a, b, sigma):
    d2 = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
    return np.exp(-d2 / (2 * sigma ** 2))


class RBF:
    def __init__(self, centres, residuals, sigma, ridge=RIDGE):
        self.c = np.asarray(centres, float).reshape(-1, 2)
        self.sigma = sigma
        if len(self.c) == 0:
            self.w = np.zeros((0, 2))
            return
        K = _gauss(self.c, self.c, sigma)
        lam = ridge * max(1.0, float(np.median(K.sum(1))))    # dense landmarks -> smooth, not oscillate
        self.w = np.linalg.solve(K + lam * np.eye(len(K)), np.asarray(residuals, float))

    def __call__(self, pts):
        pts = np.asarray(pts, float).reshape(-1, 2)
        if len(self.c) == 0:
            return np.zeros_like(pts)
        out = np.zeros_like(pts)
        for s in range(0, len(pts), 200_000):       # chunk: display grids are ~1e6 points
            out[s:s + 200_000] = _gauss(pts[s:s + 200_000], self.c, self.sigma) @ self.w
        return out


def is_local(l) -> bool:
    return l.get("group") in SMALL_GROUPS or l.get("kind") == "fine"


class Transform:
    """M: section um -> plane um, from the starting affine A0 and the landmark list."""

    def __init__(self, A0, landmarks):
        self.A0 = self.A = np.asarray(A0, float)
        on = [l for l in landmarks if l.get("enabled", True)]
        co = [l for l in on if not is_local(l)]
        fi = [l for l in on if is_local(l)]
        self.n_coarse, self.n_fine = len(co), len(fi)
        qc = np.array([l["q"] for l in co], float).reshape(-1, 2)
        tc = np.array([l["t"] for l in co], float).reshape(-1, 2)
        self.rc = RBF(qc, tc - apply_affine(self.A, qc), SIGMA_COARSE)
        qf = np.array([l["q"] for l in fi], float).reshape(-1, 2)
        tf = np.array([l["t"] for l in fi], float).reshape(-1, 2)
        base = apply_affine(self.A, qf) + self.rc(qf)
        self.rf = RBF(qf, tf - base, SIGMA_FINE)

    def __call__(self, pts):
        pts = np.asarray(pts, float).reshape(-1, 2)
        return apply_affine(self.A, pts) + self.rc(pts) + self.rf(pts)

    def grid(self, y0, x0, step, h, w):
        yy, xx = np.meshgrid(y0 + np.arange(h) * step, x0 + np.arange(w) * step, indexing="ij")
        p = self(np.stack([yy.ravel(), xx.ravel()], 1))
        return p[:, 0].reshape(h, w), p[:, 1].reshape(h, w)

    def residuals(self, landmarks):
        """|M(q) - t| per landmark, um: how well each landmark is honoured."""
        if not landmarks:
            return np.zeros(0)
        q = np.array([l["q"] for l in landmarks], float)
        t = np.array([l["t"] for l in landmarks], float)
        return np.linalg.norm(self(q) - t, axis=1)

    def min_jacobian(self, y0, x0, step, h, w):
        """Smallest det(dM/dx) over a grid, relative to the affine's. <0 = folded."""
        dv, ml = self.grid(y0, x0, step, h, w)
        a = np.gradient(dv, step, axis=0); b = np.gradient(dv, step, axis=1)
        c = np.gradient(ml, step, axis=0); d = np.gradient(ml, step, axis=1)
        det = a * d - b * c
        return float(det.min() / np.linalg.det(self.A[:, :2]))


def contradictions(landmarks, A0, near_um=60.0, slack_um=40.0):
    """Pairs of enabled landmarks that cannot both hold: dropped within near_um of each
    other in the section, but pointing at atlas positions much farther apart than the
    local scale allows (plus slack_um). Returns [(i, j, dq, dt)] with list indices."""
    on = [(k, l) for k, l in enumerate(landmarks) if l.get("enabled", True)]
    if len(on) < 2:
        return []
    from scipy.spatial import cKDTree
    q = np.array([l["q"] for _, l in on], float)
    t = np.array([l["t"] for _, l in on], float)
    scale = np.abs(np.linalg.eigvals(np.asarray(A0, float)[:, :2])).max()
    out = []
    for a, b in sorted(cKDTree(q).query_pairs(near_um)):
        dq = np.linalg.norm(q[a] - q[b]); dt = np.linalg.norm(t[a] - t[b])
        if dt > 1.5 * scale * dq + slack_um:
            out.append((on[a][0], on[b][0], float(dq), float(dt)))
    return out


# ---------------------------------------------------------------------------
# rendering and seeding
# ---------------------------------------------------------------------------
def render_ids(atlas, T, plane, y0, x0, step, h, w):
    dv, ml = T.grid(y0, x0, step, h, w)
    return atlas.ids_at(dv, ml, plane)


def seed_points(group_img, groups_wanted, y0, x0, step, spacing_um, min_area_um2, bbox=None):
    """Points spaced ~spacing_um along each wanted group's outline, per connected piece.

    group_img: group index image (1-based, see GROUPS) on the display grid.
    Returns (points (N,2) section um, group names list).
    """
    from scipy import ndimage as ndi
    from skimage import measure
    names = [g[1] for g in GROUPS]
    pts, grp, spc = [], [], []
    # small structures (SMALL_GROUPS) use fine spacing / area even when seeding coarsely,
    # and go first so that on a shared border THEIR seed is the one kept
    fine_sp, fine_area = min(spacing_um, 90.0), min(min_area_um2, 0.01e6)
    groups_wanted = sorted(groups_wanted, key=lambda gn: gn not in SMALL_GROUPS)
    for gname in groups_wanted:
        sp_g = fine_sp if gname in SMALL_GROUPS else spacing_um
        min_px = (fine_area if gname in SMALL_GROUPS else min_area_um2) / step ** 2
        k = names.index(gname) + 1
        m = group_img >= 1 if gname == "brain outline" else group_img == k
        if not m.any():
            continue
        cc, n = ndi.label(m)
        for c in range(1, n + 1):
            comp = cc == c
            if comp.sum() < min_px:
                continue
            for path in measure.find_contours(np.pad(comp, 1).astype(float), 0.5):
                path = path - 1
                seg = np.linalg.norm(np.diff(path, axis=0), axis=1) * step
                L = seg.sum()
                if L < 2 * sp_g:
                    continue
                s = np.concatenate([[0], np.cumsum(seg)])
                for d in np.arange(sp_g / 2, L, sp_g):
                    j = min(np.searchsorted(s, d), len(path) - 1)
                    y, x = y0 + path[j, 0] * step, x0 + path[j, 1] * step
                    if bbox and not (bbox[0] <= y <= bbox[1] and bbox[2] <= x <= bbox[3]):
                        continue
                    pts.append((y, x)); grp.append(gname); spc.append(sp_g)
    # shared borders (e.g. MEA/CEAm) get a seed from each side; keep one per spot so the
    # same boundary cannot be dragged twice to contradictory places
    keep, P = [], np.array(pts, float).reshape(-1, 2)
    for k in range(len(P)):
        if all(np.linalg.norm(P[k] - P[j]) > 0.4 * min(spc[k], spc[j]) for j in keep):
            keep.append(k)
    return P[keep], [grp[k] for k in keep]


# ---------------------------------------------------------------------------
# self test
# ---------------------------------------------------------------------------
def self_test():
    rng = np.random.default_rng(1)
    A0 = np.array([[0.8, 0.05, 100.0], [-0.03, 0.9, 250.0]])
    T = Transform(A0, [])
    p = rng.random((5, 2)) * 5000
    assert np.allclose(T(p), apply_affine(A0, p))
    # landmarks clustered in one region leave the far side of the section alone
    A_true = np.array([[1.1, 0.0, 300.0], [0.0, 0.95, -200.0]])
    q = np.column_stack([rng.uniform(5000, 7000, 30), rng.uniform(2000, 9000, 30)])
    lm = [{"q": list(a), "t": list(b + rng.normal(0, 150, 2)), "kind": "coarse", "group": "tracts"}
          for a, b in zip(q, apply_affine(A_true, q))]
    T = Transform(A_true, lm)
    far = np.linalg.norm(T([[1000.0, 5500.0]])[0] - apply_affine(A_true, [[1000.0, 5500.0]])[0])
    assert far < 5, far
    print(f"30 ventral landmarks move dorsal cortex by {far:.2f} um  OK")
    # landmarks on the counted region stay local even when dragged in the coarse stage
    base = Transform(A_true, [])
    l = {"q": [5000.0, 3000.0], "t": list(base([[5000.0, 3000.0]])[0] + [80, 0]), "kind": "coarse", "group": "CEAm"}
    T = Transform(A_true, [l])
    assert T.n_fine == 1 and np.linalg.norm(T([[5000, 3700]])[0] - base([[5000, 3700]])[0]) < 2
    print("CEAm landmark from the coarse stage is local: OK")
    # contradictory pair detected
    c = contradictions([{"q": [5000, 3000], "t": [100, 100]}, {"q": [5005, 3000], "t": [100, 300]}], A_true)
    assert len(c) == 1
    print("contradiction detected: OK")
    # a single fine landmark moves its neighbourhood, not the far field
    base = Transform(A_true, [])
    qf = np.array([4000.0, 4000.0]); tf = base(qf)[0] + [60.0, -40.0]
    T = Transform(A_true, [{"q": list(qf), "t": list(tf), "kind": "fine"}])
    near = np.linalg.norm(T(qf)[0] - tf); far = np.linalg.norm(T([[4000, 5500]])[0] - base([[4000, 5500]])[0])
    assert near < 10 and far < 1, (near, far)
    print(f"fine landmark: honoured to {near:.1f} um, 1.5 mm away moved {far:.3f} um  OK")
    # drag semantics: landmark (q, M(p)) makes M'(q) ~= M(p)
    p0 = np.array([[3000.0, 2000.0]]); q0 = p0 + [[120.0, 80.0]]
    T0 = Transform(A_true, [])
    T1 = Transform(A_true, [{"q": list(q0[0]), "t": list(T0(p0)[0]), "kind": "coarse"}])
    assert np.linalg.norm(T1(q0) - T0(p0)) < 15
    print("drag semantics M'(q) = M(p): OK")
    assert T1.min_jacobian(0, 0, 50, 120, 120) > 0
    print("no folding: OK")


if __name__ == "__main__":
    self_test()
