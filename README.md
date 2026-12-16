# Section-to-atlas registration

napari tools for registering coronal brain sections from a slide scanner to the
Allen Mouse Brain Common Coordinate Framework (CCFv3, 25 µm), then either

- **counting labelled cells in a brain region of your choice and around it**, or
- **marking optic fiber tips and viral expression** and drawing a placement schematic.

The region is any Allen acronym (`CEA`, `BLA`, `PVH`, `LHA`, `LC`, ...). A region
with Allen subdivisions is counted per subdivision (`CEA` gives CEAc, CEAl and
CEAm); cells outside it are tallied by the Allen region they fall in.

Registration is done by hand: choose the coronal plane (AP plus cutting-angle
tilt), scale the atlas to the tissue, then drag seeded boundary points onto the
anatomy. Each drag becomes a landmark in a Gaussian radial-basis correction, so
local fixes stay local. The labelled channel stays hidden until the boundaries
are locked, so cell positions cannot influence where borders are drawn.

Used for the CEA cell counts (Extended Data Fig. 6d; `--region CEA`) and fiber
placements (Fig. 3b; plate at `--ap 6500`) in
Bair-Marshall, Mengden et al. (2026).

## Install

```
conda create -n atlasreg python=3.13
conda activate atlasreg
pip install -r requirements.txt
```

The Allen atlas (`allen_mouse_25um`) is downloaded by brainglobe-atlasapi on
first use (about 70 MB). Tested with Python 3.13, napari 0.9 and
brainglobe-atlasapi 3.0.

Input images are TIFFs with one coronal section per file (for cell counting) or
one or more sections per file (for fiber placement), with ImageJ channel labels
such as `DAPI` and `FITC` and the pixel size in the metadata. Fiji's Bio-Formats
export of slide-scanner files produces this.

## Cell counting

```
python register_count.py <folder>/oriented --region CEA
```

The region is asked for in a dialog if `--region` is not given, and is saved
with the folder (`_register/_settings.json`), so later sessions and the export
scripts use it automatically. Several acronyms can be counted together
(`--region CEAc,CEAm`).

| Step | Script | Output |
|---|---|---|
| 1 orient | `orient_slices.py <folder>` | `<folder>/_orient/orientation.csv`: flip / rotate so dorsal is up and the injected side is on the right |
| 2 write | `apply_orientation.py <folder>` | `<folder>/oriented/*.tif`, plus a contact sheet |
| 3 register and count | `register_count.py <folder>/oriented` | `oriented/_register/<section>.json`: plane, landmarks, cells, history |
| 4 tables | `export_counts.py <folder>/oriented` | tables and QC images in `oriented/_register/results/` |
| figure outlines | `export_overlay_svg.py <folder>/oriented` | `<section>_atlas_overlay.svg`, the fitted outlines at the TIFF's pixel scale |

In `register_count.py`, each section goes through four steps shown in the side
panel: **plane** (AP, yaw, pitch, "fit box", nudges), **coarse** landmarks on the
whole section, **fine** landmarks on a full-resolution close-up of the region,
then **lock** and click cells. The panel shows live counts within each
subdivision and around the region. Records save on every change and reopening
resumes. Boundary edits made after the labelled channel was shown are recorded
and flagged in the tables.

`export_counts.py` writes:

- `cells.csv`: every cell with its atlas coordinates, approximate bregma, Allen region, subdivision of the counted region and side
- `counts_by_section.csv` and `counts_by_animal.csv`: cells in each subdivision, total within, around (outside the region, same side) and contralateral
- `counts_by_region.csv`: cells per Allen region for each section and side, i.e. what is around the region
- `qc/<section>.png`: close-up with outlines and cells, for checking each section

Animal IDs default to the file name up to the first underscore; correct them
in `oriented/_register/animals.csv`.

## Fiber placement

| Step | Script | Output |
|---|---|---|
| 1 mark | `fp_placement.py <folder>` | `<folder>/_fp/<file>__s<N>.json` per boxed section |
| 2 schematic | `fp_schematic.py <folder>` | `_fp/results/fp_placement_schematic.svg/.png` and `_table.csv` |

In `fp_placement.py`, give the targeted region (`--region`, or the dialog; saved
in `_fp/_settings.json`), box each section in a file, orient it, fit the atlas as
above, then mark the fiber tip, the fiber track and the GCaMP area.
`fp_schematic.py` takes the tip closest to the chosen plate (`--ap`, CCF µm;
default the centre of the targeted region) for each mouse, mirrors all placements
onto one hemisphere, and draws them on a single Allen plate with each tip's true
AP in the legend. `--exclude` leaves mice out. The file inventory
(`_fp/files.csv`: mouse, pixel size, channel order) is written once and can be
edited.

## Coordinates

- CCF AP, DV and ML are in µm. The approximate distance from bregma is
  (5400 − AP) / 1000 mm, the convention of AP_histology and SHARP-Track; it is
  an approximation, not a measurement.
- The landmark structures drawn and seeded come from one of two sets in
  `LANDMARK_SETS` in `reg_model.py`: `forebrain` (cortex, hippocampus,
  striatum, ventricles, tracts, amygdala, ...) or `brainstem` (cerebellum,
  4th ventricle, peduncles, PB, LC, ...). The set is chosen from where the
  region sits in the Allen hierarchy; override with `--landmarks`, or add a
  set for other levels.
- `python reg_model.py` and `python orient_common.py` run self-tests of the
  landmark model and the orientation algebra.

## References

- Allen CCFv3: Wang, Q. et al. *Cell* 181, 936–953 (2020).
- BrainGlobe Atlas API: Claudi, F. et al. *J. Open Source Softw.* 5, 2668 (2020).
- napari: napari contributors, doi:10.5281/zenodo.3555620.
- Point-pair landmark model: Bogovic, J. A. et al. BigWarp, *IEEE ISBI* (2016).
- Bregma convention: AP_histology (github.com/petersaj/AP_histology); Shamash, P. et al. SHARP-Track, *bioRxiv* 447995 (2018).

## License

MIT
