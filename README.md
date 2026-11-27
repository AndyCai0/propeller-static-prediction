# Predicting static thrust and torque of small UAV propellers without specialist equipment

Code for the AERO2711 research project at the University of Sydney (Semester 2, 2026).

- Student: Andy Cai
- Supervisor: Dr Zihao Wang

The project predicts the static thrust coefficient C_T and torque coefficient C_Q of
off-the-shelf small propellers, for which manufacturers usually publish only diameter and pitch.
It has two parts.

- **Part A, public product information.** A language model reads public product pages and
  extracts attributes such as the product line. A ridge regression then predicts C_T and C_Q
  from diameter, pitch and these attributes.
- **Part B, phone-measured geometry.** An iPhone films the propeller on an iPad that displays a
  marker board. The marker board gives the camera pose in every frame, the blade outlines carve
  out the blade shape, and the result is the chord and blade angle along the radius. A blade
  element momentum (BEMT) model with a small set of calibrated airfoil parameters turns that
  geometry into C_T and C_Q.

The methods and results are described in the project report. This repository holds the code
behind them.

## Layout

The folders keep the paths of the original working repository, because the scripts find each
other and the datasets by relative path.

| Path | Contents |
|---|---|
| `app/PropScan/` | iPhone capture app, iPad marker board, Mac receiver (Swift), and the Python reconstruction pipeline in `pipeline/` |
| `notes/workflow_lab/2026-09-21_bemt/` | First BEMT solver, run on APC published geometry |
| `notes/workflow_lab/2026-09-24_bemt_v2/` | Current BEMT solver (`bemt_v2.py`), calibration (`calibrate.py`), tip loss, Reynolds-number and thickness studies, checks against the ENOLA database |
| `notes/workflow_lab/2026-08-23_G18_apc_geometry_solidity/` | Reader for APC geometry files (`g18lib.py`), used by the BEMT scripts |
| `notes/workflow_lab/2026-10-13_geom_tiers/` | How the BEMT error changes with the level of geometry detail |
| `notes/workflow_lab/2026-10-25_stepwise_table/` | BEMT error as corrections are added one by one, 76 APC propellers |
| `notes/workflow_lab/2026-10-25_polar_grouping/` | Calibrating airfoil parameters per series, per brand, or pooled |
| `notes/workflow_lab/2026-10-25_apc_params_on_uiuc/` | APC-calibrated parameters applied to propellers of other brands |
| `notes/workflow_lab/2026-10-25_nb_geom_bemt/` | Phone-measured geometry accuracy and the BEMT results that follow from it |
| `notes/workflow_lab/2026-10-25_error_budget/` | How geometry and airfoil errors carry through to C_T and C_Q |
| `notes/workflow_lab/2026-10-25_synth_twist/`, `2026-10-25_twist_figure/` | Reconstruction of synthetic images with known geometry; data for the blade-angle figures |
| `notes/workflow_lab/2026-11-19_section_compare/`, `2026-11-19_bblade_offset/` | Measured cross-sections against the reference; the height difference between the two blades |
| `notes/workflow_lab/2026-11-20_board_gate_v1/` | Frame acceptance rule shared by the phone app and the pipeline |
| `notes/workflow_lab/2026-11-20_concave_bemt_sens/`, `2026-11-20_naca_fit/`, `2026-11-19_concave_methods_survey/` | Effect of concave-side error on BEMT; fitting NACA four-digit sections; survey of concave-side measurement methods |
| `notes/workflow_lab/2026-09-13_iphone_geometry_validation/`, `2026-09-21_propscan_image_depth/` | Feature list and design notes for PropScan |
| `notes/workflow_lab/2026-09-09_category_photo_prediction/`, `2026-09-09_focused24_analysis/`, `2026-10-25_subA_group_holdout/` | Part A regression experiments, including leave-one-product-line-out and leave-one-brand-out tests |
| `notes/workflow_lab/2026-10-25_ch4_summary/`, `2026-10-25_ch5_summary/` | Scripts that collect the numbers quoted in the report's results chapters |
| `notes/datasets/` | Empty. See `notes/datasets/README.md` for what to download |

Most folders contain a `REPORT.md` or `README.md` that states what was done, the result and the
limits. Result files (`*.json`, `tables.md`, per-propeller `props_*.csv`) are kept next to the
scripts that produced them.

## What is not included

- **Third-party datasets.** The UIUC Propeller Database, the APC geometry and performance
  files and the ENOLA database are not redistributed here. `notes/datasets/README.md` lists the
  sources and the folder each one is expected in. Tables that copy the measured values point by
  point were left out for the same reason, so a few scripts that read those intermediate tables
  need the upstream script to be run first.
- **Capture sessions.** The iPhone video frames and depth records are large and are not
  included. Paths such as `/Volumes/研究/PropScan/sessions/...` in scripts and result files refer
  to them.
- **Part A inputs.** The archived product pages, the extracted attribute table and the merged
  measured-performance table are not included. The Part A folders hold the code, protocols,
  reports and summary metrics only.
- **OpenCV for the Swift targets.** Build it with `app/PropScan/tools/build_opencv.sh`.
- Run logs and internal working records.

## Running

Run scripts from the repository root.

- Analysis scripts: Python 3 with `numpy<2`, `scipy` and `matplotlib`. The BEMT scripts call
  `numpy.trapz`, which NumPy 2 removed.
- The BEMT scripts read `notes/workflow_lab/2026-09-21_bemt/apc_rows.csv`, a table of the 76 APC
  propellers with their UIUC static measurements. It is not stored here. Once the datasets are in
  place, `python3 notes/workflow_lab/2026-09-21_bemt/run_apc.py` writes it.
- Reconstruction pipeline: see `app/PropScan/pipeline/requirements.txt` (Python 3.9, Open3D 0.18,
  OpenCV with the contrib modules). `python3 app/PropScan/pipeline/selftest.py` reconstructs a
  synthetic propeller in about four minutes. It ends with `SELFTEST FAIL` because its strict
  per-station limits are not met near the root and the tip; the medians it prints are the ones
  documented in `app/PropScan/README.md` section 4.5.
- Apps: generate the Xcode project from `app/PropScan/project.yml` with XcodeGen and set your
  own development team. `app/PropScan/README.md` describes the targets and the capture
  procedure. The build commands there are written as `xcodebuild-local`, a local wrapper around
  `xcodebuild`; plain `xcodebuild` with a matching `-destination` works as well.

This is research code written for one project and kept as it was when the report was submitted.
It is not a maintained package. Documentation and code comments are mostly in Chinese.

## Licence

The code in this repository is released under the GNU General Public License v3.0, see
`LICENSE`. The datasets it reads belong to their authors and are subject to their own terms.
