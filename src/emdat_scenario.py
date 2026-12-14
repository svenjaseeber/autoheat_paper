#!/usr/bin/env python
"""
emdat_scenario.py
─────────────────
EM-DAT validation of ONE sensitivity scenario, using the functions of your own
validate_emdat_floor.py (imported, not modified, not copied).

Why a wrapper instead of calling validate_emdat_floor.py directly
  * your validator validates TWO catalogues per run (all-year and *_warm_season.parquet).
    Scenario folders have no warm-season catalogue on purpose: the minimum duration is applied
    afterwards (summaries / notebook), from `matched_orig_labels` of the ALL-YEAR validation.
    This wrapper therefore runs only the all-year catalogue and writes the same CSV the validator
    would write: <folder>/emdat_validation_<dataset>_<pct>_floodfill_all_year.csv
  * your validator derives the folder as <code-dir>/files/label_events/era5/lr/<dataset>_<pct>_<kernel>
    and its --input-dir regex rejects suffixed names (..._333_m50). Here the folder is passed directly.

What is reused unchanged from validate_emdat_floor.py: load_labeled, load_anom, build_grid_gdf,
validate_catalogue (EM-DAT geometry loading, overlap test, resume logic, checkpointing, CSV format).

Usage (normally called by sensitivity_scenarios.py)
  python emdat_scenario.py --validator <code>/validate_emdat_floor.py \
      --input-dir <SENS_DIR>/label_events/era5_lr_floor90_p95_333_m50 \
      --dataset era5_lr_floor90 --percentile p95 --kernel 333_m50 \
      --emdat-xlsx <code>/emdat_heatwaves_2000_2025.xlsx --resume
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path


def load_validator(path: str):
    spec = importlib.util.spec_from_file_location("emdat_validator", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["emdat_validator"] = mod
    spec.loader.exec_module(mod)
    for need in ("validate_catalogue", "load_labeled", "load_anom", "build_grid_gdf",
                 "DEFAULT_ANOM_NC", "DEFAULT_PATH_SAVE", "YANN_AVAILABLE"):
        if not hasattr(mod, need):
            raise SystemExit(f"{path} has no '{need}' -- is this a version of validate_emdat_floor.py "
                             f"this wrapper does not know?")
    return mod


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--validator", required=True, help="path of validate_emdat_floor.py")
    ap.add_argument("--input-dir", required=True, type=Path, help="scenario folder (read and written)")
    ap.add_argument("--dataset", required=True, help="e.g. era5_lr_floor90")
    ap.add_argument("--percentile", required=True, help="p90 | p95")
    ap.add_argument("--kernel", required=True, help="folder suffix, only recorded in the CSV (e.g. 333_m50)")
    ap.add_argument("--emdat-xlsx", required=True)
    ap.add_argument("--anom-nc", default=None, help="default: the validator's DEFAULT_ANOM_NC")
    ap.add_argument("--path-save", default=None, help="default: the validator's DEFAULT_PATH_SAVE")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args(argv)

    V = load_validator(a.validator)
    if not V.YANN_AVAILABLE:
        raise SystemExit("functions_Yann could not be imported (server-only module). Without it every EM-DAT "
                         "event would be written as 'not evaluated'; refusing to produce such a file.")
    import pandas as pd

    tag = f"{a.dataset}_{a.percentile}"
    d = a.input_dir
    paths = dict(input_dir=d, tag=tag, is_floor=True,
                 ff_labeled_nc=d / f"{tag}_floodfill_labeled.nc",
                 all_year_pq=d / f"{tag}_floodfill_hw_characteristics.parquet",
                 anom_nc=Path(a.anom_nc or V.DEFAULT_ANOM_NC),
                 emdat_xlsx=a.emdat_xlsx, path_save=a.path_save or V.DEFAULT_PATH_SAVE,
                 all_year_csv=d / f"emdat_validation_{tag}_floodfill_all_year.csv",
                 dataset=a.dataset, percentile=a.percentile, kernel=a.kernel)
    for k in ("ff_labeled_nc", "all_year_pq"):
        if not paths[k].exists():
            raise SystemExit(f"required input missing: {paths[k]}")

    print("=" * 70)
    print(f"  EM-DAT validation (all-year catalogue only): {tag}   [{a.kernel}]")
    print(f"  Folder : {d}")
    print("=" * 70)
    print(f"Loading EM-DAT from {a.emdat_xlsx}...")
    emdat = pd.read_excel(a.emdat_xlsx)
    if "DisNo." not in emdat.columns:
        raise SystemExit(f"Expected 'DisNo.' column; got: {list(emdat.columns)}")
    print(f"  {len(emdat):,} events")

    labeled_da, lat, lon, labeled_times = V.load_labeled(str(paths["ff_labeled_nc"]))
    anom_da = V.load_anom(str(paths["anom_nc"]))
    grid_gdf = V.build_grid_gdf(lat, lon)

    V.validate_catalogue("all_year", paths["all_year_pq"], paths["all_year_csv"], emdat, labeled_da,
                         labeled_times, anom_da, grid_gdf, paths, resume=a.resume)


if __name__ == "__main__":
    main()
