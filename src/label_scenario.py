#!/usr/bin/env python
"""
label_scenario.py
─────────────────
Runs ONE detection scenario of the sensitivity study with the functions of your
detection script (label_events_floor.py), without modifying that script.

What it changes relative to `python label_events_floor.py era5_lr_floor<F> <doy> <kernel>`:
  * majority-filter fraction      -> sets label_events_floor.MAJORITY_THRESHOLD at run time
                                     (module constant, read when the filter runs)
  * restoration (dilation) steps  -> cfg["floodfill_dilation_steps_space"/"_time"]
                                     (the same number of cells and days)
  * output folder                 -> --out-dir (so ..._m50 / ..._d1 folders never collide
                                     with the paper run)
  * minimum duration              -> NOT applied. The all-year catalogues
                                     (*_hw_characteristics.parquet) stay unfiltered; the
                                     summary / notebook apply "none / 3 d / 5 d" afterwards,
                                     on the duration_days of the MAJORITY catalogue as the
                                     pipeline does. The *_warm_season.parquet files are
                                     therefore NOT written here.
  * characteristics steps         -> skipped when their parquet already exists (resume)

Re-use (--reuse-from DIR, used for the restoration scenarios, which share detection with
their parent run): symlinks <tag>_majority.nc and <tag>_labeled.nc and copies
<tag>_hw_characteristics.parquet from DIR, then only the flood-fill steps run.

Safety: refuses to run the paper baseline (floor 90, p95, 3x3x3, 60 %, 2 steps) and refuses
non-floor datasets; all existing label_events skip/stale checks stay active.

Usage
  python label_scenario.py --floor 90 --doy p95 --kernel 3,5,5 --majority 0.5 \
         --out-dir <LABEL_BASE>/era5_lr_floor90_p95_355_m50
  python label_scenario.py --floor 90 --doy p95 --kernel 3,3,3 --dilation 1 \
         --out-dir <LABEL_BASE>/era5_lr_floor90_p95_333_d1 \
         --reuse-from <LABEL_BASE>/era5_lr_floor90_p95_333
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

PAPER_BASELINE = dict(floor=90, doy="p95", kernel=(3, 3, 3), majority=0.6, dilation=2)
CONTINENTS_URL = "https://pubs.usgs.gov/of/2006/1187/basemaps/continents/continents.zip"


def _parse_kernel(s):
    parts = [int(x) for x in s.split(",")]
    if len(parts) != 3:
        raise SystemExit(f"--kernel must be 3 comma-separated integers, got '{s}'")
    return tuple(parts)


def _valid_parquet(path):
    try:
        import pandas as pd
        pd.read_parquet(path)
        return True
    except Exception:                                     # noqa: BLE001
        return False


def save_continent_lookup(lm, out_dir):
    """continent code -> name (the notebook needs it; written once per folder)."""
    dst = Path(out_dir) / "continent_lookup.json"
    if dst.exists():
        return
    try:
        cont_file = lm.pooch.retrieve(CONTINENTS_URL, None)
        gdf = lm.gpd.read_file("zip://" + cont_file)
        regions = lm.regionmask.from_geopandas(gdf, names="CONTINENT", name="continent")
        dst.write_text(json.dumps({str(int(n)): str(nm) for n, nm in zip(regions.numbers, regions.names)}))
        print(f"[scenario] continent lookup -> {dst}")
    except Exception as e:                                # noqa: BLE001
        print(f"[scenario] WARNING: could not save continent lookup ({e}); the notebook "
              f"will try to fetch it itself.")


def run(a, lm=None):
    kernel = _parse_kernel(a.kernel) if isinstance(a.kernel, str) else tuple(a.kernel)
    out_dir = str(Path(a.out_dir))
    dataset = f"era5_lr_floor{a.floor}"
    doy = a.doy

    cur = dict(floor=a.floor, doy=doy, kernel=kernel, majority=a.majority, dilation=a.dilation)
    if cur == PAPER_BASELINE or os.path.basename(out_dir.rstrip("/")) == "era5_lr_floor90_p95_333":
        raise SystemExit("Refusing to (re)run the paper baseline (floor 90, p95, 3x3x3, 60 %, 2 steps).")
    if not (0.0 < a.majority <= 1.0):
        raise SystemExit("--majority must be in (0, 1]")
    if a.dilation < 0:
        raise SystemExit("--dilation must be >= 0")

    if lm is None:
        sys.path.insert(0, a.code_dir)
        lm = importlib.import_module(a.label_module)
    for need in ("CONFIGS", "MAJORITY_THRESHOLD", "run_majority_filter", "run_labeling",
                 "run_characteristics", "run_floodfill_labeling", "run_add_occurrence_columns"):
        if not hasattr(lm, need):
            raise SystemExit(f"module '{a.label_module}' has no '{need}' -- is this your current "
                             f"floor-version of label_events_floor.py?")

    import inspect
    if "floodfill_dilation_steps_space" not in inspect.getsource(lm.run_floodfill_labeling):
        raise SystemExit(f"module '{a.label_module}': run_floodfill_labeling does not read "
                         f"cfg['floodfill_dilation_steps_space'] -- an older version, so --dilation would be "
                         f"silently ignored. Use your newest script.")
    key = (dataset, doy)
    if key not in lm.CONFIGS:
        raise SystemExit(f"{key} not in CONFIGS (FLOOR_PCTS = {getattr(lm, 'FLOOR_PCTS', '?')})")
    cfg = dict(lm.CONFIGS[key])
    if "_floor" not in dataset or "floor" not in os.path.basename(cfg["exceedance_file"]):
        raise SystemExit(f"exceedance file does not look floored: {cfg['exceedance_file']}")
    for k in ("exceedance_file", "floodfill_exceedance_file"):
        if cfg.get(k) and not os.path.exists(cfg[k]):
            raise SystemExit(f"{k} not found: {cfg[k]}\nBuild it first (step 'exceed').")

    cfg["kernel"] = kernel
    cfg["output_dir"] = out_dir
    cfg["floodfill_dilation_steps_space"] = int(a.dilation)
    cfg["floodfill_dilation_steps_time"] = int(a.dilation)
    cfg["min_duration_days"] = None          # applied afterwards (see docstring)
    cfg["max_duration_days"] = None

    print("=" * 70)
    print(f"  Scenario run: {dataset} {doy}")
    print(f"  kernel {kernel} | majority {a.majority:.2f} | restoration {a.dilation} cells / days")
    print(f"  exceedance (detection) : {cfg['exceedance_file']}")
    print(f"  exceedance (restoration): {cfg.get('floodfill_exceedance_file', cfg['exceedance_file'])}")
    print(f"  output dir             : {out_dir}")
    print("=" * 70)
    if a.dry_run:
        print("[dry-run] nothing executed")
        return out_dir

    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    tag = f"{dataset}_{doy}"

    # the majority fraction is a module-level constant read inside run_majority_filter
    lm.MAJORITY_THRESHOLD = float(a.majority)
    print(f"[scenario] label_events_floor.MAJORITY_THRESHOLD = {lm.MAJORITY_THRESHOLD}")

    # ---- optional re-use of the parent's detection ------------------------------
    if a.reuse_from:
        src, dst = Path(a.reuse_from), Path(out_dir)
        for nm in (f"{tag}_majority.nc", f"{tag}_labeled.nc"):
            s, d = src / nm, dst / nm
            if not s.exists():
                raise SystemExit(f"cannot re-use: {s} missing (was it cleaned up?)")
            if not (d.exists() or d.is_symlink()):
                os.symlink(s.resolve(), d)
                print(f"[scenario] symlink {d.name} -> {s}")
        pq_name = f"{tag}_hw_characteristics.parquet"
        if not (dst / pq_name).exists():
            shutil.copy2(src / pq_name, dst / pq_name)
            print(f"[scenario] copied {pq_name}")

    # ---- steps (same order as label_events_floor._run_one, floor mode) -----------------
    majority_file = lm.run_majority_filter(cfg, dataset, doy)
    labeled_file = lm.run_labeling(cfg, majority_file, dataset, doy)

    chars_pq = os.path.join(out_dir, f"{tag}_hw_characteristics.parquet")
    if os.path.exists(chars_pq) and _valid_parquet(chars_pq):
        print(f"[scenario] characteristics exist, skipping: {chars_pq}")
    else:
        chars_pq = lm.run_characteristics(cfg, labeled_file, dataset, doy)

    ff_labeled = lm.run_floodfill_labeling(cfg, labeled_file, chars_pq, dataset, doy)

    ff_pq = os.path.join(out_dir, f"{tag}_floodfill_hw_characteristics.parquet")
    if os.path.exists(ff_pq) and _valid_parquet(ff_pq):
        print(f"[scenario] flood-fill characteristics exist, skipping: {ff_pq}")
    else:
        lm.run_characteristics(cfg, ff_labeled, dataset, doy, suffix="_floodfill")

    lm.run_add_occurrence_columns(cfg, dataset, doy, suffix="")
    lm.run_add_occurrence_columns(cfg, dataset, doy, suffix="_floodfill")

    save_continent_lookup(lm, out_dir)
    meta = dict(scenario_dir=os.path.basename(out_dir), floor_pct=a.floor, doy=doy,
                kernel=list(kernel), majority=a.majority, dilation=a.dilation,
                reused_from=a.reuse_from, label_module=getattr(lm, "__file__", a.label_module),
                created=dt.datetime.now(dt.timezone.utc).isoformat(),
                note="minimum duration NOT applied in this folder (unfiltered catalogues)")
    (Path(out_dir) / "scenario_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[scenario] done in {time.time() - t0:.0f}s -> {out_dir}")
    return out_dir


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--floor", type=int, required=True, help="floor percentile (80, 85, 90, 95, ...)")
    ap.add_argument("--doy", required=True, choices=("p90", "p95"))
    ap.add_argument("--kernel", required=True, help="time,lat,lon e.g. 3,3,3")
    ap.add_argument("--majority", type=float, default=0.6, help="majority-filter fraction (default 0.6)")
    ap.add_argument("--dilation", type=int, default=2,
                    help="restoration steps in cells AND days (default 2)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--reuse-from", default=None,
                    help="folder of a run with identical detection (floor/doy/kernel/majority)")
    ap.add_argument("--label-module", default="label_events_floor")
    ap.add_argument("--code-dir", default=os.path.dirname(os.path.abspath(__file__)),
                    help="folder containing the label-module (default: this folder)")
    ap.add_argument("--dry-run", action="store_true")
    return ap


def main(argv=None):
    run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
