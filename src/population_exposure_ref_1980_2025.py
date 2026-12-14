#!/usr/bin/env python
"""
Population exposure pipeline for ERA5 heatwave events.

Computes per-event human exposure metrics by combining labeled heatwave
regions (from label_events_floor.py) with GHS-POP population rasters.

Run as:
    python population_exposure_ref_1980_2025.py <dataset> <percentile>

Example (paper catalogue):
    python population_exposure_ref_1980_2025.py era5_lr_floor90 p95

Output metrics (appended to existing parquet/netcdf or saved separately):
    peak_exposed_pop   : max single-day footprint population            [persons]
    mean_exposed_pop   : mean daily exposed population                  [persons]
    total_person_days  : sum of daily exposed population over duration  [person-days]
"""

import os
import sys
import time
import numpy as np
import xarray as xr
import pandas as pd

# =====================================================
# CONFIGURATION
# =====================================================

# Population snapshot years available in GHS-POP
POP_YEARS = [1980, 1985, 1990, 1995, 2000, 2005, 2010, 2015, 2020, 2025]

# Pre-regridded population files
from config import POP_DIR_1DEG, POP_DIR_025DEG, LABEL_BASE

POP_DIRS = {
    "1deg":   POP_DIR_1DEG,
    "025deg": POP_DIR_025DEG,
}


# Each config has TWO footprint sources: the majority-filter one
# (labeled_file / hw_chars_file*) and the flood-fill one
# (labeled_file_floodfill / hw_chars_file_floodfill*) -- run_exposure() is
# called once per footprint type in main(), producing separate output
# files. Flood-fill footprints are grown from the raw exceedance field
# (see label_events_floor.py step 4), so exposure numbers from it will generally
# differ from the majority-filter ones.
CONFIGS = {}

# ---- ERA5, 1 deg, absolute-floor catalogue (label_events_floor.py), kernel 333 ----
for _fl in ("era5_lr_floor90",):
    for _pct in ("p95",):
        _tag = f"{_fl}_{_pct}"
        _dir = f"{LABEL_BASE}/{_tag}_333"
        CONFIGS[(_fl, _pct)] = dict(
            labeled_file  = f"{_dir}/{_tag}_labeled.nc",
            hw_chars_file = f"{_dir}/{_tag}_hw_characteristics.parquet",
            hw_chars_file_warm_season = f"{_dir}/{_tag}_hw_characteristics_warm_season.parquet",
            labeled_file_floodfill  = f"{_dir}/{_tag}_floodfill_labeled.nc",
            hw_chars_file_floodfill = f"{_dir}/{_tag}_floodfill_hw_characteristics.parquet",
            hw_chars_file_floodfill_warm_season = f"{_dir}/{_tag}_floodfill_hw_characteristics_warm_season.parquet",
            output_dir    = _dir,
            resolution    = "1deg",
        )

# =====================================================
# HELPERS
# =====================================================

def get_pop_year(year):
    """Snap a calendar year to the nearest GHS-POP snapshot year."""
    return min(POP_YEARS, key=lambda y: abs(y - year))


def load_population(resolution, pop_year):
    """
    Load a pre-regridded GHS-POP snapshot from disk.

    Parameters
    ----------
    resolution : str   '1deg' or '025deg'
    pop_year   : int   GHS-POP snapshot year

    Returns
    -------
    np.ndarray  shape (nlat, nlon)
    """
    path = os.path.join(
        POP_DIRS[resolution],
        f"pop_{pop_year}_{resolution}.nc"
    )
    print(f"  [pop] Loading {path}")
    ds = xr.open_dataset(path)
    varname = next(v for v in ds.data_vars)
    return ds[varname].values.astype(np.float32)


# =====================================================
# STEP 1 — COMPUTE EXPOSURE
# =====================================================

def run_exposure(labeled_file, hw_chars_file, hw_chars_file_warm_season,
                 output_dir, resolution, output_tag, footprint_label):
    """
    For each heatwave event in the labeled file, compute population
    exposure metrics and save as parquet + NetCDF.

    Parameterized over labeled_file/hw_chars_file*/output_tag (rather than
    pulling these from a single cfg dict) so this can be called once per
    footprint type -- majority-filter and flood-fill -- from main(),
    producing separate output files for each rather than only ever
    computing one.

    footprint_label : just for logging, e.g. "majority-filter" / "flood-fill"

    Metrics
    -------
    peak_exposed_pop  : largest single-day footprint population
    mean_exposed_pop  : average daily exposed population
    total_person_days : sum of (daily exposed population) over all days
    """
    os.makedirs(output_dir, exist_ok=True)
    pq_out = os.path.join(output_dir, f"{output_tag}_population_exposure.parquet")
    nc_out = os.path.join(output_dir, f"{output_tag}_population_exposure.nc")
    pq_out_warm = os.path.join(output_dir, f"{output_tag}_population_exposure_warm_season.parquet")
    nc_out_warm = os.path.join(output_dir, f"{output_tag}_population_exposure_warm_season.nc")

    if os.path.exists(pq_out):
        print(f"[exposure][{footprint_label}] Already exists, skipping: {pq_out}")
        return

    if not os.path.exists(labeled_file):
        print(f"[exposure][{footprint_label}] Labeled file not found, skipping: {labeled_file}")
        return

    # ---- load labeled heatwave regions ----
    print(f"[exposure][{footprint_label}] Loading labeled file: {labeled_file}")
    ds_lab     = xr.open_dataset(labeled_file)
    labeled    = ds_lab["hw_regions"].transpose("time", "lat", "lon")
    ntime, nlat, nlon = labeled.shape

    # ---- identify unique events ----
    print(f"[exposure][{footprint_label}] Scanning unique labels...")
    labeled_np    = labeled.values   # (ntime, nlat, nlon)
    unique_labels = np.unique(labeled_np)
    unique_labels = unique_labels[unique_labels > 0]
    n_events      = len(unique_labels)
    label_to_pos  = {lab: i for i, lab in enumerate(unique_labels)}
    print(f"[exposure][{footprint_label}] {n_events} events found")

    # ---- pre-load all needed population grids ----
    years_in_data     = np.array([int(str(labeled.time[t].values)[:4]) for t in range(ntime)])
    snap_years_needed = sorted({get_pop_year(y) for y in years_in_data})

    print(f"[exposure][{footprint_label}] Pre-loading population grids for: {snap_years_needed}")
    pop_grids = {yr: load_population(resolution, yr) for yr in snap_years_needed}

    # ---- time loop: accumulate exposure ----
    peak_pop = np.zeros(n_events, dtype=np.float64)
    sum_pop  = np.zeros(n_events, dtype=np.float64)
    duration = np.zeros(n_events, dtype=np.int32)

    print(f"[exposure][{footprint_label}] Computing per-event exposure (time loop)...")
    t0 = time.time()

    for t in range(ntime):
        lab_slice  = labeled_np[t]
        valid_mask = lab_slice > 0
        if not valid_mask.any():
            continue

        pop_year = get_pop_year(int(years_in_data[t]))
        pop_2d   = pop_grids[pop_year]

        lab_vals = lab_slice[valid_mask]
        pop_vals = pop_2d[valid_mask]

        ord_t              = np.argsort(lab_vals, kind="stable")
        labs_t             = lab_vals[ord_t]
        pops_t             = pop_vals[ord_t]
        uniq_t, idx_t      = np.unique(labs_t, return_index=True)
        pop_sums_t         = np.add.reduceat(pops_t, idx_t)

        pos_t             = np.array([label_to_pos[l] for l in uniq_t])
        sum_pop[pos_t]   += pop_sums_t
        peak_pop[pos_t]   = np.maximum(peak_pop[pos_t], pop_sums_t)
        duration[pos_t]  += 1

        if (t + 1) % 500 == 0:
            print(f"  [{footprint_label}] t={t+1}/{ntime}  ({time.time()-t0:.0f}s elapsed)")

    mean_pop = np.where(duration > 0, sum_pop / duration, 0.0)
    print(f"[exposure][{footprint_label}] Time loop done in {time.time()-t0:.1f}s")

    # ---- build DataFrame ----
    df = pd.DataFrame({
        "peak_exposed_pop":  peak_pop,
        "mean_exposed_pop":  mean_pop,
        "total_person_days": sum_pop,
    }, index=unique_labels)
    df.index.name = "label"

    # ---- merge with existing characteristics ----
    if os.path.exists(hw_chars_file):
        print(f"[exposure][{footprint_label}] Merging with existing characteristics: {hw_chars_file}")
        df_chars  = pd.read_parquet(hw_chars_file)
        df_merged = df_chars.join(df, how="left")
        merged_out = os.path.join(output_dir, f"{output_tag}_hw_characteristics_with_pop.parquet")
        df_merged.to_parquet(merged_out)
        print(f"[exposure][{footprint_label}] Merged file saved: {merged_out}")
    else:
        print(f"[exposure][{footprint_label}] Characteristics file not found, "
             f"skipping merge: {hw_chars_file}")

    # ---- save exposure-only files ----
    df.to_parquet(pq_out)
    xr.Dataset.from_dataframe(df).to_netcdf(nc_out)
    print(f"[exposure][{footprint_label}] Saved: {pq_out}")
    print(f"[exposure][{footprint_label}] Saved: {nc_out}")

    if os.path.exists(hw_chars_file_warm_season):
        print(f"[exposure][{footprint_label}] Merging with existing characteristics: "
             f"{hw_chars_file_warm_season}")
        df_chars_warm  = pd.read_parquet(hw_chars_file_warm_season)
        df_merged = df_chars_warm.join(df, how="left")
        merged_out = os.path.join(output_dir,
                                  f"{output_tag}_hw_characteristics_warm_season_with_pop.parquet")
        df_merged.to_parquet(merged_out)
        print(f"[exposure][{footprint_label}] Merged file saved: {merged_out}")
    else:
        print(f"[exposure][{footprint_label}] Warm-season characteristics file not found, "
             f"skipping merge: {hw_chars_file_warm_season}")

    df.to_parquet(pq_out_warm)
    xr.Dataset.from_dataframe(df).to_netcdf(nc_out_warm)
    print(f"[exposure][{footprint_label}] Saved: {pq_out_warm}")
    print(f"[exposure][{footprint_label}] Saved: {nc_out_warm}")




# =====================================================
# ENTRY POINT
# =====================================================

def main():
    if len(sys.argv) != 3:
        print("Usage: python population_exposure_ref_1980_2025.py <dataset> <percentile>")
        print(f"  available: {list(CONFIGS.keys())}")
        sys.exit(1)

    dataset_name = sys.argv[1].lower()
    percentile   = sys.argv[2].lower()

    key = (dataset_name, percentile)
    if key not in CONFIGS:
        print(f"Unknown combination {key}. Available: {list(CONFIGS.keys())}")
        sys.exit(1)

    cfg = CONFIGS[key]
    os.makedirs(cfg["output_dir"], exist_ok=True)

    t_total = time.time()
    print(f"\n{'='*60}")
    print(f" Population Exposure: {dataset_name}  {percentile}")
    print(f"{'='*60}\n")

    tag = f"{dataset_name}_{percentile}"

    # Majority-filter footprint
    run_exposure(
        labeled_file=cfg["labeled_file"],
        hw_chars_file=cfg["hw_chars_file"],
        hw_chars_file_warm_season=cfg["hw_chars_file_warm_season"],
        output_dir=cfg["output_dir"], resolution=cfg["resolution"],
        output_tag=tag, footprint_label="majority-filter",
    )

    # Flood-fill footprint -- separate output files (output_tag has
    # "_floodfill" appended), same population grids/time loop logic,
    # different input labeled/characteristics files.
    run_exposure(
        labeled_file=cfg["labeled_file_floodfill"],
        hw_chars_file=cfg["hw_chars_file_floodfill"],
        hw_chars_file_warm_season=cfg["hw_chars_file_floodfill_warm_season"],
        output_dir=cfg["output_dir"], resolution=cfg["resolution"],
        output_tag=f"{tag}_floodfill", footprint_label="flood-fill",
    )

    print(f"\nTotal time: {time.time()-t_total:.1f}s")


if __name__ == "__main__":
    main()