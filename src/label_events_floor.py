#!/usr/bin/env python
"""
label_events_floor.py
Heatwave detection and characterisation (ERA5, 1 deg, absolute-floor event definition).

Usage:
    python label_events_floor.py <dataset> <percentile> [kernel]

    dataset    : era5_lr_floor<P>, P in 75 | 80 | 85 | 90 | 95   (paper: era5_lr_floor90)
    percentile : p90 | p95                                       (paper: p95)
    kernel     : optional, comma-separated (t,lat,lon), e.g. 3,5,5
                 overrides the config default; output goes to
                 <LABEL_BASE>/<dataset>_<percentile>_<kernel>  (LABEL_BASE: see config.py)

Steps
-----
  1. Majority filter      → *_majority.nc
  2. Labeling             → *_labeled.nc                 (majority-filtered footprint)
  3. Characteristics      → *_hw_characteristics.parquet/.nc
  4. Flood-fill label     → *_floodfill_labeled.nc       (majority core + N-step conditional
                             dilation inside the raw exceedance; N=FLOOD_DILATION_STEPS_SPACE
                             / _TIME, default 2 each. File name kept for downstream paths.)
  5. FF Characteristics   → *_floodfill_hw_characteristics.parquet/.nc
  6. Split multi-season   → updates *_hw_characteristics.parquet /
                             *_floodfill_hw_characteristics.parquet IN PLACE,
                           adding orig_label/occurrence/n_occurrences columns.
                           An event whose date range genuinely spans more than
                           one DISTINCT warm-season instance (e.g. touches both
                           "DJF 2023-24" and "DJF 2024-25" -- not merely
                           crossing Dec 31 within ONE season) is split into one
                           occurrence row per instance, each independently
                           RECOMPUTED from just that occurrence's own portion
                           of the voxels (never inherited from the full event,
                           to avoid double-counting the same heat_volume/
                           intensity across rows). The overwhelming majority of
                           events are single-instance and pass through
                           unchanged except for gaining the new columns.
  7. Warm-season filter   → *_hw_characteristics_warm_season.parquet
                             *_floodfill_hw_characteristics_warm_season.parquet
                           Folded in from what was previously a separate,
                           manually-run script (filter_warm_season.py). Filters
                           step 6's (now split-aware) output to warm-season-only
                           events -- each occurrence row is evaluated against
                           its OWN date range independently. The ALL-YEAR files
                           are left untouched, so both catalogues coexist.

ABSOLUTE-FLOOR MODE (replaces the warmest-3-months rule)
--------------------------------------------------------
Datasets named era5_lr_floor<P> (e.g. era5_lr_floor90) read an exceedance
file in which every cell-day must exceed BOTH its calendar-day percentile
AND an absolute floor (the P-th percentile of all-days daily-mean T at that
cell); build it first with make_floored_exceedance.py. Winter warm spells are
then removed at the voxel level, so:
  * steps 1-5 are unchanged (they simply read the floored exceedance file);
  * step 6 does NOT split events by warm-season instance (that logic would
    re-impose the 3-month window); it only adds orig_label/occurrence/
    n_occurrences columns (=label/0/1) so downstream code sees the same schema;
  * step 7 does NOT filter by month. It writes the *_warm_season.parquet files
    unchanged (plus a 'season_rule' column) purely so downstream paths keep
    working -- NOTE these files are then NOT warm-season-limited. An optional
    max-duration guard can be set via cfg["max_duration_days"] (default None;
    the number of events longer than WARM_SEASON_MAX_DURATION is printed).
  * step 7 also applies the MINIMUM-duration filter (cfg["min_duration_days"],
    default 3, formerly MIN_DURATION in temporal_pooling_model_nonstationary.py)
    to the *_warm_season.parquet files. It is evaluated on the MAJORITY
    catalogue's duration_days, as in the original, and the same events are
    kept in the flood-fill catalogue. The un-suffixed all-year
    *_hw_characteristics.parquet files stay unfiltered.

Examples:
    python label_events_floor.py era5_lr_floor90 p95          # paper catalogue
    python label_events_floor.py era5_lr_floor90 p95 3,5,5    # other majority-filter kernel
"""

import os
import sys
import time
import copy
import numpy as np
import xarray as xr
import pandas as pd
import netCDF4 as nc4
import regionmask
import geopandas as gpd
import pooch
from scipy.ndimage import uniform_filter, label, generate_binary_structure, binary_dilation

# =====================================================
# CONSTANTS
# =====================================================

MAJORITY_THRESHOLD = 0.6
BLOCK_SIZE         = 128
CONNECTIVITY_26    = generate_binary_structure(rank=3, connectivity=3)
R_EARTH            = 6371.0  # km
# "Flood fill" (step 4) = N-step conditional dilation of the majority-filter object inside the
# raw exceedance. One step = one 26-neighbourhood (3x3x3) dilation, i.e. the object can grow by
# at most N grid cells / N days (chessboard distance), and only through raw-exceedance cells.
FLOOD_DILATION_STEPS_SPACE = 2   # max growth in lat/lon (grid cells; periodic in lon)
FLOOD_DILATION_STEPS_TIME  = 2   # max growth in time (days) before tidx_start / after tidx_end

# =====================================================
# DATASET / PERCENTILE CONFIGURATIONS
# =====================================================
# Kernels are (time, lat, lon). Paths come from config.py.
# The plain era5_lr entries are not run themselves: they are the templates for the
# absolute-floor datasets (era5_lr_floor<P>) defined below, and their exceedance file
# (calendar-day percentile only, no floor) is the footprint used by the flood fill.

from config import ERA5_EXC_DIR, LABEL_BASE

CONFIGS = {

# ── ERA5, 1° ──────────────────────────────────────────────────────────────
    ("era5_lr", "p95"): dict(
        exceedance_file  = f"{ERA5_EXC_DIR}/heat_p95_1980_2025_land_150km_1deg.nc",
        anomaly_file     = f"{ERA5_EXC_DIR}/t2m_daily_ano_std_1deg_1980_2025_ref_1980_2025.nc",
        anomaly_file_abs = f"{ERA5_EXC_DIR}/t2m_daily_ano_1deg_1980_2025_ref_1980_2025.nc",
        anomaly_var      = "t2m",
        clim_path        = f"{ERA5_EXC_DIR}/t2m_daily_clim_1deg_1980_2025.nc",
        clim_var         = "t2m",
        output_dir       = LABEL_BASE,
        kernel           = (3, 3, 3),
        n_timesteps      = None,
    ),
    ("era5_lr", "p90"): dict(
        exceedance_file  = f"{ERA5_EXC_DIR}/heat_p90_1980_2025_land_150km_1deg.nc",
        anomaly_file     = f"{ERA5_EXC_DIR}/t2m_daily_ano_std_1deg_1980_2025_ref_1980_2025.nc",
        anomaly_file_abs = f"{ERA5_EXC_DIR}/t2m_daily_ano_1deg_1980_2025_ref_1980_2025.nc",
        anomaly_var      = "t2m",
        clim_path        = f"{ERA5_EXC_DIR}/t2m_daily_clim_1deg_1980_2025.nc",
        clim_var         = "t2m",
        output_dir       = LABEL_BASE,
        kernel           = (3, 5, 5),
        n_timesteps      = None,
    ),
}

# ── ERA5 1° with ABSOLUTE FLOOR (replaces warmest-3-months rule) ─────────────
# Same inputs as the plain era5_lr entries, except exceedance_file points at
# the floored file produced by make_floored_exceedance.py. Dataset name
# "era5_lr_floor90" => output dir .../era5/lr/era5_lr_floor90_p95_333, so
# nothing from the 3-month-rule run is overwritten.
# Sensitivity study: all floor percentiles that scenarios in sensitivity_scenarios.py may use.
# Adding a value here only registers a config; nothing runs and no existing output is touched.
FLOOR_PCTS = (75, 80, 85, 90, 95)
for _fp in FLOOR_PCTS:
    for _pct in ("p90", "p95"):
        _base = CONFIGS[("era5_lr", _pct)]
        _cfg  = dict(_base)
        _cfg["exceedance_file"] = _base["exceedance_file"].replace(
            f"heat_{_pct}_1980_2025", f"heat_{_pct}_floor{_fp}_1980_2025")
        assert _cfg["exceedance_file"] != _base["exceedance_file"]
        _cfg["floodfill_exceedance_file"] = _base["exceedance_file"] # new
        _cfg["season_mode"]       = "abs_floor"
        _cfg["floor_pct"]         = _fp
        _cfg["max_duration_days"] = None
        _cfg["min_duration_days"] = 3   # same value as the former MIN_DURATION in
                                        # temporal_pooling_model_nonstationary.py
        CONFIGS[(f"era5_lr_floor{_fp}", _pct)] = _cfg

# =====================================================
# KERNEL HELPERS
# =====================================================

def parse_kernel(s):
    """Parse '3,5,5' → (3, 5, 5).  Exits with a clear message on bad input."""
    parts = s.split(',')
    if len(parts) != 3:
        print(f"Error: kernel must be 3 comma-separated integers (e.g. 3,5,5), got '{s}'.")
        sys.exit(1)
    try:
        return tuple(int(p) for p in parts)
    except ValueError:
        print(f"Error: kernel values must be integers, got '{s}'.")
        sys.exit(1)


def kernel_tag(kernel):
    """(3, 5, 5) → '355'  |  (3, 12, 12) → '31212'"""
    return ''.join(str(x) for x in kernel)


def apply_kernel(cfg, dataset_name, percentile, kernel):
    """Return a shallow copy of cfg with kernel and output_dir updated."""
    cfg = copy.copy(cfg)
    cfg["kernel"]     = kernel
    cfg["output_dir"] = os.path.join(
        cfg["output_dir"],
        f"{dataset_name}_{percentile}_{kernel_tag(kernel)}",
    )
    return cfg


# =====================================================
# GRID CELL AREA
# =====================================================

def compute_gridcell_area(lat, lon):
    """Exact spherical grid-cell area in km²."""
    lat_rad = np.deg2rad(lat)
    dlon    = np.abs(np.deg2rad(np.diff(lon).mean()))
    dlat    = np.abs(np.diff(lat_rad).mean())

    lat_edges = np.concatenate([lat_rad - dlat / 2,
                                 [lat_rad[-1] + dlat / 2]])

    area_1d = R_EARTH**2 * dlon * (np.sin(lat_edges[1:]) - np.sin(lat_edges[:-1]))
    return np.repeat(area_1d[:, None], len(lon), axis=1)   # (nlat, nlon)


# =====================================================
# FLOOD-FILL (CONDITIONAL DILATION) HELPERS
# =====================================================

_STRUCT_FULL     = np.ones((3, 3, 3), dtype=bool)                 # one 26-neighbourhood step (t, lat, lon)
_STRUCT_SPACE    = np.zeros((3, 3, 3), dtype=bool); _STRUCT_SPACE[1, :, :] = True   # lat/lon only
_STRUCT_TIME     = np.zeros((3, 3, 3), dtype=bool); _STRUCT_TIME[:, 1, 1]  = True   # time only


def dilate_conditional(core, allowed, n_space, n_time):
    """
    Conditional dilation of `core` inside `allowed`.

    core, allowed : bool arrays (nT, nY, nX); dims = (time, lat, lon); lon is periodic.
    n_space, n_time : maximum growth in grid cells (lat/lon) and in days.

    Each step adds the 26-neighbours (3x3x3 structuring element) of the current object
    that lie in `allowed`; this is repeated min(n_space, n_time) times. If n_space and
    n_time differ, the remaining steps use a spatial-only (1x3x3) or temporal-only (3x1x1)
    element, so the object grows by at most n_space cells in lat/lon and n_time days in time.
    The result always contains `core` (also core cells that are not in `allowed`), and a
    voxel is only added if it is connected to `core` through `allowed` voxels within that
    many steps. Longitude wraps around; latitude and time do not.
    """
    core    = np.asarray(core, dtype=bool)
    allowed = np.asarray(allowed, dtype=bool)
    if core.shape != allowed.shape or core.ndim != 3:
        raise ValueError(f"core/allowed must be 3-D and equal in shape, got {core.shape} / {allowed.shape}")
    if n_space < 0 or n_time < 0:
        raise ValueError("n_space and n_time must be >= 0")

    n_both = min(n_space, n_time)
    plan = ([_STRUCT_FULL] * n_both
            + [_STRUCT_SPACE] * (n_space - n_both)
            + [_STRUCT_TIME] * (n_time - n_both))
    if not plan:
        return core.copy()

    wrap = n_space                                   # periodic-lon halo; (n_space) wide is enough
    if wrap:
        if wrap > core.shape[2]:
            raise ValueError("n_space larger than the number of longitudes")
        cur   = np.pad(core,    ((0, 0), (0, 0), (wrap, wrap)), mode="wrap")
        allow = np.pad(allowed, ((0, 0), (0, 0), (wrap, wrap)), mode="wrap")
    else:
        cur, allow = core.copy(), allowed

    for st in plan:
        cur = cur | (binary_dilation(cur, structure=st) & allow)   # border_value=0: no growth past time/lat edges

    return cur[:, :, wrap:cur.shape[2] - wrap] if wrap else cur


# =====================================================
# STEP 1 — MAJORITY FILTER
# =====================================================

def run_majority_filter(cfg, dataset_name, percentile):
    """Apply 3-D majority filter in time blocks and save result."""

    exceedance_file = cfg["exceedance_file"]
    kernel          = cfg["kernel"]
    output_dir      = cfg["output_dir"]
    n_timesteps     = cfg["n_timesteps"]

    os.makedirs(output_dir, exist_ok=True)
    out_file = os.path.join(output_dir, f"{dataset_name}_{percentile}_majority.nc")

    if os.path.exists(out_file):
        print(f"[majority] Already exists, skipping: {out_file}")
        return out_file

    print(f"[majority] Opening {exceedance_file}")
    ds      = xr.open_dataset(exceedance_file)
    varname = next(v for v in ds.data_vars if v != "time_bnds")
    da      = ds[varname].transpose("time", "lat", "lon")

    if n_timesteps is not None:
        da = da.isel(time=slice(0, n_timesteps))

    print(f"[majority] Shape: {da.shape}  kernel: {kernel}")

    pad_t      = kernel[0] // 2
    ntime      = da.sizes["time"]
    out_blocks = []
    t0         = time.time()

    for start in range(0, ntime, BLOCK_SIZE):
        end        = min(start + BLOCK_SIZE, ntime)
        read_start = max(0, start - pad_t)
        read_end   = min(ntime, end + pad_t)

        print(f"  block {start}:{end}  (reads {read_start}:{read_end})")

        block    = da.isel(time=slice(read_start, read_end)).values.astype(float)
        filtered = uniform_filter(block, size=kernel, mode=("nearest", "nearest", "wrap")) >= MAJORITY_THRESHOLD

        cut_start = start - read_start
        cut_end   = cut_start + (end - start)
        out_blocks.append(filtered[cut_start:cut_end].astype(np.uint8))

    result = np.concatenate(out_blocks, axis=0)

    out_da = xr.DataArray(result, dims=da.dims, coords=da.coords,
                          name="majority_exceedance")
    out_da.to_netcdf(out_file,
                     encoding={"majority_exceedance":
                                {"zlib": True, "complevel": 4, "dtype": "uint8"}})

    print(f"[majority] Done in {time.time()-t0:.1f}s  →  {out_file}")
    return out_file


# =====================================================
# STEP 2 — LABELING
# =====================================================

def run_labeling(cfg, majority_file, dataset_name, percentile):
    """Label 3-D connected components (26-connectivity) and save.

    The longitude array is rolled by 180° before labeling so the
    0°/360° seam falls over the Pacific Ocean (where heatwaves are
    rare) rather than over Europe/Africa. This prevents events
    crossing the Greenwich meridian from being split into two.
    The roll is reversed before saving so output coordinates are
    unchanged.
    """
    output_dir = cfg["output_dir"]
    out_file   = os.path.join(output_dir, f"{dataset_name}_{percentile}_labeled.nc")

    if os.path.exists(out_file):
        print(f"[label] Already exists, skipping: {out_file}")
        return out_file

    print(f"[label] Opening {majority_file}")
    with xr.open_dataset(majority_file) as ds:
        varname = next(v for v in ds.data_vars if v != "time_bnds")
        da      = ds[varname].transpose("time", "lat", "lon")

        t0  = time.time()
        arr = da.values.astype(bool)   # (ntime, nlat, nlon)

        # Roll seam to Pacific before labeling
        nlon        = arr.shape[2]
        roll_amount = nlon // 2
        arr_rolled  = np.roll(arr, -roll_amount, axis=2)
        print(f"[label] Rolling lon by -{roll_amount} cols "
              f"(seam shifted from 0° to ~180°)")

        labeled_rolled, num = label(arr_rolled, structure=CONNECTIVITY_26)
        print(f"[label] {num} events detected")

        labeled_np = np.roll(labeled_rolled, roll_amount, axis=2)

        labeled_da = xr.DataArray(
            labeled_np.astype(np.int32),
            coords=da.coords, dims=da.dims,
            name="hw_regions",
            attrs={
                "long_name"    : "3D connected heatwave regions",
                "connectivity" : "26-connected",
                "num_features" : int(num),
                "note"         : (
                    "Labeling performed on lon-rolled array "
                    "(seam at ~180°) to avoid splitting events "
                    "that cross the 0°/360° meridian."
                ),
            },
        )

    labeled_da.to_netcdf(
        out_file,
        encoding={"hw_regions": {"zlib": True, "complevel": 4, "dtype": "int32"}},
    )
    print(f"[label] Done in {time.time()-t0:.1f}s  →  {out_file}")
    return out_file


# =====================================================
# STEP 3 — CHARACTERISTICS
# =====================================================

def run_characteristics(cfg, labeled_file, dataset_name, percentile,
                         suffix=""):                                    # ← MODIFIED: added suffix
    """
    Compute per-event characteristics and save as parquet + NetCDF.

    suffix : appended to output filenames, e.g. "_floodfill" for step 5.

    Metrics
    -------
    heat_volume         : sum(anomaly * area_km2) over all voxels
    max_intensity       : max standardised anomaly voxel
    mean_intensity      : mean standardised anomaly voxel
    max_intensity_abs   : max absolute temperature anomaly voxel   [K]
    mean_intensity_abs  : mean absolute temperature anomaly voxel  [K]
    duration_days       : number of distinct calendar days
    max_area_km2        : peak daily footprint area
    mean_area_km2       : mean daily footprint area
    continent           : dominant continent (by voxel count)
    centroid_lat        : latitude of the peak standardised-anomaly voxel
    centroid_lon        : longitude of the peak standardised-anomaly voxel (0–360°)
    bbox_*              : bounding-box indices in lat/lon
    start_date / end_date
    tidx_start / tidx_end : integer time indices of first/last active day
    tidx_peak              : integer time index of the peak-anomaly day
    """

    anomaly_file     = cfg["anomaly_file"]
    anomaly_file_abs = cfg["anomaly_file_abs"]
    anomaly_var      = cfg["anomaly_var"]
    output_dir       = cfg["output_dir"]

    os.makedirs(output_dir, exist_ok=True)

    # ── load labeled data ──────────────────────────────────────────────────────
    print(f"[chars{suffix}] Loading labeled data...")
    ds_lab  = xr.open_dataset(labeled_file)
    labeled = ds_lab["hw_regions"].transpose("time", "lat", "lon")
    lat     = labeled.lat.values
    lon     = labeled.lon.values
    ntime, nlat, nlon = labeled.shape

    # ── load standardised anomalies (time-matched) ─────────────────────────────
    print(f"[chars{suffix}] Loading standardised anomalies...")
    ds_anom = xr.open_dataset(anomaly_file, use_cftime=True)
    anom    = ds_anom[anomaly_var].sel(time=labeled.time)
    anom    = anom.sel(lat=labeled.lat, lon=labeled.lon)

    # ── load absolute anomalies ────────────────────────────────────────────────
    print(f"[chars{suffix}] Loading absolute anomalies...")
    ds_anom_abs = xr.open_dataset(anomaly_file_abs, use_cftime=True)
    anom_abs    = ds_anom_abs[anomaly_var].sel(time=labeled.time)
    anom_abs    = anom_abs.sel(lat=labeled.lat, lon=labeled.lon)

    # ── grid areas ─────────────────────────────────────────────────────────────
    area_2d   = compute_gridcell_area(lat, lon)
    area_flat = area_2d.ravel()

    # ── flatten + mask ─────────────────────────────────────────────────────────
    labels_flat   = labeled.values.ravel()
    anom_flat     = anom.values.ravel()
    anom_abs_flat = anom_abs.values.ravel()
    areas_flat    = np.tile(area_flat, ntime)

    valid           = labels_flat > 0
    labels_valid    = labels_flat[valid].astype(np.int64)
    anom_valid      = anom_flat[valid]
    anom_abs_valid  = anom_abs_flat[valid]
    areas_valid     = areas_flat[valid]
    time_idx        = np.repeat(np.arange(ntime), nlat * nlon)[valid]

    print(f"[chars{suffix}] Valid voxels: {labels_valid.size}")

    # ── sort by label ──────────────────────────────────────────────────────────
    order           = np.argsort(labels_valid, kind="stable")
    labels_sorted   = labels_valid[order]
    anom_sorted     = anom_valid[order]
    anom_abs_sorted = anom_abs_valid[order]
    areas_sorted    = areas_valid[order]
    time_sorted     = time_idx[order]

    unique_labels, idx_start = np.unique(labels_sorted, return_index=True)
    idx_end   = np.r_[idx_start[1:], len(labels_sorted)]
    voxel_cnt = idx_end - idx_start
    n_events  = len(unique_labels)

    print(f"[chars{suffix}] Total events: {n_events}")

    # ── heat volume ────────────────────────────────────────────────────────────
    heat_volume = np.add.reduceat(anom_sorted * areas_sorted, idx_start)

    # ── standardised intensity ─────────────────────────────────────────────────
    sum_intensity  = np.add.reduceat(anom_sorted, idx_start)
    mean_intensity = sum_intensity / voxel_cnt
    max_intensity  = np.maximum.reduceat(anom_sorted, idx_start)

    # ── absolute intensity ─────────────────────────────────────────────────────
    sum_intensity_abs  = np.add.reduceat(anom_abs_sorted, idx_start)
    mean_intensity_abs = sum_intensity_abs / voxel_cnt
    max_intensity_abs  = np.maximum.reduceat(anom_abs_sorted, idx_start)

    # ── duration + area (time-loop) ────────────────────────────────────────────
    label_to_pos = {lab: i for i, lab in enumerate(unique_labels)}

    duration = np.zeros(n_events, dtype=np.int32)
    max_area = np.zeros(n_events)
    sum_area = np.zeros(n_events)

    print(f"[chars{suffix}] Computing duration and daily areas...")
    for t in range(ntime):
        lab_slice  = labeled.values[t]
        valid_mask = lab_slice > 0
        if not valid_mask.any():
            continue

        lab_vals  = lab_slice[valid_mask]
        area_vals = area_2d[valid_mask]

        present_labels = np.unique(lab_vals)
        present_pos    = np.array([label_to_pos[l] for l in present_labels])
        duration[present_pos] += 1

        ord_t         = np.argsort(lab_vals, kind="stable")
        labs_t        = lab_vals[ord_t]
        areas_t       = area_vals[ord_t]
        uniq_t, idx_t = np.unique(labs_t, return_index=True)
        area_sums_t   = np.add.reduceat(areas_t, idx_t)

        pos_t           = np.array([label_to_pos[l] for l in uniq_t])
        sum_area[pos_t] += area_sums_t
        max_area[pos_t]  = np.maximum(max_area[pos_t], area_sums_t)

    mean_area = np.where(duration > 0, sum_area / duration, 0.0)

    # ── bounding boxes (lat/lon indices) ───────────────────────────────────────
    lat_idx = np.tile(np.repeat(np.arange(nlat), nlon), ntime)[valid][order]
    lon_idx = np.tile(np.arange(nlon), ntime * nlat)[valid][order]

    bbox_lat_min = np.minimum.reduceat(lat_idx, idx_start)
    bbox_lat_max = np.maximum.reduceat(lat_idx, idx_start)
    bbox_lon_min = np.minimum.reduceat(lon_idx, idx_start)
    bbox_lon_max = np.maximum.reduceat(lon_idx, idx_start)

    # ── centroid = location of peak standardised anomaly ───────────────────────
    # Redefined from an area-weighted mean to the (lat, lon, time) of the
    # single voxel with the highest standardised anomaly in the event. This
    # guarantees the flood-fill seed (step 4) always lands inside the event's
    # own footprint at its most intense moment, rather than at a geometric
    # centre that may sit in a comparatively mild part of the event.
    peak_local_pos = np.empty(n_events, dtype=np.int64)
    for i in range(n_events):
        seg = anom_sorted[idx_start[i]:idx_end[i]]
        peak_local_pos[i] = idx_start[i] + np.argmax(seg)

    centroid_lat = lat[lat_idx[peak_local_pos]]
    centroid_lon = lon[lon_idx[peak_local_pos]]
    tidx_peak    = time_sorted[peak_local_pos]   # absolute time index of the peak voxel

    # ── start / end dates + time indices ──────────────────────────────────────
    time_values = labeled.time.values
    tidx_min    = np.minimum.reduceat(time_sorted, idx_start)
    tidx_max    = np.maximum.reduceat(time_sorted, idx_start)
    start_date  = np.array([str(time_values[i]) for i in tidx_min])
    end_date    = np.array([str(time_values[i]) for i in tidx_max])

    # ── continent assignment ───────────────────────────────────────────────────
    print(f"[chars{suffix}] Assigning continents...")
    cont_file  = pooch.retrieve(
        "https://pubs.usgs.gov/of/2006/1187/basemaps/continents/continents.zip", None)
    continents = gpd.read_file("zip://" + cont_file)
    regions    = regionmask.from_geopandas(continents, names="CONTINENT",
                                           name="continent")
    mask_cont  = regions.mask(lon, lat)
    cont_3d    = mask_cont.broadcast_like(labeled)

    cont_flat     = cont_3d.values.ravel()[valid][order]
    dom_continent = np.full(n_events, np.nan)

    for i in range(n_events):
        cont = cont_flat[idx_start[i]:idx_end[i]]
        vals, cnts = np.unique(cont[~np.isnan(cont)], return_counts=True)
        if vals.size > 0:
            dom_continent[i] = vals[np.argmax(cnts)]

    # ── build DataFrame ────────────────────────────────────────────────────────
    df = pd.DataFrame({
        "heat_volume":        heat_volume,
        "max_intensity":      max_intensity,
        "mean_intensity":     mean_intensity,
        "max_intensity_abs":  max_intensity_abs,
        "mean_intensity_abs": mean_intensity_abs,
        "duration_days":      duration,
        "max_area_km2":       max_area,
        "mean_area_km2":      mean_area,
        "continent":          dom_continent,
        "centroid_lat":       centroid_lat,
        "centroid_lon":       centroid_lon,
        "bbox_lat_min":       bbox_lat_min,
        "bbox_lat_max":       bbox_lat_max,
        "bbox_lon_min":       bbox_lon_min,
        "bbox_lon_max":       bbox_lon_max,
        "start_date":         start_date,
        "end_date":           end_date,
        "tidx_start":         tidx_min,      # ← NEW: integer index of first active day
        "tidx_end":           tidx_max,      # ← NEW: integer index of last active day
        "tidx_peak":          tidx_peak,     # ← NEW: integer index of the peak-anomaly day
    }, index=unique_labels)
    df.index.name = "label"

    # ── save ───────────────────────────────────────────────────────────────────
    tag    = f"{dataset_name}_{percentile}{suffix}"               # ← MODIFIED: uses suffix
    pq_out = os.path.join(output_dir, f"{tag}_hw_characteristics.parquet")
    nc_out = os.path.join(output_dir, f"{tag}_hw_characteristics.nc")

    df.to_parquet(pq_out)
    xr.Dataset.from_dataframe(df).to_netcdf(nc_out)

    print(f"[chars{suffix}] Saved: {pq_out}")
    print(f"[chars{suffix}] Saved: {nc_out}")

    return pq_out                                                  # ← NEW: return path for step 4


# =====================================================
# STEP 4 — FLOOD-FILL LABELING  ← NEW
# =====================================================

def _check_floodfill_superset(det_file, ff_file, n_samples=10):
    try:
        with xr.open_dataset(det_file, use_cftime=True) as d, \
             xr.open_dataset(ff_file,  use_cftime=True) as f:
            vd = next(v for v in d.data_vars if v != "time_bnds")
            vf = next(v for v in f.data_vars if v != "time_bnds")
            nt = min(d[vd].sizes["time"], f[vf].sizes["time"])
            n_bad = 0
            for t in np.linspace(0, nt - 1, n_samples).astype(int):
                a = d[vd].isel(time=t).values.astype(bool)
                b = f[vf].isel(time=t).values.astype(bool)
                n_bad += int((a & ~b).sum())
        print("[floodfill] WARNING: %d detection voxels not in flood-fill exceedance …" % n_bad
              if n_bad else "[floodfill] check OK: detection ⊂ flood-fill exceedance")
    except Exception as e:
        print(f"[floodfill] WARNING: subset check skipped ({e})")

def run_floodfill_labeling(cfg, labeled_file, characteristics_parquet,
                            dataset_name, percentile):
    """
    Step 4 — grow each event's majority-filter object on the raw (un-filtered)
    exceedance by N-step CONDITIONAL DILATION (N = FLOOD_DILATION_STEPS_SPACE in
    lat/lon, FLOOD_DILATION_STEPS_TIME in time; default 2 and 2). The file keeps
    its "floodfill" name so that downstream paths do not change.

    Per event:
        core    = voxels carrying this event's majority label (tidx_start..tidx_end)
        allowed = raw exceedance AND (background OR this event's own majority cells)
        result  = core  U  all voxels reachable from core through `allowed` voxels
                  in at most N 26-neighbourhood steps   (see dilate_conditional)
    So the result (a) always contains the full majority object, (b) can extend at
    most N grid cells in space and N days in time beyond it, (c) is the same
    operation in space and time, and (d) needs no seed voxel.

    Produces a labeled NetCDF with the same shape and coordinates as the
    majority-labeled file.  Each voxel carries the integer event label;
    unclaimed voxels read as 0.

    NOTE: this step runs AFTER run_characteristics (step 3) because it needs
    the event time window from the characteristics parquet (tidx_start/tidx_end).

    Bounding: the dilation never enters another event's majority footprint, so a
    small, cleanly-detected event cannot be engulfed by a large neighbour.

    Overlap resolution: two events' dilations can still contest shared BACKGROUND
    cells lying between them. Any such cell goes to whichever event has the larger
    majority-footprint heat_volume, via an in-memory ownership tracker that is
    updated as each event claims/steals cells; this resolution is independent of
    processing order, so events are processed in start-time order purely to keep
    exceedance-file reads sequential for I/O efficiency. An event's own majority
    cells can never be contested.

    Memory: the output is written event-by-event via read-modify-write on a
    pre-created file (fill_value=0), so peak RAM usage is O(1 time slice)
    regardless of dataset size (plus the majority-label cache and the ownership
    tracker, as before).
    """
    exceedance_file = cfg.get("floodfill_exceedance_file", cfg["exceedance_file"])
    output_dir      = cfg["output_dir"]
    n_timesteps     = cfg["n_timesteps"]
    print(f"[floodfill] detection file  : {cfg['exceedance_file']}")
    print(f"[floodfill] footprint file  : {exceedance_file}")

    n_space = int(cfg.get("floodfill_dilation_steps_space", FLOOD_DILATION_STEPS_SPACE))
    n_time  = int(cfg.get("floodfill_dilation_steps_time",  FLOOD_DILATION_STEPS_TIME))
    pad_t   = n_time          # the time block must cover the largest possible temporal growth
    print(f"[floodfill] method          : conditional dilation of the majority object inside the "
          f"footprint file, {n_space} step(s) in lat/lon, {n_time} step(s) in time")

    if exceedance_file != cfg["exceedance_file"]:
        _check_floodfill_superset(cfg["exceedance_file"], exceedance_file)

    out_file = os.path.join(output_dir,
                             f"{dataset_name}_{percentile}_floodfill_labeled.nc")

    stale_reason = None
    if os.path.exists(out_file):
        try:
            with nc4.Dataset(out_file) as _nc:
                has_var = "hw_regions" in _nc.variables
                if has_var:
                    # Sample ~10 evenly-spaced time steps for any non-zero voxel
                    v     = _nc["hw_regions"]
                    ntime = v.shape[0]
                    step  = max(1, ntime // 10)
                    has_data = any(
                        np.any(v[t, :, :] != 0)
                        for t in range(0, ntime, step)
                    )
                    f_method = getattr(v, "ff_method", None)
                    f_steps  = (getattr(v, "dilation_steps_space", None),
                                getattr(v, "dilation_steps_time", None))
                else:
                    has_data = False
        except Exception:
            has_data = False
        # A file made by the OLD unbounded BFS (no ff_method attribute) or with other
        # dilation steps carries the same file name but a different event definition:
        # never reuse it silently, and do not delete it silently either.
        if has_data and (f_method != "conditional_dilation" or f_steps != (n_space, n_time)):
            stale_reason = (f"ff_method={f_method!r}, dilation steps (space, time)={f_steps}; "
                            f"this run needs 'conditional_dilation' with ({n_space}, {n_time})")
        if stale_reason:
            raise RuntimeError(
                f"[floodfill] {out_file} was made with a different flood-fill definition "
                f"({stale_reason}). Delete it AND every output derived from it "
                f"(*_floodfill_hw_characteristics*, *_floodfill_population_exposure*, "
                f"attribution results) and rerun - or run run_full_pipeline_floor.sh with cleanup.")
        if has_data:
            print(f"[floodfill] Already exists (conditional dilation, "
                  f"{n_space}/{n_time} steps), skipping: {out_file}")
            return out_file
        else:
            print(f"[floodfill] Empty or incomplete file found, removing: {out_file}")
            os.remove(out_file)

    # ── grid / time info from majority-labeled file ───────────────────────────
    print("[floodfill] Reading grid info from majority-labeled file...")
    with nc4.Dataset(labeled_file) as nc_ref:
        lat      = nc_ref["lat"][:]
        lon      = nc_ref["lon"][:]
        ntime    = len(nc_ref.dimensions["time"])
        nlat     = len(nc_ref.dimensions["lat"])
        nlon     = len(nc_ref.dimensions["lon"])

    # ── load characteristics ──────────────────────────────────────────────────
    df = pd.read_parquet(characteristics_parquet)
    required_cols = {"tidx_start", "tidx_end", "heat_volume"}
    missing_cols  = required_cols - set(df.columns)
    if missing_cols:
        raise RuntimeError(
            f"characteristics parquet is missing {sorted(missing_cols)}. "
            "Re-run run_characteristics with the current pipeline version.")

    # Sort by start time: sequential I/O improves HDF5 chunk-cache efficiency
    df = df.sort_values("tidx_start")
    n_events = len(df)
    print(f"[floodfill] {n_events} events to process")

    # ── open raw exceedance file (lazy) ───────────────────────────────────────
    print("[floodfill] Opening raw exceedance file...")
    ds_exc  = xr.open_dataset(exceedance_file, use_cftime=True)
    exc_var = next(v for v in ds_exc.data_vars if v != "time_bnds")
    da_exc  = ds_exc[exc_var].transpose("time", "lat", "lon")
    if n_timesteps is not None:
        da_exc = da_exc.isel(time=slice(0, n_timesteps))

    # ── create output file ────────────────────────────────────────────────────
    # We create the file first so we can stream event results into it.
    # fill_value=0 means unwritten voxels automatically read as 0 — no need
    # to allocate or write a full zero array.
    print("[floodfill] Creating output file...")
    with nc4.Dataset(out_file, "w") as nc_out:

        # Dimensions
        nc_out.createDimension("time", ntime)
        nc_out.createDimension("lat",  nlat)
        nc_out.createDimension("lon",  nlon)

        # Copy coordinate variables verbatim from the majority-labeled file
        # (preserves cftime units, calendar, etc. exactly)
        with nc4.Dataset(labeled_file) as nc_ref:
            for dim in ("lat", "lon", "time"):
                src = nc_ref[dim]
                dst = nc_out.createVariable(dim, src.dtype, (dim,))
                dst[:] = src[:]
                dst.setncatts({a: getattr(src, a) for a in src.ncattrs() if a != '_FillValue'})

        # Main variable — chunked per time step so each read-modify-write
        # touches exactly one chunk (minimises unnecessary I/O)
        ff_var = nc_out.createVariable(
            "hw_regions", "i4", ("time", "lat", "lon"),
            chunksizes=(1, nlat, nlon),
            zlib=True, complevel=4,
            fill_value=0,
        )
        ff_var.set_auto_mask(False)       
        ff_var.long_name    = ("3D heatwave regions: majority-filter object grown by "
                               "N-step conditional dilation inside the raw exceedance "
                               "(26-neighbourhood, periodic in lon), bounded by other "
                               "events' majority footprints")
        ff_var.ff_method             = "conditional_dilation"
        ff_var.dilation_steps_space  = n_space
        ff_var.dilation_steps_time   = n_time
        ff_var.time_pad_days         = n_time      # kept: ff_vs_majority_diagnostic.py reads this
        ff_var.num_features = n_events
        ff_var.overlap_rule = ("dilation cannot enter another event's majority "
                               "footprint; any residual contested background "
                               "cell goes to whichever event has the larger "
                               "majority-footprint heat_volume, independent "
                               "of processing order")

        # Pre-load the majority-labeled array into memory once, covering only
        # the timesteps any event actually needs. A per-event netCDF4 slice
        # read against this file is extremely slow in practice: the file's
        # on-disk chunk layout, auto-chosen by HDF5 when run_labeling wrote it
        # without explicit chunksizes, is poorly suited to thousands of
        # narrow-time/full-space reads scattered across the whole timeline.
        # A single bulk read amortises that chunk-decompression overhead once
        # instead of paying it on every one of the ~50k per-event lookups.
        # Full sequential read (NOT an indexed/fancy-indexed partial read).
        # A per-event or fancy-indexed (.isel with a large index array) read
        # against this file is pathologically slow: the file's on-disk chunk
        # layout, auto-chosen by HDF5 when run_labeling wrote it without
        # explicit chunksizes, combined with how h5py/netCDF4 handle large
        # fancy-index selections (often degrading into many separate small
        # HDF5 reads under the hood), makes partial/indexed reads far slower
        # than just reading the whole array once. A full unindexed read is
        # always efficient regardless of chunk layout, since every chunk is
        # touched exactly once in sequence — the same pattern run_characteristics
        # already uses for this same file via `labeled.values`.
        est_gb = ntime * nlat * nlon * 4 / 1e9
        print(f"[floodfill] Pre-loading majority labels, full read "
              f"({ntime} timesteps, ~{est_gb:.2f} GB)...")
        t_pre = time.time()
        with xr.open_dataset(labeled_file) as ds_maj_full:
            maj_lab_cache = ds_maj_full["hw_regions"].values
        print(f"[floodfill] Pre-load done in {time.time()-t_pre:.1f}s")

        # In-memory heat-volume ownership tracker for contested BACKGROUND
        # cells (cells inside an event's own majority footprint can never be
        # contested at all — other events are already blocked from reaching
        # them). -inf = unclaimed. An event may claim/steal a cell whenever
        # its own heat_volume exceeds the current owner's, which converges to
        # the same final assignment regardless of event-processing order —
        # so events can still be processed in tidx_start order for fast
        # sequential exceedance-file reads, with no I/O locality penalty.
        print(f"[floodfill] Allocating heat-volume ownership tracker "
              f"(~{est_gb:.2f} GB)...")
        owner_hv_cache = np.full((ntime, nlat, nlon), -np.inf, dtype=np.float32)

        # ── per-event conditional dilation ────────────────────────────────────
        t0 = time.time()
        n_ok = n_core_incomplete = 0

        for i, (label_val, row) in enumerate(df.iterrows()):
            t_s  = max(0, int(row["tidx_start"]) - pad_t)
            t_e  = min(ntime, int(row["tidx_end"]) + 1 + pad_t)      # inclusive -> exclusive, plus pad
            event_hv = float(row["heat_volume"])  # majority-footprint heat volume

            # Load raw exceedance block for this event's time range only
            exc_block = da_exc.isel(time=slice(t_s, t_e)).values.astype(bool)
            n_days    = exc_block.shape[0]

            # core: this event's own majority-filter voxels
            maj_block = maj_lab_cache[t_s:t_e]
            core      = (maj_block == label_val)

            # Block cells already claimed by OTHER events' majority footprint:
            # the dilation may freely enter background (label 0) and this
            # event's own majority footprint, but never another event's,
            # preventing a small event from being engulfed by a large
            # diffuse one it happens to sit near.
            own_or_background = (maj_block == 0) | core
            allowed = exc_block & own_or_background

            ff_mask = dilate_conditional(core, allowed, n_space, n_time)

            # Write result to output (one time-slice at a time).
            # A cell is claimed if unclaimed, or stolen if this event's heat
            # volume exceeds the current claimant's. Cells inside this
            # event's own majority footprint are never contested (no other
            # event can reach them), so this only ever arbitrates the shared
            # background penumbra between nearby events.
            n_claimed_core = 0
            for local_t in range(n_days):
                if not ff_mask[local_t].any():
                    continue
                global_t    = t_s + local_t
                owner_slice = owner_hv_cache[global_t]

                claim_mask = ff_mask[local_t] & (event_hv > owner_slice)
                if claim_mask.any():
                    current = ff_var[global_t, :, :]              # read chunk
                    current[claim_mask] = label_val
                    ff_var[global_t, :, :] = current               # write chunk
                    owner_hv_cache[global_t][claim_mask] = event_hv
                    n_claimed_core += int((claim_mask & core[local_t]).sum())

            # Sanity check: every majority voxel of the event must end up in its
            # flood-fill footprint (cannot fail by construction; counted, not assumed).
            if n_claimed_core == int(core.sum()):
                n_ok += 1
            else:
                n_core_incomplete += 1
                print(f"  [floodfill] WARNING: label {label_val}: only {n_claimed_core} of "
                      f"{int(core.sum())} majority voxels in its flood-fill footprint")

            if (i + 1) % 500 == 0:
                elapsed = time.time() - t0
                eta     = elapsed / (i + 1) * (n_events - i - 1)
                print(f"  [{i+1:6d}/{n_events}]  ok={n_ok}  core_incomplete={n_core_incomplete}  "
                      f"elapsed={elapsed:.0f}s  ETA={eta:.0f}s")

    ds_exc.close()
    print(f"[floodfill] Done: {n_ok} ok  {n_core_incomplete} with incomplete core (expected 0)  "
          f"in {time.time()-t0:.1f}s  →  {out_file}")
    return out_file


# =====================================================
# STEP 6 — WARM-SEASON FILTER
# ← NEW: folded in from filter_warm_season.py, which was previously a
# separate, manually-run script -- easy to forget (as happened), and its
# input paths could silently drift out of sync with this script's own
# output paths. Running it as part of the same pipeline invocation means
# the warm-season parquet is always produced, from the exact labeled/
# characteristics files this run just made, with no separate step to
# remember. Logic below is UNCHANGED from filter_warm_season.py -- ported
# verbatim, not reimplemented, since the user marked this logic as already
# stable/trusted ("unchanged") in the original script's own comments.
# =====================================================

def get_warmest_3_consecutive_months(clim_path: str, clim_var: str):
    """
    For each grid cell, find the start month of the warmest 3 consecutive
    months using the daily climatology.

    Returns
    -------
    xr.DataArray  (lat, lon)  with values 1-12 = start month of warm season
    """
    ds   = xr.open_dataset(clim_path)
    clim = ds[clim_var]

    clim_monthly = clim.groupby(clim.time.dt.month).mean("time")

    monthly_np = clim_monthly.values
    rolling3   = np.stack([
        monthly_np[m % 12] + monthly_np[(m + 1) % 12] + monthly_np[(m + 2) % 12]
        for m in range(12)
    ])

    warm_start_idx = np.argmax(rolling3, axis=0)

    warm_start_month = xr.DataArray(
        warm_start_idx + 1,
        dims=["lat", "lon"],
        coords={"lat": clim_monthly.lat, "lon": clim_monthly.lon},
        name="warm_season_start_month",
    )
    ds.close()
    return warm_start_month


def get_warm_season_for_event(centroid_lat, centroid_lon, warm_start_da):
    lat_idx = int(np.argmin(np.abs(warm_start_da.lat.values - centroid_lat)))
    lon_idx = int(np.argmin(np.abs(warm_start_da.lon.values - centroid_lon)))

    ws        = int(warm_start_da.values[lat_idx, lon_idx])
    we        = ((ws - 1 + 2) % 12) + 1
    ext_start = ((ws - 2) % 12) + 1
    ext_end   = (we % 12) + 1

    return ws, we, ext_start, ext_end


def _month_in_range(month, range_start, range_end):
    if range_start <= range_end:
        return range_start <= month <= range_end
    else:
        return month >= range_start or month <= range_end


WARM_SEASON_MAX_DURATION = 180   # days -- safety guard against cross-season events


def filter_warm_season(df, warm_start_da):
    """
    Filter heatwave events to those occurring during the warm season.
    Simple keep/drop filter -- does NOT split any event into multiple rows
    (each surviving event keeps its original label unchanged).

    Rules (based on centroid grid cell warm season):
      1. Start up to 1 month before warm season AND end within warm season
      2. End up to 1 month after warm season AND start within warm season
      3. Full coverage (start 1 before, end 1 after) is also kept
      4. Events > WARM_SEASON_MAX_DURATION days are excluded (cross-season artefacts)
    """
    df = df.copy()

    df["start_date"] = pd.to_datetime(df["start_date"], errors="coerce").astype("datetime64[s]")
    df["end_date"]   = pd.to_datetime(df["end_date"],   errors="coerce").astype("datetime64[s]")

    keep   = []
    reason = []

    for _, row in df.iterrows():
        start_m  = row["start_date"].month
        end_m    = row["end_date"].month
        duration = (row["end_date"] - row["start_date"]).days

        if duration > WARM_SEASON_MAX_DURATION:
            keep.append(False)
            reason.append("too_long")
            continue

        ws, we, ext_start, ext_end = get_warm_season_for_event(
            row["centroid_lat"], row["centroid_lon"], warm_start_da
        )

        start_in_warm     = _month_in_range(start_m, ws, we)
        start_in_extended = _month_in_range(start_m, ext_start, ext_end)
        end_in_warm       = _month_in_range(end_m, ws, we)
        end_in_extended   = _month_in_range(end_m, ext_start, ext_end)

        valid = (
            start_in_extended
            and end_in_extended
            and (
                start_in_warm
                or end_in_warm
                or (start_m == ext_start and end_m == ext_end)
            )
        )

        keep.append(valid)
        reason.append("ok" if valid else "outside_warm_season")

    df["_keep"]   = keep
    df["_reason"] = reason

    n_total   = len(df)
    n_kept    = sum(keep)
    n_toolong = reason.count("too_long")
    n_outside = reason.count("outside_warm_season")

    print(f"  Total events  : {n_total}")
    print(f"  Kept          : {n_kept}  ({100 * n_kept / n_total:.1f}%)" if n_total else "  (empty)")
    print(f"    Too long    : {n_toolong}")
    print(f"    Off-season  : {n_outside}")

    return df[df["_keep"]].drop(columns=["_keep", "_reason"])


def run_warm_season_filter(cfg, dataset_name, percentile):
    """
    Step 6 -- filters BOTH the majority-filter and flood-fill characteristics
    parquets (if the flood-fill one exists) to warm-season-only events,
    writing:
        *_hw_characteristics_warm_season.parquet
        *_floodfill_hw_characteristics_warm_season.parquet  (if step 4/5 ran)

    Requires cfg["clim_path"] / cfg["clim_var"]. Reuses cfg["output_dir"]
    directly (already the correct kernel-tagged subfolder by this point in
    _run_one, via apply_kernel) rather than reconstructing the path from
    scratch, unlike the original standalone filter_warm_season.py.
    """
    output_dir = cfg["output_dir"]
    tag        = f"{dataset_name}_{percentile}"

    print(f"\n[warm_season] Loading climatology ({cfg['clim_var']}) from:")
    print(f"    {cfg['clim_path']}")
    warm_start_da = get_warmest_3_consecutive_months(cfg["clim_path"], cfg["clim_var"])
    print(f"[warm_season] Warm season start -- mean={float(warm_start_da.mean()):.1f}, "
          f"min={int(warm_start_da.min())}, max={int(warm_start_da.max())}")

    for suffix in ("", "_floodfill"):
        pq_in  = os.path.join(output_dir, f"{tag}{suffix}_hw_characteristics.parquet")
        pq_out = os.path.join(output_dir, f"{tag}{suffix}_hw_characteristics_warm_season.parquet")
        kind   = "majority-filter" if suffix == "" else "flood-fill"

        if not os.path.exists(pq_in):
            if suffix == "":
                print(f"[warm_season] ERROR: majority-filter parquet not found: {pq_in}")
                return
            else:
                print(f"[warm_season] [{kind}] parquet not found, skipping: {pq_in}")
                continue

        print(f"\n[warm_season] [{kind}]  In : {pq_in}")
        df = pd.read_parquet(pq_in)
        print(f"[warm_season]   Shape: {df.shape}")

        if len(df) == 0:
            print("[warm_season]   Parquet is empty -- skipping.")
            continue

        print("[warm_season]   Filtering...")
        df_filtered = filter_warm_season(df, warm_start_da)
        df_filtered.to_parquet(pq_out)
        print(f"[warm_season]   Saved -> {pq_out}  ({len(df_filtered):,} events kept)")


# =====================================================
# STEP 6 — SPLIT MULTI-SEASON EVENTS
# ← NEW: an event whose (start_date, end_date) genuinely spans more than
# one DISTINCT warm-season instance (e.g. touches both "DJF 2023-24" AND
# "DJF 2024-25", not just crossing Dec 31 within ONE season) gets split
# into one occurrence row per season instance. Each occurrence's
# characteristics (heat_volume, intensity, centroid, duration, bbox,
# tidx_peak, start/end date) are RECOMPUTED from just that occurrence's
# own portion of the voxels -- never inherited from the full event, since
# inheriting the same heat_volume/intensity for both rows would silently
# double-count the same physical intensity across two catalogue entries.
#
# Non-split events pass through unchanged except for gaining
# orig_label=label, occurrence=0, n_occurrences=1 (schema consistency with
# split events, and with what temporal_pooling_model_nonstationary.py
# already expects/reads via row.get("orig_label", label)).
#
# Runs BEFORE the warm-season filter (now step 7): occurrence rows need to
# be independently evaluated for keep/drop against their OWN (possibly
# much shorter) date range, not the original full event's.
# =====================================================

def _season_year_or_none(month, year, ext_start, ext_end):
    """None if `month` is genuinely outside the extended warm-season
    window (off-season) -- critical: these months must NOT bridge two
    adjacent season instances into one continuous run. (An earlier version
    of this logic lacked this check and incorrectly merged an entire
    off-season gap into the preceding winter's run -- caught via testing
    against a real multi-season synthetic case before shipping.)"""
    if not _month_in_range(month, ext_start, ext_end):
        return None
    if ext_start <= ext_end:
        return year
    return year if month >= ext_start else year - 1


def compute_occurrence_windows(start_date, end_date, ext_start, ext_end):
    """
    Walks every day from start_date to end_date, grouping into contiguous
    runs that share the same season-year. Off-season days force a break
    (contribute to no window) rather than bridging two adjacent seasons.

    Returns a list of (season_year, sub_start_date, sub_end_date) -- one
    entry per DISTINCT warm-season instance the event's date range
    touches. Length 1 for the overwhelming majority of events (including
    ones that simply cross Dec 31 within a single season); length > 1 only
    for events that genuinely survive an entire off-season gap.
    """
    days = pd.date_range(start_date, end_date, freq="D")
    years = [_season_year_or_none(d.month, d.year, ext_start, ext_end) for d in days]

    windows = []
    run_start = None
    for i, y in enumerate(years):
        if y is None:
            if run_start is not None:
                windows.append((years[run_start], days[run_start], days[i - 1]))
                run_start = None
            continue
        if run_start is None:
            run_start = i
        elif y != years[run_start]:
            windows.append((years[run_start], days[run_start], days[i - 1]))
            run_start = i
    if run_start is not None:
        windows.append((years[run_start], days[run_start], days[len(years) - 1]))
    return windows


def _recompute_characteristics_for_subrange(orig_label, lab_block, anom_block,
                                             anom_abs_block, area_2d, lat, lon,
                                             time_values_sub, sub_tidx_start_abs):
    """
    Recomputes full characteristics for ONE event's sub-range of time
    indices, restricted to voxels labeled `orig_label`. Mirrors
    run_characteristics()'s own per-event math, scoped to one event's
    sub-range instead of vectorized across all events at once -- this only
    runs for the rare multi-season-spanning events, so a per-event
    computation (not a fully vectorized one) is an acceptable trade.

    lab_block/anom_block/anom_abs_block : (ntime_sub, nlat, nlon), already
        restricted to this occurrence's time sub-range (and, ideally, a
        spatial bbox restriction from the caller for efficiency).
    sub_tidx_start_abs : the ABSOLUTE tidx (into the full labeled file's
        time axis) that lab_block's first time step corresponds to -- used
        to convert the relative tidx_peak/tidx_start/tidx_end this function
        finds back into absolute indices the rest of the pipeline expects.

    Returns None if this label has no active voxels in this sub-range
    (should not happen if windows were computed correctly, but defensive).
    """
    mask = (lab_block == orig_label)
    if not mask.any():
        return None

    heat_volume = float((anom_block * area_2d[None] * mask).sum())
    vals = anom_block[mask]
    max_intensity = float(vals.max())
    mean_intensity = float(vals.mean())
    vals_abs = anom_abs_block[mask]
    max_intensity_abs = float(vals_abs.max())
    mean_intensity_abs = float(vals_abs.mean())

    daily_active = mask.any(axis=(1, 2))
    duration_days = int(daily_active.sum())
    daily_area = (mask * area_2d[None]).sum(axis=(1, 2))
    max_area_km2 = float(daily_area.max())
    mean_area_km2 = float(daily_area[daily_active].mean())

    peak_flat_idx = np.argmax(np.where(mask, anom_block, -np.inf))
    peak_t, peak_y, peak_x = np.unravel_index(peak_flat_idx, anom_block.shape)
    centroid_lat = float(lat[peak_y])
    centroid_lon = float(lon[peak_x])

    active_t_idx = np.where(daily_active)[0]
    tidx_start_sub = int(active_t_idx.min())
    tidx_end_sub   = int(active_t_idx.max())
    start_date = time_values_sub[tidx_start_sub]
    end_date   = time_values_sub[tidx_end_sub]

    lat_idx_active = np.where(mask.any(axis=(0, 2)))[0]
    lon_idx_active = np.where(mask.any(axis=(0, 1)))[0]

    return dict(
        heat_volume=heat_volume, max_intensity=max_intensity, mean_intensity=mean_intensity,
        max_intensity_abs=max_intensity_abs, mean_intensity_abs=mean_intensity_abs,
        duration_days=duration_days, max_area_km2=max_area_km2, mean_area_km2=mean_area_km2,
        centroid_lat=centroid_lat, centroid_lon=centroid_lon,
        bbox_lat_min=int(lat_idx_active.min()), bbox_lat_max=int(lat_idx_active.max()),
        bbox_lon_min=int(lon_idx_active.min()), bbox_lon_max=int(lon_idx_active.max()),
        start_date=start_date, end_date=end_date,
        tidx_start=sub_tidx_start_abs + tidx_start_sub,
        tidx_end=sub_tidx_start_abs + tidx_end_sub,
        tidx_peak=sub_tidx_start_abs + int(peak_t),
    )


def run_split_multi_season_events(cfg, dataset_name, percentile, suffix=""):
    """Step 6. suffix="" for majority-filter, "_floodfill" for flood-fill --
    each reads its OWN labeled file (majority labels != flood-fill labels)
    but shares the same anomaly/climatology files (anomaly data doesn't
    depend on which labeling method produced the footprint)."""
    output_dir = cfg["output_dir"]
    tag  = f"{dataset_name}_{percentile}"
    kind = "majority-filter" if suffix == "" else "flood-fill"

    pq_path = os.path.join(output_dir, f"{tag}{suffix}_hw_characteristics.parquet")
    labeled_path = os.path.join(
        output_dir, f"{tag}_labeled.nc" if suffix == "" else f"{tag}_floodfill_labeled.nc")

    if not os.path.exists(pq_path):
        print(f"[split][{kind}] characteristics parquet not found, skipping: {pq_path}")
        return
    if not os.path.exists(labeled_path):
        print(f"[split][{kind}] labeled file not found, skipping: {labeled_path}")
        return

    df = pd.read_parquet(pq_path)
    if "orig_label" in df.columns:
        print(f"[split][{kind}] already has orig_label -- assuming this step already "
             f"ran, skipping: {pq_path}")
        return
    if len(df) == 0:
        print(f"[split][{kind}] parquet is empty -- skipping: {pq_path}")
        return

    print(f"[split][{kind}] Loading climatology for warm-season definitions...")
    warm_start_da = get_warmest_3_consecutive_months(cfg["clim_path"], cfg["clim_var"])

    print(f"[split][{kind}] Opening labeled file and anomaly files...")
    ds_lab  = xr.open_dataset(labeled_path)
    labeled = ds_lab["hw_regions"].transpose("time", "lat", "lon")
    lat, lon = labeled.lat.values, labeled.lon.values
    time_values = labeled.time.values

    ds_anom     = xr.open_dataset(cfg["anomaly_file"], use_cftime=True)
    anom_var    = cfg["anomaly_var"]
    anom_da     = ds_anom[anom_var].sel(time=labeled.time).sel(lat=labeled.lat, lon=labeled.lon)
    ds_anom_abs = xr.open_dataset(cfg["anomaly_file_abs"], use_cftime=True)
    anom_abs_da = ds_anom_abs[anom_var].sel(time=labeled.time).sel(lat=labeled.lat, lon=labeled.lon)

    area_2d = compute_gridcell_area(lat, lon)

    # Continent lookup, built once (network fetch), reused for every
    # occurrence that needs recomputing -- matches run_characteristics()'s
    # own one-time setup.
    print(f"[split][{kind}] Loading continent shapes...")
    cont_file  = pooch.retrieve(
        "https://pubs.usgs.gov/of/2006/1187/basemaps/continents/continents.zip", None)
    continents = gpd.read_file("zip://" + cont_file)
    regions    = regionmask.from_geopandas(continents, names="CONTINENT", name="continent")
    mask_cont  = regions.mask(lon, lat)

    def _continent_for(clat, clon):
        lat_idx = int(np.argmin(np.abs(lat - clat)))
        lon_idx = int(np.argmin(np.abs(lon - clon)))
        val = float(mask_cont.values[lat_idx, lon_idx])
        return val if np.isfinite(val) else np.nan

    new_rows = []
    n_split_events = 0
    n_split_occurrences = 0

    for event_label, row in df.iterrows():
        start_date = pd.Timestamp(row["start_date"])
        end_date   = pd.Timestamp(row["end_date"])
        ws, we, ext_start, ext_end = get_warm_season_for_event(
            row["centroid_lat"], row["centroid_lon"], warm_start_da)

        windows = compute_occurrence_windows(start_date, end_date, ext_start, ext_end)

        if len(windows) <= 1:
            new_row = row.to_dict()
            new_row["orig_label"] = int(event_label)
            new_row["occurrence"] = 0
            new_row["n_occurrences"] = 1
            new_rows.append((int(event_label), new_row))
            continue

        # Genuinely multi-season -- recompute each occurrence from its own
        # sub-range of voxels.
        n_split_events += 1
        orig_tidx_start = int(row["tidx_start"])
        n_occ = len(windows)

        for occ_i, (season_year, sub_start, sub_end) in enumerate(windows):
            # Map calendar sub-range back to absolute tidx via the labeled
            # file's own time coordinate, searched only within the
            # original event's [tidx_start, tidx_end] window (narrow,
            # cheap) rather than the full timeline.
            orig_tidx_end = int(row["tidx_end"])
            local_times = time_values[orig_tidx_start:orig_tidx_end + 1]
            local_dates = pd.to_datetime([str(t)[:10] for t in local_times])
            in_sub = (local_dates >= sub_start) & (local_dates <= sub_end)
            if not in_sub.any():
                continue
            local_idx = np.where(in_sub)[0]
            sub_tidx_start_abs = orig_tidx_start + int(local_idx.min())
            sub_tidx_end_abs   = orig_tidx_start + int(local_idx.max())

            lab_block = labeled.isel(
                time=slice(sub_tidx_start_abs, sub_tidx_end_abs + 1)).values
            anom_block = anom_da.isel(
                time=slice(sub_tidx_start_abs, sub_tidx_end_abs + 1)).values
            anom_abs_block = anom_abs_da.isel(
                time=slice(sub_tidx_start_abs, sub_tidx_end_abs + 1)).values
            time_values_sub = time_values[sub_tidx_start_abs:sub_tidx_end_abs + 1]

            recomputed = _recompute_characteristics_for_subrange(
                int(event_label), lab_block, anom_block, anom_abs_block,
                area_2d, lat, lon, time_values_sub, sub_tidx_start_abs)
            if recomputed is None:
                print(f"[split][{kind}]   WARNING: event_label={event_label} occurrence={occ_i} "
                     f"had no active voxels in its computed sub-range -- skipped.")
                continue

            new_label = int(event_label) * 1000 + occ_i   # unique, int-compatible,
                                                     # far from any other orig_label
                                                     # (labels are sequential from
                                                     # scipy.ndimage.label, so *1000
                                                     # leaves ample headroom)
            new_row = row.to_dict()
            new_row.update(recomputed)
            new_row["continent"] = _continent_for(recomputed["centroid_lat"],
                                                  recomputed["centroid_lon"])
            new_row["orig_label"] = int(event_label)
            new_row["occurrence"] = occ_i
            new_row["n_occurrences"] = n_occ
            new_rows.append((new_label, new_row))
            n_split_occurrences += 1

    ds_lab.close(); ds_anom.close(); ds_anom_abs.close()

    df_out = pd.DataFrame([v for _, v in new_rows],
                          index=pd.Index([k for k, _ in new_rows], name="label"))

    # FIX: non-split rows inherit start_date/end_date as-is from the
    # original parquet (a string, based on the actual error this produced
    # -- "Expected bytes, got a 'numpy.datetime64' object"), while split
    # rows get them from _recompute_characteristics_for_subrange() as
    # numpy.datetime64 (straight from the xarray time coordinate).
    # Combined into one column, pyarrow can't infer one consistent type
    # and fails outright. Reproduced this exact error and verified this
    # fix against it directly before shipping.
    df_out["start_date"] = pd.to_datetime(df_out["start_date"])
    df_out["end_date"]   = pd.to_datetime(df_out["end_date"])

    print(f"[split][{kind}] {n_split_events} event(s) split into "
         f"{n_split_occurrences} occurrence(s). {len(df) - n_split_events} event(s) "
         f"unchanged. Total rows: {len(df)} -> {len(df_out)}.")

    # Atomic write -- write to a temp file in the same directory, then
    # rename into place, so a kill mid-write can never leave a corrupted
    # characteristics parquet in the location the warm-season filter (and
    # everything downstream) reads from.
    tmp_path = pq_path + f".tmp.{os.getpid()}"
    df_out.to_parquet(tmp_path)
    os.replace(tmp_path, pq_path)
    print(f"[split][{kind}] Saved (in place) -> {pq_path}")


# =====================================================
# ABSOLUTE-FLOOR MODE: steps 6/7 replacements
# =====================================================

def run_add_occurrence_columns(cfg, dataset_name, percentile, suffix=""):
    """Floor-mode step 6: NO splitting by season instance (that would
    re-impose the 3-month window). Only adds orig_label/occurrence/
    n_occurrences so the schema matches the split-aware output. Atomic,
    idempotent (skips if orig_label already present)."""
    tag     = f"{dataset_name}_{percentile}"
    kind    = "majority-filter" if suffix == "" else "flood-fill"
    pq_path = os.path.join(cfg["output_dir"], f"{tag}{suffix}_hw_characteristics.parquet")
    if not os.path.exists(pq_path):
        print(f"[occ][{kind}] parquet not found, skipping: {pq_path}")
        return
    df = pd.read_parquet(pq_path)
    if "orig_label" in df.columns:
        print(f"[occ][{kind}] already has orig_label, skipping: {pq_path}")
        return
    df["orig_label"]    = df.index.astype(int)
    df["occurrence"]    = 0
    df["n_occurrences"] = 1
    df["start_date"] = pd.to_datetime(df["start_date"], errors="coerce")
    df["end_date"]   = pd.to_datetime(df["end_date"],   errors="coerce")
    tmp = pq_path + f".tmp.{os.getpid()}"
    df.to_parquet(tmp)
    os.replace(tmp, pq_path)
    print(f"[occ][{kind}] added orig_label/occurrence/n_occurrences "
          f"({len(df):,} events, no splitting) -> {pq_path}")


def run_floor_season_passthrough(cfg, dataset_name, percentile):
    """Floor-mode step 7: no month-based filtering. Writes the
    *_warm_season.parquet files (name kept ONLY so downstream paths keep
    working) as the unfiltered catalogue + a 'season_rule' column. Reports
    events longer than WARM_SEASON_MAX_DURATION; drops them only if
    cfg['max_duration_days'] is set."""
    tag      = f"{dataset_name}_{percentile}"
    rule     = f"abs_floor_p{cfg.get('floor_pct', '?')}"
    max_days = cfg.get("max_duration_days")
    min_days = cfg.get("min_duration_days")

    # ── minimum-duration filter (moved here from temporal_pooling_model_
    # nonstationary.load_catalogue, which did
    #     df = df[df["duration_days"] >= MIN_DURATION]
    # on the MAJORITY-filter catalogue's duration_days -- the flood-fill
    # catalogue is only used there for footprint voxels, and event_duration
    # (rolling-window length) also comes from the majority catalogue). To
    # reproduce that exactly, the set of events to keep is decided ONCE from
    # the majority catalogue's duration_days, and the SAME events (by
    # orig_label) are kept in the flood-fill catalogue, so both catalogues
    # always contain the same events.
    keep_orig = None
    if min_days is not None:
        pq_maj = os.path.join(cfg["output_dir"], f"{tag}_hw_characteristics.parquet")
        if not os.path.exists(pq_maj):
            raise FileNotFoundError(f"majority characteristics not found: {pq_maj}")
        dmaj = pd.read_parquet(pq_maj)
        ok = dmaj["duration_days"] >= min_days
        keep_orig = set(dmaj.loc[ok, "orig_label"].astype(int))
        print(f"[floor-season] min duration {min_days} d (majority-footprint "
              f"duration_days): keeping {int(ok.sum()):,} of {len(dmaj):,} events "
              f"({int((~ok).sum()):,} dropped)")

    for suffix in ("", "_floodfill"):
        kind   = "majority-filter" if suffix == "" else "flood-fill"
        pq_in  = os.path.join(cfg["output_dir"], f"{tag}{suffix}_hw_characteristics.parquet")
        pq_out = os.path.join(cfg["output_dir"], f"{tag}{suffix}_hw_characteristics_warm_season.parquet")
        if not os.path.exists(pq_in):
            print(f"[floor-season][{kind}] parquet not found, skipping: {pq_in}")
            continue
        df = pd.read_parquet(pq_in)
        if keep_orig is not None:
            n0 = len(df)
            df = df[df["orig_label"].astype(int).isin(keep_orig)]
            print(f"[floor-season][{kind}] min-duration filter: {n0:,} -> {len(df):,} events")
        dur = (pd.to_datetime(df["end_date"]) - pd.to_datetime(df["start_date"])).dt.days
        n_long = int((dur > WARM_SEASON_MAX_DURATION).sum())
        print(f"[floor-season][{kind}] {len(df):,} events; "
              f"{n_long:,} longer than {WARM_SEASON_MAX_DURATION} days "
              f"({'DROPPED' if max_days is not None else 'kept'}; "
              f"max_duration_days={max_days})")
        if max_days is not None:
            df = df[dur <= max_days]
        df = df.copy()
        df["season_rule"] = rule
        df.to_parquet(pq_out)
        print(f"[floor-season][{kind}] saved -> {pq_out}  ({len(df):,} events)")


# =====================================================
# HELPERS
# =====================================================

def _run_one(cfg, dataset_name, percentile):
    """Run all seven pipeline steps for a single config."""
    t0 = time.time()

    # Second line of defence (also protects direct calls to _run_one):
    # output dir, every output file name (built from dataset_name) and the
    # input exceedance file must all carry the floor tag, and the input
    # must exist before any expensive step starts.
    if "_floor" not in dataset_name or \
            "_floor" not in os.path.basename(cfg["output_dir"]):
        raise RuntimeError(
            f"Refusing to run: dataset '{dataset_name}' / output_dir "
            f"'{cfg['output_dir']}' does not carry the _floor tag.")
    if "floor" not in os.path.basename(cfg["exceedance_file"]):
        raise RuntimeError(
            f"Refusing to run: exceedance file does not look floored: "
            f"{cfg['exceedance_file']}")
    if not os.path.exists(cfg["exceedance_file"]):
        raise FileNotFoundError(
            f"Floored exceedance file not found: {cfg['exceedance_file']}\n"
            f"Build it first with make_floored_exceedance.py.")
    
    ff_file = cfg.get("floodfill_exceedance_file")
    if ff_file is not None and not os.path.exists(ff_file):
        raise FileNotFoundError(f"Flood-fill exceedance file not found: {ff_file}")

    print(f"\n{'='*60}")
    print(f"  Pipeline: {dataset_name}  {percentile}")
    print(f"  Kernel  : {cfg['kernel']}")
    print(f"  Output  : {cfg['output_dir']}")
    print(f"{'='*60}")

    majority_file = run_majority_filter(cfg, dataset_name, percentile)
    labeled_file  = run_labeling(cfg, majority_file, dataset_name, percentile)
    chars_pq      = run_characteristics(cfg, labeled_file,              # ← MODIFIED: store return value
                                         dataset_name, percentile)
    ff_labeled    = run_floodfill_labeling(cfg, labeled_file, chars_pq, # ← NEW: step 4
                                            dataset_name, percentile)
    run_characteristics(cfg, ff_labeled,                                 # ← NEW: step 5
                         dataset_name, percentile,
                         suffix="_floodfill")
    if cfg.get("season_mode", "warmest3") == "abs_floor":
        print(f"  Season rule: ABSOLUTE FLOOR (P{cfg.get('floor_pct')}) applied in the "
              f"exceedance file -- no month-based split/filter")
        run_add_occurrence_columns(cfg, dataset_name, percentile, suffix="")
        run_add_occurrence_columns(cfg, dataset_name, percentile, suffix="_floodfill")
        run_floor_season_passthrough(cfg, dataset_name, percentile)
    else:
        run_split_multi_season_events(cfg, dataset_name, percentile, suffix="")            # ← NEW: step 6a
        run_split_multi_season_events(cfg, dataset_name, percentile, suffix="_floodfill")  # ← NEW: step 6b
        run_warm_season_filter(cfg, dataset_name, percentile)                # ← step 7 (was step 6)

    print(f"  Total: {time.time()-t0:.1f}s")


def _print_usage():
    print(__doc__)


# =====================================================
# ENTRY POINT
# =====================================================

def main():
    args = sys.argv[1:]

    if len(args) < 2:
        _print_usage()
        sys.exit(1)

    dataset_name = args[0].lower()
    percentile   = args[1].lower()

    if percentile not in ("p90", "p95"):
        print(f"Unknown percentile '{percentile}'. Choose p90 or p95.")
        sys.exit(1)

    t_total = time.time()

    # SAFETY: this version of the pipeline is for floor runs only. Every
    # output name is built from dataset_name, so requiring "_floor" in it
    # guarantees nothing from the 3-month-rule run (era5_lr_p95_333/...) can
    # be touched or overwritten. Use the original label_events.py for those.
    if "_floor" not in dataset_name:
        print(f"Error: this script only runs absolute-floor datasets "
              f"(e.g. era5_lr_floor90), got '{dataset_name}'. Use the original "
              f"label_events.py for runs without a floor, so their output "
              f"names can never collide with floor output.")
        sys.exit(1)

    key = (dataset_name, percentile)
    if key not in CONFIGS:
        print(f"Unknown combination {key}.")
        print("Available datasets: " + ", ".join(sorted({k[0] for k in CONFIGS if "_floor" in k[0]})))
        sys.exit(1)

    cfg        = CONFIGS[key]
    kernel_arg = args[2] if len(args) >= 3 else None
    kernel     = parse_kernel(kernel_arg) if kernel_arg else cfg["kernel"]
    cfg        = apply_kernel(cfg, dataset_name, percentile, kernel)
    _run_one(cfg, dataset_name, percentile)
    print(f"\nTotal time: {time.time()-t_total:.1f}s")


if __name__ == "__main__":
    main()
