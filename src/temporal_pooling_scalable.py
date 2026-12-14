#!/usr/bin/env python
"""
temporal_pooling_scalable.py
────────────────────────────
Drop-in replacement for temporal_pooling_model_nonstationary.py with three
additional capabilities:

  1. SLURM-friendly CLI
       --models M [M ...]   pool members across multiple CMIP6 models
       --regions R [R ...]  process only these AR6 region IDs (job-array slice)
       --all-events         ignore N_PER_REGION; process every event in catalogue
       --gev-workers N      parallel workers for GEV fitting (default 1)
       --out-dir DIR        override OUT_DIR from config

  2. Per-region output
       Each job writes   <out-dir>/regions/region_<ID>.parquet + .nc
       A separate merge_results.py combines them afterwards.

  3. Two-phase per-event processing
       Phase A  extract_event_series()   — needs large RAM arrays, runs serial
       Phase B  fit_event_gevs()         — needs only tiny 1-D arrays, runs in
                                           ProcessPoolExecutor

CORRECTNESS NOTES (fixed relative to an earlier version of this script):
  • Footprint lookup now compares against `orig_label`, not the catalogue's
    "label" index. Since temporal_pooling_model_nonstationary.py's
    heatwave_pipeline.py can split one original event into several rows (one
    per recurring year), each with a SYNTHETIC per-occurrence "label", the
    flood-fill labeled NetCDF only ever stores the ORIGINAL label -- using
    the synthetic one here would silently return "empty_footprint" for
    every split event.
  • extract_event_series() now aggregates ERA5 weights onto the model grid
    before calling model_backup_series() (mirroring process_event() in the
    base script exactly), instead of passing raw ERA5-grid weights into
    model_backup_series()'s "legacy" 2-D-weights path (which the base
    script's own comments flag as having overcounting). It also now
    evaluates the model's GEV at a model-resolution-translated event value
    (evt_*_val_mod), not the plain ERA5-native one -- previously this script
    fit the model distribution to the wrong number entirely on top of the
    biased distribution itself.
  • save_region_outputs() now keeps the "_pad" (annual-max series) fields
    instead of stripping them -- previously these were discarded at every
    region checkpoint, which meant the final merge's `if not nc_res: return`
    triggered immediately and temporal_pooling_era5_results.nc was NEVER
    produced by this pipeline, even though Phase A computes exactly the
    data needed for it.

Usage examples
──────────────
# Single region (SLURM array element):
python temporal_pooling_scalable.py --regions 4 --all-events --gev-workers 8 \
       --models IPSL-CM6A-LR MPI-ESM1-2-HR

# SLURM array – submit_jobs.sh handles indices automatically.
# After all jobs finish:
python merge_results.py --out-dir /path/to/out/dir
"""

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import geopandas as gpd
import regionmask

# ── Import everything from the base script ────────────────────────────────────
# Add the directory containing the base script to path if needed.
_BASE_DIR = Path(__file__).parent
sys.path.insert(0, str(_BASE_DIR))

from temporal_pooling_model_nonstationary import (
    # geometry / rolling
    area_km2, annual_max_rolling,
    # GMST
    compute_era5_gmst, build_model_members,
    # model I/O
    discover_model_members, load_picontrol_baseline, compute_era5_target_gwl,
    open_model_member_datasets, close_model_member_datasets,
    preload_model_region, model_backup_series,
    # ERA5 I/O
    load_catalogue, load_era5_anom_regional, preload_labeled,
    # save
    save_outputs,
    # event selection (we wrap it below)
    select_events,
    # ── CONFIG constants ──────────────────────────────────────────────────────
    MODEL_NAME, MODEL_SSP, MODEL_END_YEAR, CMIP6NG_DIR, PICONTROL_CSV,
    ERA5_IPCC_GMST, ERA5_TARGET_GWL_FALLBACK,
    MODEL_GMST_CACHE_DIR, MODEL_GMST_CACHE_REBUILD,
    ERA5_PARQUET, ERA5_CHARS_PARQUET, ERA5_FLOODFILL_LABELED_FILE,
    ERA5_ANOM_STD, ERA5_ANOM_ABS, ERA5_MONTHLY_DIR, ERA5_GMST_YEARS,
    CLIM_REF_START, CLIM_REF_END,
    SEASONAL_BUFFER, RMT_BUFFER_DEG, PAD_DEG, MIN_DURATION,
    R_EARTH_KM, HV_SCALE, GMST_LOWESS_WIN, MODEL_SERIES_PAD,
    N_PER_REGION, SORT_BY, STRATIFIED, N_TOP_GUARANTEED, N_STRATA,
    STRATIFY_SEED, REGIONS_SKIP,
    OUT_DIR as _DEFAULT_OUT_DIR,
)
from temporal_pooling_model_nonstationary import MODEL_USE_EVENT_WINDOW
from season_window_helpers import (
    SEASON_NONE, season_labels, drop_out_of_record,
    event_annual_max_check, window_doy_mask, clipped_by_year_boundary,
    window_bounds,
)

# Event value used for attribution = the event's OWN D-day value (rolling sum
# over the catalogued event days, moved by up to +-OWN_SLIDE_DAYS days to its best
# position; chk_<m>_own_slid = 1 where that move was needed). The annual-maximum series that the
# distribution is fitted to is unchanged (season-year maxima, event year
# included). Two flags say how the own value relates to the season maximum:
#   evt_<m>_is_seasonmax   : own / seasonmax >= 1 - SEASONMAX_TOL_EXACT
#   evt_<m>_near_seasonmax : own / seasonmax >= SEASONMAX_TOL_NEAR
# (1 = yes, 0 = no, -1 = not evaluable). The season maximum itself is kept in
# evt_<m>_val_seasonmax / evt_<m>_val_mod_seasonmax.
SEASONMAX_TOL_EXACT = 1e-9
SEASONMAX_TOL_NEAR  = 0.95
# The event's own D-day window may be moved by up to +-OWN_SLIDE_DAYS days (same D)
# to its best position before it is compared with the season maximum / attributed.
# 1-2 day offsets are the same heat wave (the catalogued window comes from an eroded
# majority-filter object); larger offsets (other episodes) are NOT touched.
# 0 = previous behaviour (exactly the catalogued window).
# (env AUTOHEAT_OWN_SLIDE_DAYS overrides; only used for the old-vs-new comparison run.)
OWN_SLIDE_DAYS = int(os.environ.get("AUTOHEAT_OWN_SLIDE_DAYS", "2"))

# ══════════════════════════════════════════════════════════════════════════════
# MULTI-MODEL DISCOVERY
# ══════════════════════════════════════════════════════════════════════════════

# One member per model: the FIRST of these realizations that the model provides (hist AND ssp).
# r1i1p1f2 is the standard first realization of models run with CMIP6 forcing variant f2
# (e.g. CNRM-CM6-1, CNRM-CM6-1-HR, CNRM-ESM2-1, MIROC-ES2L, UKESM1-0-LL), which have no r1i1p1f1.
TARGET_MEMBER_PREFERENCE = ("r1i1p1f1", "r1i1p1f2")
TARGET_MEMBER_ID = TARGET_MEMBER_PREFERENCE[0]   # kept for backward compatibility


def discover_all_models(model_names, ssp=MODEL_SSP, src_dir=CMIP6NG_DIR,
                         picontrol_csv=PICONTROL_CSV, target_member=TARGET_MEMBER_PREFERENCE):
    """
    Discover exactly ONE, SPECIFIC member per model in model_names -- NOT
    every available member. target_member is either one member ID or an
    ordered preference list (default TARGET_MEMBER_PREFERENCE =
    r1i1p1f1, then r1i1p1f2): each model contributes the FIRST listed member
    it provides. The member actually used per model is printed and is also
    recorded in member_index_to_model.csv ("<MODEL>/<member>").

    CHANGED: previously pooled every discovered member of every model
    together. Multiple members of the same model share external forcing
    and model physics -- treating them as independent draws for GEV/etc
    fitting understates true uncertainty (correlated samples inflate
    apparent sample size). Restricting to one specific, named member per
    model avoids this entirely, and matches the convention already
    established in multi_distribution_gof_check_v3.py's own per-model
    extraction (extract_first_member_series).

    A model with none of the preferred members is SKIPPED with an explicit
    WARNING (listing what members it does have) -- never substituted with
    an unlisted member. The fallback to r1i1p1f2 is an explicit, documented
    choice (forcing variant f2 = same model, updated forcing dataset).

    ASSUMPTION (please verify against discover_model_members's actual
    return types): `members` is treated as an iterable of member-ID
    strings, and `hist_map`/`ssp_map` as dicts keyed by that same member
    ID. This matches how they're used immediately below in
    build_model_members(), but I haven't seen discover_model_members's
    own implementation to confirm this directly.

    Returns combined_model_info: dict keyed by "<MODEL>/<member>",
    exactly as before -- callers (open_model_member_datasets,
    model_backup_series) are unaffected by this change; they just now
    only ever see one member per model.
    """
    prefs = (target_member,) if isinstance(target_member, str) else tuple(target_member)
    combined_info = {}
    contributing_models = []
    skipped_no_target_member = []
    member_used = {}
    target_gwl    = compute_era5_target_gwl()

    for model in model_names:
        members, hist_map, ssp_map = discover_model_members(
            model, ssp=ssp, src_dir=src_dir)
        if not members:
            print(f"  WARNING: no members found for {model} — skipping")
            continue

        chosen = next((m for m in prefs if m in members), None)
        if chosen is None:
            print(f"  WARNING: {model} has none of {list(prefs)} "
                 f"(available: {sorted(members)}) — skipping. Not substituting "
                 f"an unlisted member; extend the preference list explicitly if "
                 f"{model} should contribute.")
            skipped_no_target_member.append(model)
            continue
        print(f"  {model}: using member {chosen}")

        members = [chosen]
        hist_map = {chosen: hist_map[chosen]}
        ssp_map = {chosen: ssp_map[chosen]}

        try:
            pic_baseline = load_picontrol_baseline(model, csv=picontrol_csv)
        except ValueError as e:
            print(f"  WARNING: {e} — skipping {model}")
            continue

        model_info = build_model_members(
            model, members, hist_map, ssp_map, pic_baseline, target_gwl)

        for mem, info in model_info.items():
            combined_key = f"{model}/{mem}"
            combined_info[combined_key] = info
        contributing_models.append(model)
        member_used[model] = chosen

    n_skipped = len(model_names) - len(contributing_models)
    print(f"Combined model pool: {len(combined_info)} member(s), one per model "
          f"(preference {list(prefs)}), across {len(contributing_models)} model(s)"
          + (f"  ({n_skipped} of {len(model_names)} requested model(s) skipped "
             f"-- see WARNINGs above)" if n_skipped else ""))
    if skipped_no_target_member:
        print(f"  Skipped (none of {list(prefs)}): {skipped_no_target_member}")
    non_first = {m: v for m, v in member_used.items() if v != prefs[0]}
    if non_first:
        print(f"  Models using a fallback member: {non_first}")
    return combined_info


def combined_model_handles(combined_info):
    """Open dataset handles for all members across all models."""
    import xarray as xr
    handles = {}
    for key, info in combined_info.items():
        handles[key] = dict(
            ds_hist=xr.open_dataset(info["hist_path"], use_cftime=True),
            ds_ssp =xr.open_dataset(info["ssp_path"],  use_cftime=True),
        )
    return handles


# ══════════════════════════════════════════════════════════════════════════════
# PHASE A — series extraction (serial; needs large RAM arrays)
# ══════════════════════════════════════════════════════════════════════════════

def extract_event_series(row, anom, lab_cache, exc_lat, exc_lon,
                          event_tidx, g2l, gmst_era5,
                          model_info, model_region_cache):
    """
    Phase A: extract event footprint and compute all daily + annual series.
    Returns either an error dict or a 'task dict' containing small 1-D arrays
    that Phase B (fit_event_gevs) can consume without touching large arrays.
    """
    label          = int(row.name)
    # ← FIXED: see module docstring -- must compare the labeled NetCDF
    # against the ORIGINAL connected-component label, not a synthetic
    # per-occurrence one. Falls back to `label` for a catalogue without an
    # orig_label column (pre-split-labeling scheme).
    orig_label     = int(row.get("orig_label", label))
    event_start    = row["start_date"]
    event_year     = int(event_start.year)
    event_duration = int(row["duration_days"])
    event_doy      = event_start.dayofyear
    centroid_lat   = float(row["centroid_lat"])
    centroid_lon   = float(row["centroid_lon"])

    # Seasonal window in "extended doy" coordinates: doy_s may be < 1 and
    # doy_e may be > 365 -- the window then continues across 31 Dec / 1 Jan
    # (see season_window_helpers.py). Before this change these were clipped
    # to [1, 365].
    doy_s, doy_e = window_bounds(event_doy, event_duration, SEASONAL_BUFFER)
    wraps = clipped_by_year_boundary(event_doy, event_duration, SEASONAL_BUFFER)

    g_era5_idx = gmst_era5.set_index("year")
    obs_G = (g_era5_idx["gmst_anom"].reindex([event_year]).values[0]
             if event_year in g_era5_idx.index else np.nan)

    base = dict(
        label=label, orig_label=orig_label,
        occurrence=int(row.get("occurrence", 0)),
        n_occurrences=int(row.get("n_occurrences", 1)),
        event_year=event_year, event_doy=event_doy,
        event_duration=event_duration, centroid_lat=centroid_lat,
        centroid_lon=centroid_lon,
        ar6_region=row.get("ar6_region", np.nan),
        ar6_abbrev=row.get("ar6_abbrev", ""),
        heat_volume=float(row["heat_volume"]),
        doy_s=doy_s, doy_e=doy_e, event_gmst=obs_G,
        hv_quantile_region=np.nan, hv_scale=HV_SCALE, error="",
        season_window_wraps=int(wraps), event_season_partial=-1,
        # "is the event itself the annual (season-year) maximum of the rolling
        # D-day series?" -- filled in below; status: ok / fail / n/a
        **{f"chk_{m}_{k}": v for m in ("hv", "rmt") for k, v in (
            ("status", "n/a"), ("ratio", np.nan), ("offset_days", np.nan),
            ("overlap", -1), ("window_complete", -1),
            ("own_shift_days", np.nan), ("offset_days_raw", np.nan),
            ("own_slid", -1))},          # 1 = own window was slid (shift != 0), 0 = catalogued position kept, -1 = n/a
        # attributed value = event's OWN value; season maximum kept alongside
        **{f"evt_{m}_val_seasonmax": np.nan for m in ("hv", "rmt")},
        **{f"evt_{m}_val_mod_seasonmax": np.nan for m in ("hv", "rmt")},
        **{f"evt_{m}_{k}": -1 for m in ("hv", "rmt")
           for k in ("is_seasonmax", "near_seasonmax")},
    )

    # ── footprint ──────────────────────────────────────────────────────────────
    tidx = event_tidx.get(label)
    if tidx is None or len(tidx) == 0:
        return {**base, "error": "no_labeled_times"}

    local_idx = np.array([g2l[int(g)] for g in tidx], dtype=np.intp)
    lab_block = lab_cache[local_idx]
    raw_mask     = (lab_block == orig_label)   # ← FIXED: was `label`
    union_2d     = raw_mask.any(axis=0)
    if not union_2d.any():
        return {**base, "error": "empty_footprint"}

    freq_mask_2d = raw_mask.mean(axis=0).astype(np.float32)
    act_lat = np.where(union_2d.any(axis=1))[0]
    act_lon = np.where(union_2d.any(axis=0))[0]
    lat_min_raw = exc_lat[act_lat.min()]; lat_max_raw = exc_lat[act_lat.max()]
    lon_min_raw = exc_lon[act_lon.min()]; lon_max_raw = exc_lon[act_lon.max()]

    # ── anomaly spatial subset ─────────────────────────────────────────────────
    reg_lat = anom["lat"]; reg_lon = anom["lon"]
    pad = PAD_DEG
    li  = np.where((reg_lat >= lat_min_raw - pad) &
                   (reg_lat <= lat_max_raw + pad))[0]
    lo_lo = lon_min_raw - pad; lo_hi = lon_max_raw + pad
    lj = (np.where((reg_lon >= lo_lo) & (reg_lon <= lo_hi))[0]
          if lo_lo <= lo_hi else
          np.where((reg_lon >= lo_lo) | (reg_lon <= lo_hi))[0])
    if len(li) < 2 or len(lj) < 2:
        return {**base, "error": "empty_spatial_subset"}

    # Season-year label per day (SEASON_NONE outside the event's window).
    # The label of a day in Jan of year Y+1 that belongs to the window of an
    # event in late Dec of year Y is Y (and vice versa for events in early Jan).
    lab_full  = season_labels(anom["yr"], anom["doy"], event_doy,
                              event_duration, SEASONAL_BUFFER)
    # season-years whose anchor year is outside the record (e.g. Jan-1980 tail
    # labelled 1979) are removed; season-years cut off at the record end are kept.
    lab_full  = drop_out_of_record(lab_full, anom["yr"])
    seas_mask = lab_full != SEASON_NONE
    std_sea   = anom["std"][seas_mask]
    abs_sea   = anom["abs"][seas_mask]
    doy_sea   = anom["doy"][seas_mask]
    yr_sea    = lab_full[seas_mask]          # season-year of every window day
    if std_sea.shape[0] < event_duration:
        return {**base, "error": "insufficient_seasonal_data"}
    _lo, _hi = window_bounds(event_doy, event_duration, SEASONAL_BUFFER)
    base["event_season_partial"] = int((yr_sea == event_year).sum() < (_hi - _lo + 1) - 2)

    sub_lat = reg_lat[li]; sub_lon = reg_lon[lj]
    std_sub = std_sea[:, li[:, None], lj[None, :]]
    abs_sub = abs_sea[:, li[:, None], lj[None, :]]
    a_sub   = area_km2(sub_lat, sub_lon)

    sub_lat_idx = np.array([np.argmin(np.abs(exc_lat - s)) for s in sub_lat])
    sub_lon_idx = np.array([np.argmin(np.abs(exc_lon - s)) for s in sub_lon])
    freq_sub    = freq_mask_2d[np.ix_(sub_lat_idx, sub_lon_idx)]
    w_hv        = freq_sub * a_sub

    rmt_lat_m  = ((sub_lat >= lat_min_raw - RMT_BUFFER_DEG) &
                  (sub_lat <= lat_max_raw + RMT_BUFFER_DEG))
    rmt_lo = lon_min_raw - RMT_BUFFER_DEG; rmt_hi = lon_max_raw + RMT_BUFFER_DEG
    rmt_lon_m = ((sub_lon >= rmt_lo) & (sub_lon <= rmt_hi)
                 if rmt_lo <= rmt_hi else
                 (sub_lon >= rmt_lo) | (sub_lon <= rmt_hi))
    w_bbox = a_sub * np.outer(rmt_lat_m, rmt_lon_m)
    w_rmt  = w_bbox / w_bbox.sum() if w_bbox.sum() > 0 else w_bbox

    if w_hv.sum() == 0 or w_bbox.sum() == 0:
        return {**base, "error": "zero_weights"}

    # ── ERA5 daily + annual series ─────────────────────────────────────────────
    D = event_duration
    daily_hv  = (std_sub * w_hv[None]).sum(axis=(1, 2))
    daily_rmt = (abs_sub * w_rmt[None]).sum(axis=(1, 2))
    # aHV dropped entirely (per decision -- HV and RMT only, aHV unused downstream)

    yrs_hv,  ann_hv  = annual_max_rolling(daily_hv,  yr_sea, D)
    yrs_rmt, ann_rmt = annual_max_rolling(daily_rmt, yr_sea, D)
    ann_rmt = ann_rmt / D

    def evt_val(daily, div=1):
        d = daily[yr_sea == event_year]     # season-year of the event, in order
        return (np.nan if len(d) < D else
                np.convolve(d, np.ones(D), mode="valid").max() / div)

    # Season-year maximum of the rolling D-day series (what used to be attributed).
    evt_hv_seasonmax  = evt_val(daily_hv)
    evt_rmt_seasonmax = evt_val(daily_rmt, div=D)

    # ── event's OWN value + flags vs the season-year maximum ───────────────────
    # own value = rolling D-day value over the catalogued event days, slid by up to
    # +-OWN_SLIDE_DAYS days to the best position (event_annual_max_check ->
    # chk_event_value; shift in chk_<m>_own_shift_days). NaN if the event's days are
    # not fully inside the season-year series (then the event is not attributed).
    evt_own = {}
    own_shift = {}          # per metric: shift applied to the catalogued window (reused on the model side)
    for m_name, d_series, div in (("hv", daily_hv, 1), ("rmt", daily_rmt, D)):
        ck = event_annual_max_check(d_series, yr_sea, doy_sea,
                                    event_year, event_doy, D, slide=OWN_SLIDE_DAYS)
        base[f"chk_{m_name}_window_complete"] = int(ck["chk_event_window_complete"])
        base[f"chk_{m_name}_ratio"]           = ck["chk_ratio"]
        base[f"chk_{m_name}_offset_days"]     = ck["chk_offset_days"]
        base[f"chk_{m_name}_own_shift_days"]  = ck["chk_own_shift_days"]
        base[f"chk_{m_name}_offset_days_raw"] = ck["chk_offset_days_raw"]
        own_shift[m_name] = (int(ck["chk_own_shift_days"])
                             if ck["chk_event_window_complete"] else None)
        evt_own[m_name] = np.nan
        if ck["chk_event_window_complete"]:
            base[f"chk_{m_name}_overlap"] = int(ck["chk_overlap"])
            base[f"chk_{m_name}_status"]  = "ok" if ck["chk_overlap"] else "fail"
            base[f"chk_{m_name}_own_slid"] = int(ck["chk_own_shift_days"] != 0)
            evt_own[m_name] = ck["chk_event_value"] / div
            r = ck["chk_ratio"]
            if np.isfinite(r):
                base[f"evt_{m_name}_is_seasonmax"]   = int(r >= 1.0 - SEASONMAX_TOL_EXACT)
                base[f"evt_{m_name}_near_seasonmax"] = int(r >= SEASONMAX_TOL_NEAR)
    evt_hv_val, evt_rmt_val = evt_own["hv"], evt_own["rmt"]
    base["evt_hv_val_seasonmax"]  = (evt_hv_seasonmax / HV_SCALE
                                     if np.isfinite(evt_hv_seasonmax) else np.nan)
    base["evt_rmt_val_seasonmax"] = evt_rmt_seasonmax

    G_idx = gmst_era5.set_index("year")
    G_hv  = G_idx.reindex(yrs_hv)["gmst_anom"].values
    G_rmt = G_idx.reindex(yrs_rmt)["gmst_anom"].values

    # ── Aggregate ERA5 weights to model grid ──────────────────────────────────
    # ← FIXED (see module docstring): ported verbatim from process_event() in
    # the base script. Multiple ERA5 1° cells map to the same 2.5° model
    # cell (~5.8x on average); aggregating BEFORE calling model_backup_series
    # (and passing weights_are_aggregated=True) avoids that function's
    # "legacy" 2-D-weights-on-ERA5-grid path, which has known overcounting.
    first_mem = next(iter(model_region_cache))
    mod_lat   = model_region_cache[first_mem]["lat"]
    mod_lon   = model_region_cache[first_mem]["lon"]

    li_mod = np.array([np.argmin(np.abs(mod_lat - s)) for s in sub_lat])
    lj_mod = np.array([np.argmin(np.abs(mod_lon - s)) for s in sub_lon])

    # Vectorized aggregation -- see the matching comment in process_event()
    # in the base script; ported here for the same reason (this used to be
    # a nested Python dict-building loop, verified against it on 300
    # randomized trials before rollout).
    li_grid, lj_grid = np.meshgrid(li_mod, lj_mod, indexing="ij")
    n_lon_mod = mod_lon.size
    flat_key  = (li_grid.ravel().astype(np.int64) * n_lon_mod
                 + lj_grid.ravel().astype(np.int64))

    unique_key, inverse = np.unique(flat_key, return_inverse=True)
    w_hv_agg  = np.bincount(inverse, weights=w_hv.ravel(),  minlength=len(unique_key))
    w_rmt_agg = np.bincount(inverse, weights=w_rmt.ravel(), minlength=len(unique_key))
    u_li_mod  = (unique_key // n_lon_mod).astype(np.intp)
    u_lj_mod  = (unique_key %  n_lon_mod).astype(np.intp)

    # ── Model-resolution ERA5 event value ────────────────────────────────────
    # ← FIXED: previously this script never computed a model-resolution
    # event value at all, and evaluated the model's GEV at the plain
    # ERA5-native value instead (see fit_event_gevs below).
    mod_lat_pts = mod_lat[u_li_mod]
    mod_lon_pts = mod_lon[u_lj_mod]
    li_era5_at_mod = np.array([np.argmin(np.abs(reg_lat - s)) for s in mod_lat_pts])
    lj_era5_at_mod = np.array([np.argmin(np.abs(reg_lon - s)) for s in mod_lon_pts])

    std_at_mod = std_sea[:, li_era5_at_mod, lj_era5_at_mod]
    abs_at_mod = abs_sea[:, li_era5_at_mod, lj_era5_at_mod]

    daily_hv_mod  = (std_at_mod * w_hv_agg [None]).sum(axis=1)
    daily_rmt_mod = (abs_at_mod * w_rmt_agg[None]).sum(axis=1)

    # Model-resolution version of the same quantities (own value is what each
    # model's fit is evaluated at; season maximum kept for reference).
    evt_hv_seasonmax_mod  = evt_val(daily_hv_mod)
    evt_rmt_seasonmax_mod = evt_val(daily_rmt_mod, div=D)
    evt_own_mod = {}
    for m_name, d_series, div in (("hv", daily_hv_mod, 1), ("rmt", daily_rmt_mod, D)):
        # same window as on the ERA5 grid (shift found there), not re-optimised
        ck = event_annual_max_check(d_series, yr_sea, doy_sea,
                                    event_year, event_doy, D,
                                    shift=own_shift[m_name] if own_shift[m_name] is not None else 0)
        evt_own_mod[m_name] = (ck["chk_event_value"] / div
                               if ck["chk_event_window_complete"] and own_shift[m_name] is not None else np.nan)
    evt_hv_val_mod, evt_rmt_val_mod = evt_own_mod["hv"], evt_own_mod["rmt"]
    base["evt_hv_val_mod_seasonmax"]  = (evt_hv_seasonmax_mod / HV_SCALE
                                         if np.isfinite(evt_hv_seasonmax_mod) else np.nan)
    base["evt_rmt_val_mod_seasonmax"] = evt_rmt_seasonmax_mod

    # ── model backup series (now correctly aggregated) ───────────────────────
    ed = dict(
        sub_lat=mod_lat[u_li_mod], sub_lon=mod_lon[u_lj_mod],
        doy_s=doy_s, doy_e=doy_e, event_duration=D,
        event_doy=event_doy, use_event_window=MODEL_USE_EVENT_WINDOW,
        w_hv=w_hv_agg, w_rmt=w_rmt_agg,
        weights_are_aggregated=True,
    )
    bk = model_backup_series(ed, model_region_cache, model_info)

    # ── pre-build pad arrays (don't depend on GEV) ───────────────────────────
    NPAD = len(ERA5_GMST_YEARS)

    def pad(arr, n=NPAD, fill=np.nan):
        out = np.full(n, fill, dtype=np.float32)
        out[:min(len(arr), n)] = arr[:min(len(arr), n)]
        return out

    MPAD = MODEL_SERIES_PAD

    return {
        # pass-through metadata
        "base": base,
        # ERA5 annual series (small) -- HV and RMT only, aHV dropped
        "ann_hv":  ann_hv / HV_SCALE,  "G_hv":  G_hv,
        "ann_rmt": ann_rmt,            "G_rmt": G_rmt,
        # event observed values = the event's OWN value (not the season maximum;
        # that is in base["evt_*_val_seasonmax"]) (already in GEV units) -- ERA5-native.
        # These stay HV_SCALE-divided all the way through to the final
        # saved output (see fit_event_gevs below) -- matching ann_hv_pad,
        # which is also divided here and never multiplied back.
        "evt_hv_val":  evt_hv_val  / HV_SCALE if np.isfinite(evt_hv_val)  else np.nan,
        "evt_rmt_val": evt_rmt_val             if np.isfinite(evt_rmt_val) else np.nan,
        # event observed values, model-resolution -- what each model's own
        # fit should actually be evaluated at, not the ERA5-native value above
        "evt_hv_val_mod":  evt_hv_val_mod  / HV_SCALE if np.isfinite(evt_hv_val_mod)  else np.nan,
        "evt_rmt_val_mod": evt_rmt_val_mod             if np.isfinite(evt_rmt_val_mod) else np.nan,
        "obs_G": obs_G,
        # model pooled series (small) -- HV and RMT only. NOTE: bk itself
        # (from model_backup_series, a base-script function) still likely
        # computes an internal "ahv_*" entry regardless -- that function's
        # own source isn't visible here, so it can't be selectively
        # disabled from this script; we simply never read or propagate
        # bk["ahv_*"] going forward. Negligible extra compute, not a
        # correctness concern.
        "bk_hv_x":  bk["hv_x"],  "bk_hv_G":  bk["hv_G"],
        "bk_rmt_x": bk["rmt_x"], "bk_rmt_G": bk["rmt_G"],
        # per-point member-index (unpadded) -- needed by the fitting step
        # to split the pooled points by model. Index meaning matches
        # MEMBER_INDEX_TO_MODEL, built once in main() from
        # combined_model_info's own key order (now exactly one entry per
        # model, per the r1i1p1f1-only discovery change above).
        "bk_hv_mem":  bk["hv_mem"], "bk_rmt_mem": bk["rmt_mem"],
        # pre-built pad arrays -- HV and RMT only
        "ann_hv_pad":       pad(ann_hv  / HV_SCALE),
        "ann_rmt_pad":      pad(ann_rmt),
        "gmst_hv_pad":      pad(G_hv),
        "gmst_rmt_pad":     pad(G_rmt),
        "ann_hv_mod_pad":   pad(bk["hv_x"],   MPAD),
        "gmst_hv_mod_pad":  pad(bk["hv_G"],   MPAD),
        "ann_rmt_mod_pad":  pad(bk["rmt_x"],  MPAD),
        "gmst_rmt_mod_pad": pad(bk["rmt_G"],  MPAD),
        "mem_hv_mod_pad":   pad(bk["hv_mem"],  MPAD, fill=-1),
        "yr_hv_mod_pad":    pad(bk["hv_yr"],   MPAD, fill=-1),
        "mem_rmt_mod_pad":  pad(bk["rmt_mem"], MPAD, fill=-1),
        "yr_rmt_mod_pad":   pad(bk["rmt_yr"],  MPAD, fill=-1),
        # PLACEHOLDER ONLY -- aHV is not computed or used anywhere in this
        # script anymore, but save_outputs() (base script, unmodified)
        # unconditionally does S("ann_ahv_pad") etc. for EVERY record with
        # no fallback -- removing these entirely would crash save_outputs()
        # with a KeyError on every single event. Rather than edit that
        # shared base-script function (whose other callers/uses aren't
        # visible from here), these stay as explicitly-empty, all-NaN/-1
        # arrays of the correct shape purely to satisfy that dependency.
        # The resulting "ann_ahv"/"gmst_ahv"/etc. variables in the final
        # NetCDF will be entirely NaN -- expected, not a data quality issue.
        "ann_ahv_pad":      pad(np.array([])),
        "gmst_ahv_pad":     pad(np.array([])),
        "ann_ahv_mod_pad":  pad(np.array([]), MPAD),
        "gmst_ahv_mod_pad": pad(np.array([]), MPAD),
        "mem_ahv_mod_pad":  pad(np.array([]), MPAD, fill=-1),
        "yr_ahv_mod_pad":   pad(np.array([]), MPAD, fill=-1),
    }


# ══════════════════════════════════════════════════════════════════════════════
# PHASE B — GEV fitting  (parallelisable; only touches tiny 1-D arrays)
# Must be a module-level function so ProcessPoolExecutor can pickle it.
# ══════════════════════════════════════════════════════════════════════════════

MEMBER_INDEX_TO_MODEL = []   # populated once in main(), before any ProcessPoolExecutor
                             # is created, so forked workers inherit it automatically
                             # (default multiprocessing start method on Linux). Maps
                             # the small integer stored in bk_*_mem / mem_*_mod_pad to
                             # the model name that member belongs to. Now trivially
                             # one-to-one (one member per model, per the r1i1p1f1-only
                             # discovery change), but the mapping mechanism itself is
                             # unchanged.

MIN_PTS_PER_MODEL = 20      # applied uniformly to EVERY source (ERA5 included) in
                             # the vote -- ERA5 always has far more points than this
                             # so it's unaffected; for models, deliberately stricter
                             # than a bare 10-point floor, since 10 is already a
                             # marginal sample for even a single-family fit, let alone
                             # a reliable 3-way cheap screen.

FIT_RMT_GLOBAL = False       # populated once in main() from --fit-rmt, before any
                             # ProcessPoolExecutor is created (same fork-inheritance
                             # pattern as MEMBER_INDEX_TO_MODEL above). RMT is always
                             # EXTRACTED in Phase A regardless; this only controls
                             # whether Phase B also runs distribution fitting on it.


def _split_by_model(bk_x, bk_G, bk_mem, member_index_to_model):
    """
    Groups pooled (x, G) annual-max points by model. With the r1i1p1f1-only
    discovery change, this is now a trivial one-member-per-model split (no
    within-model pooling occurs), but the mechanism is unchanged from
    before. Returns {model_name: (x_subset, G_subset)}.
    """
    per_model_x, per_model_G = {}, {}
    bk_mem = np.asarray(bk_mem)
    if bk_mem.size == 0:
        return {}
    for idx in np.unique(bk_mem):
        idx = int(idx)
        if idx < 0 or idx >= len(member_index_to_model):
            continue   # defensive: never silently mis-index past the lookup's end
        model_name = member_index_to_model[idx]
        sel = (bk_mem == idx)
        per_model_x.setdefault(model_name, []).append(bk_x[sel])
        per_model_G.setdefault(model_name, []).append(bk_G[sel])
    return {m: (np.concatenate(per_model_x[m]), np.concatenate(per_model_G[m]))
            for m in per_model_x}


# ══════════════════════════════════════════════════════════════════════════════
# Multi-distribution fitting -- same fit functions (cheap 2-start screen,
# proper full multi-start refit of the eventual winner) as
# multi_distribution_gof_check_v3.py, duplicated here rather than imported,
# matching that script's own convention of a self-contained fitting module
# rather than a shared library.
# ══════════════════════════════════════════════════════════════════════════════

from scipy.stats import genextreme, skewnorm, powernorm
from scipy.optimize import minimize as _minimize
from shape_priors import sn_penalty, pn_penalty   # soft priors on skew-normal alpha / power-normal log c

_GEV_CONSTRAIN = 0.4
_PRIOR_SD = _GEV_CONSTRAIN / 2.0


def _gev_nll(params, x, Gs):
    a0, a1, ls, sd = params
    sigma = np.exp(ls); loc = a0 + a1 * Gs
    lp = genextreme.logpdf(x, -sd, loc=loc, scale=sigma)
    if not np.all(np.isfinite(lp)):
        return 1e12
    return -np.sum(lp) + 0.5 * (sd / _PRIOR_SD) ** 2


def _sn_nll(params, x, G):
    mu0, mu1, ls, alpha = params
    sigma = np.exp(ls); loc = mu0 + mu1 * G
    lp = skewnorm.logpdf(x, alpha, loc=loc, scale=sigma)
    if not np.all(np.isfinite(lp)):
        return 1e12
    return -np.sum(lp) + sn_penalty(alpha)      # soft Gaussian prior on alpha (see shape_priors.py)


def _pn_nll(params, x, G):
    mu0, mu1, ls, lc = params
    scale, c = np.exp(ls), np.exp(lc)
    loc = mu0 + mu1 * G
    lp = powernorm.logpdf(x, c, loc=loc, scale=scale)
    if not np.all(np.isfinite(lp)):
        return 1e12
    return -np.sum(lp) + pn_penalty(lc)         # soft Gaussian prior on log c (see shape_priors.py)


def _fit_gev(x, G, cheap):
    Gm, Gsd = G.mean(), G.std() or 1.0
    Gs = (G - Gm) / Gsd
    try:
        c0, l0, s0 = genextreme.fit(x)
    except Exception:
        return None
    a1_0 = np.polyfit(Gs, x, 1)[0] if np.ptp(Gs) > 0 else 0.0
    a0_0 = l0 - a1_0 * Gs.mean()
    ls0 = np.log(max(s0, 1e-6))
    sd0_list = [0, -np.clip(c0, -0.4, 0.4)] if cheap else [-0.15, 0, 0.15, -np.clip(c0, -0.4, 0.4)]
    best_x, best_f = None, np.inf
    for sd0 in sd0_list:
        r = _minimize(_gev_nll, [a0_0, a1_0, ls0, sd0], args=(x, Gs), method="Nelder-Mead",
                     options=dict(maxiter=2000, xatol=1e-6, fatol=1e-6))
        if np.isfinite(r.fun) and r.fun < best_f:
            best_x, best_f = r.x, r.fun
    if best_x is None:
        return None
    a0, a1, ls, sd = best_x
    return dict(mu0=a0 - a1 * Gm / Gsd, mu1=a1 / Gsd, scale=np.exp(ls), shape=sd, nll=best_f)  # GEV shape stored as xi = sd (= -scipy c); cdf/ppf/logsf below use c = -shape


def _fit_skewnorm(x, G, cheap):
    a1_0 = np.polyfit(G, x, 1)[0] if np.ptp(G) > 0 else 0.0
    a0_0 = np.mean(x) - a1_0 * np.mean(G)
    ls0 = np.log(max(np.std(x - (a0_0 + a1_0 * G)), 1e-6))
    bounds = [(None, None), (None, None), (-10, 5), (-30, 30)]
    a0g_list = [0, 5] if cheap else [0, 3, -3, 5, -5]
    best_x, best_f = None, np.inf
    for a0g in a0g_list:
        r = _minimize(_sn_nll, [a0_0, a1_0, ls0, a0g], args=(x, G), method="L-BFGS-B",
                     bounds=bounds, options=dict(maxiter=500))
        if np.isfinite(r.fun) and r.fun < best_f:
            best_x, best_f = r.x, r.fun
    if best_x is None:
        return None
    mu0, mu1, ls, alpha = best_x
    return dict(mu0=mu0, mu1=mu1, scale=np.exp(ls), shape=np.clip(alpha, -30, 30), nll=best_f)


def _fit_powernorm(x, G, cheap):
    a1_0 = np.polyfit(G, x, 1)[0] if np.ptp(G) > 0 else 0.0
    a0_0 = np.mean(x) - a1_0 * np.mean(G)
    ls0 = max(np.log(max(np.std(x - (a0_0 + a1_0 * G)), 1e-6)), -1.9)
    bounds = [(None, None), (None, None), (-2, 5), (-4, 4)]
    cv_list = [1, 5] if cheap else [0.2, 0.5, 1, 2, 5, 10, 20]
    best_x, best_f = None, np.inf
    for cv in cv_list:
        r = _minimize(_pn_nll, [a0_0, a1_0, ls0, np.log(cv)], args=(x, G), method="L-BFGS-B",
                     bounds=bounds, options=dict(maxiter=500))
        if np.isfinite(r.fun) and r.fun < best_f:
            best_x, best_f = r.x, r.fun
    if best_x is None:
        return None
    mu0, mu1, ls, lc = best_x
    return dict(mu0=mu0, mu1=mu1, scale=np.exp(ls), shape=np.clip(np.exp(lc), 0.018, 55), nll=best_f)


_FIT_FNS = {"gev": _fit_gev, "skewnorm": _fit_skewnorm, "powernorm": _fit_powernorm}
_CDF_FNS = {"gev": lambda z, s: genextreme.cdf(z, -s), "skewnorm": lambda z, s: skewnorm.cdf(z, s),
           "powernorm": lambda z, s: powernorm.cdf(z, s)}


def _pit_mae(u):
    n = len(u)
    u_sorted = np.sort(u)
    p_ranks = (np.arange(1, n + 1) - 0.5) / n
    return float(np.mean(np.abs(u_sorted - p_ranks)))


def decide_family_and_fit_all_sources(sources_data, min_pts=MIN_PTS_PER_MODEL):
    """
    Event-level (not per-source) distribution decision, verified directly
    (see project history: clear-majority, exact-tie, and insufficient-data
    cases all checked before relying on this).

    PASS 1 (cheap): every source casts a vote for whichever family gives
    the lowest pit_mae on a fast, 2-start fit. Sources with fewer than
    min_pts points cast no vote and are excluded entirely (never silently
    defaulted).

    DECISION: plurality wins (most votes; NOT required to exceed 50%).
    Tie-break: among tied families, the one with the lower MEAN cheap
    pit_mae across its own voters. agreement_frac = votes_for_winner /
    total_voting_sources; is_majority = agreement_frac > 0.5 (strict).

    PASS 2 (proper): every voting source gets a full multi-start fit of
    the SAME, shared winning family -- never its own individual pick --
    so no event ever mixes families across sources.

    Returns (per_source_rows, event_summary), or (None, None) if no
    source had enough data to vote at all. Each row in per_source_rows
    keeps `own_cheap_vote` (that source's own preference) alongside
    `final_distribution` (the shared family actually used) -- these can
    and do differ.
    """
    cheap_votes = {}
    for source, (x, G) in sources_data.items():
        if len(x) < min_pts:
            continue
        scores = {}
        for dist_key, fitfn in _FIT_FNS.items():
            try:
                fit0 = fitfn(x, G, cheap=True)
                if fit0 is None:
                    continue
                z0 = np.sort((x - (fit0["mu0"] + fit0["mu1"] * G)) / fit0["scale"])
                u0 = _CDF_FNS[dist_key](z0, fit0["shape"])
                if np.all(np.isfinite(u0)):
                    scores[dist_key] = _pit_mae(u0)
            except Exception:
                continue
        if scores:
            voted = min(scores, key=scores.get)
            cheap_votes[source] = (voted, scores)

    if not cheap_votes:
        return None, None

    vote_counts = {}
    for _, (voted, _) in cheap_votes.items():
        vote_counts[voted] = vote_counts.get(voted, 0) + 1
    max_votes = max(vote_counts.values())
    tied_families = [f for f, c in vote_counts.items() if c == max_votes]

    if len(tied_families) == 1:
        winner = tied_families[0]
    else:
        mean_mae = {}
        for fam in tied_families:
            maes = [scores[fam] for _, (voted, scores) in cheap_votes.items() if voted == fam]
            mean_mae[fam] = np.mean(maes)
        winner = min(mean_mae, key=mean_mae.get)

    n_total_votes = len(cheap_votes)
    agreement_frac = vote_counts[winner] / n_total_votes
    is_majority = agreement_frac > 0.5

    event_summary = dict(final_distribution=winner, agreement_frac=agreement_frac,
                         is_majority=is_majority, n_votes_total=n_total_votes,
                         vote_counts=dict(vote_counts))

    per_source_rows = []
    for source, (voted, scores) in cheap_votes.items():
        x, G = sources_data[source]
        # RESTORED (was missing from an earlier pass -- caught on audit):
        # scores holds the cheap-screen pit_mae for ALL three candidate
        # families, not just the winner's. Discarding everything but the
        # winning family's name means reconsidering the tie-break rule,
        # the vote threshold, or which family "almost won" would require
        # rerunning the entire cheap-screen step from scratch. Saving all
        # three costs nothing extra (already computed) and keeps that
        # option open.
        cheap_pit_mae_fields = {f"own_cheap_pit_mae_{fam}": scores.get(fam, np.nan) for fam in _FIT_FNS}
        proper_fit = _FIT_FNS[winner](x, G, cheap=False)
        if proper_fit is None:
            per_source_rows.append(dict(source=source, own_cheap_vote=voted,
                                        final_distribution=winner, n_points=len(x), fit_ok=False,
                                        **cheap_pit_mae_fields))
            continue
        per_source_rows.append(dict(
            source=source, own_cheap_vote=voted, final_distribution=winner,
            mu0=proper_fit["mu0"], mu1=proper_fit["mu1"], scale=proper_fit["scale"],
            shape=proper_fit["shape"], nll=proper_fit["nll"], n_fit=len(x),
            n_points=len(x), fit_ok=True, **cheap_pit_mae_fields,
        ))
    return per_source_rows, event_summary


def _summarize_metric_fit(sources_data, metric, min_pts=MIN_PTS_PER_MODEL):
    """Runs decide_family_and_fit_all_sources for one metric and splits the
    result into (era5_fields_for_main_result, per_model_rows,
    event_summary_fields_for_main_result). Handles the all-sources-excluded
    case (returns NaN/None fields, fit_ok=False, empty per_model_rows)."""
    per_source_rows, event_summary = decide_family_and_fit_all_sources(sources_data, min_pts=min_pts)

    era5_fields = {
        f"{metric}_distribution": None, f"{metric}_mu0": np.nan, f"{metric}_mu1": np.nan,
        f"{metric}_scale": np.nan, f"{metric}_shape": np.nan, f"{metric}_nll": np.nan,
        f"{metric}_own_cheap_vote": None, f"{metric}_fit_ok": False,
        f"{metric}_agreement_frac": np.nan, f"{metric}_is_majority": None,
        f"{metric}_n_votes_total": 0,
        f"{metric}_own_cheap_pit_mae_gev": np.nan, f"{metric}_own_cheap_pit_mae_skewnorm": np.nan,
        f"{metric}_own_cheap_pit_mae_powernorm": np.nan,
    }
    per_model_rows = []
    if per_source_rows is None:
        return era5_fields, per_model_rows

    era5_fields[f"{metric}_agreement_frac"] = event_summary["agreement_frac"]
    era5_fields[f"{metric}_is_majority"] = event_summary["is_majority"]
    era5_fields[f"{metric}_n_votes_total"] = event_summary["n_votes_total"]

    for row in per_source_rows:
        if row["source"] == "ERA5":
            era5_fields[f"{metric}_distribution"] = row["final_distribution"]
            era5_fields[f"{metric}_own_cheap_vote"] = row["own_cheap_vote"]
            era5_fields[f"{metric}_fit_ok"] = row["fit_ok"]
            for fam in ("gev", "skewnorm", "powernorm"):
                era5_fields[f"{metric}_own_cheap_pit_mae_{fam}"] = row.get(f"own_cheap_pit_mae_{fam}", np.nan)
            if row["fit_ok"]:
                era5_fields[f"{metric}_mu0"] = row["mu0"]
                era5_fields[f"{metric}_mu1"] = row["mu1"]
                era5_fields[f"{metric}_scale"] = row["scale"]
                era5_fields[f"{metric}_shape"] = row["shape"]
                era5_fields[f"{metric}_nll"] = row["nll"]
        else:
            per_model_rows.append(dict(metric=metric, model=row["source"],
                                       own_cheap_vote=row["own_cheap_vote"],
                                       final_distribution=row["final_distribution"],
                                       own_cheap_pit_mae_gev=row.get("own_cheap_pit_mae_gev", np.nan),
                                       own_cheap_pit_mae_skewnorm=row.get("own_cheap_pit_mae_skewnorm", np.nan),
                                       own_cheap_pit_mae_powernorm=row.get("own_cheap_pit_mae_powernorm", np.nan),
                                       mu0=row.get("mu0", np.nan), mu1=row.get("mu1", np.nan),
                                       scale=row.get("scale", np.nan), shape=row.get("shape", np.nan),
                                       nll=row.get("nll", np.nan), n_points=row["n_points"],
                                       fit_ok=row["fit_ok"]))
    return era5_fields, per_model_rows


def fit_event_gevs(task):
    """
    Phase B: for HV (and RMT, if FIT_RMT_GLOBAL), decide one shared
    distribution family across ALL sources (ERA5 + every model) via
    cheap-screen-then-plurality-vote, then proper-refit every source with
    that same family. Replaces the old GEV-only, per-source-independent
    fitting entirely -- see decide_family_and_fit_all_sources() docstring
    for the full method and what was verified before relying on it.

    Returns (main_result_dict, per_model_rows), same tuple shape as
    before. per_model_rows now carries own_cheap_vote/final_distribution/
    generic scale,shape instead of GEV-specific sig,xi.
    """
    if "error" in task and task["error"]:
        return task, []

    base  = task["base"]
    obs_G = task["obs_G"]

    sources_hv = {"ERA5": (task["ann_hv"], task["G_hv"])}
    if MEMBER_INDEX_TO_MODEL:
        sources_hv.update(_split_by_model(task["bk_hv_x"], task["bk_hv_G"],
                                          task["bk_hv_mem"], MEMBER_INDEX_TO_MODEL))
    hv_era5_fields, hv_permodel_rows = _summarize_metric_fit(sources_hv, "hv")

    rmt_era5_fields, rmt_permodel_rows = {}, []
    if FIT_RMT_GLOBAL:
        sources_rmt = {"ERA5": (task["ann_rmt"], task["G_rmt"])}
        if MEMBER_INDEX_TO_MODEL:
            sources_rmt.update(_split_by_model(task["bk_rmt_x"], task["bk_rmt_G"],
                                               task["bk_rmt_mem"], MEMBER_INDEX_TO_MODEL))
        rmt_era5_fields, rmt_permodel_rows = _summarize_metric_fit(sources_rmt, "rmt")

    per_model_rows = [dict(label=base["label"], **r) for r in hv_permodel_rows + rmt_permodel_rows]

    main_result = {
        **base,
        # These stay HV_SCALE-divided, matching ann_hv_pad -- NOT
        # multiplied back to raw units. (Self-correction: an earlier pass
        # of this rewrite left the old `* HV_SCALE` multiplication in
        # place despite the stated intent to remove it -- caught on
        # re-review before this was shipped. This is the exact bug
        # documented several turns earlier; fixing it here for real.)
        "evt_hv_val":  task["evt_hv_val"]  if np.isfinite(task["evt_hv_val"])  else np.nan,
        "evt_rmt_val": task["evt_rmt_val"] if np.isfinite(task["evt_rmt_val"]) else np.nan,
        "evt_hv_val_mod":  task["evt_hv_val_mod"]  if np.isfinite(task["evt_hv_val_mod"])  else np.nan,
        "evt_rmt_val_mod": task["evt_rmt_val_mod"] if np.isfinite(task["evt_rmt_val_mod"]) else np.nan,
        **hv_era5_fields,
        **rmt_era5_fields,
        # pad arrays (pass straight through from Phase A) -- HV and RMT only
        "ann_hv_pad":       task["ann_hv_pad"],
        "ann_rmt_pad":      task["ann_rmt_pad"],
        "gmst_hv_pad":      task["gmst_hv_pad"],
        "gmst_rmt_pad":     task["gmst_rmt_pad"],
        "ann_hv_mod_pad":   task["ann_hv_mod_pad"],
        "gmst_hv_mod_pad":  task["gmst_hv_mod_pad"],
        "ann_rmt_mod_pad":  task["ann_rmt_mod_pad"],
        "gmst_rmt_mod_pad": task["gmst_rmt_mod_pad"],
        "mem_hv_mod_pad":   task["mem_hv_mod_pad"],
        "yr_hv_mod_pad":    task["yr_hv_mod_pad"],
        "mem_rmt_mod_pad":  task["mem_rmt_mod_pad"],
        "yr_rmt_mod_pad":   task["yr_rmt_mod_pad"],
        # Placeholder pass-through -- see extract_event_series() for why
        # these must exist (save_outputs()'s unconditional dependency).
        "ann_ahv_pad":      task["ann_ahv_pad"],
        "gmst_ahv_pad":     task["gmst_ahv_pad"],
        "ann_ahv_mod_pad":  task["ann_ahv_mod_pad"],
        "gmst_ahv_mod_pad": task["gmst_ahv_mod_pad"],
        "mem_ahv_mod_pad":  task["mem_ahv_mod_pad"],
        "yr_ahv_mod_pad":   task["yr_ahv_mod_pad"],
    }
    return main_result, per_model_rows


# ══════════════════════════════════════════════════════════════════════════════
# PER-REGION SAVE
# ══════════════════════════════════════════════════════════════════════════════

def save_region_outputs(region_results, region_id, out_dir):
    """
    Save ALL fields -- scalars AND the padded annual-max/GMST/model-series
    arrays -- for one region to out_dir/regions/region_<ID>.parquet.

    ← FIXED: this previously stripped every "_pad" field before saving,
    which meant the final merge step's `save_outputs()` call always saw
    zero records with "ann_hv_pad" present and its `if not nc_res: return`
    triggered immediately -- temporal_pooling_era5_results.nc was NEVER
    produced by this pipeline. Pad arrays are stored as numpy arrays per
    cell; pyarrow/parquet stores these as list-typed columns (all arrays
    here are fixed-length -- NPAD or MODEL_SERIES_PAD -- so this round-trips
    cleanly through read_parquet + np.stack in save_outputs()).

    Trade-off (explicitly accepted): each region parquet is now much larger
    (full per-event annual-max series for HV and RMT, ERA5 + pooled model),
    not just scalar summary columns.
    """
    region_dir = Path(out_dir) / "regions"
    region_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for r in region_results:
        row = {k: (np.asarray(v, dtype=np.float32) if k.endswith("_pad") else v)
               for k, v in r.items()}
        rows.append(row)

    df_out = pd.DataFrame(rows).set_index("label")
    pq = region_dir / f"region_{region_id:03d}.parquet"
    df_out.to_parquet(pq)
    print(f"  → {pq}  ({len(df_out):,} events, pad arrays included)")
    return pq


def save_region_permodel_outputs(all_permodel_rows, region_id, out_dir):
    """
    Save the per-model GEV fits for one region as a long-format table:
    one row per (event label, model, metric) -- NOT wide columns per model,
    since with ~25 contributing models x 3 metrics x 7 parameters that would
    be 500+ new columns per event, most of them irrelevant to any given
    analysis. Long format keeps this manageable and joins cleanly against
    the main region parquet on "label" when needed.
    """
    region_dir = Path(out_dir) / "regions_permodel"
    region_dir.mkdir(parents=True, exist_ok=True)
    if not all_permodel_rows:
        print(f"  (no per-model rows for region {region_id} -- "
              f"MEMBER_INDEX_TO_MODEL empty, or every event errored)")
        return None
    df_out = pd.DataFrame(all_permodel_rows)
    pq = region_dir / f"region_{region_id:03d}_permodel.parquet"
    df_out.to_parquet(pq, index=False)
    print(f"  → {pq}  ({len(df_out):,} (event, model, metric) rows)")
    return pq


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--models", nargs="+", default=[MODEL_NAME],
                   help="One or more CMIP6 model names to pool (default: %(default)s)")
    p.add_argument("--regions", nargs="+", type=int, default=None,
                   help="AR6 region IDs to process. If omitted, all non-ocean "
                        "regions are processed.")
    p.add_argument("--all-events", action="store_true", default=False,
                   help="Process ALL events per region (ignore N_PER_REGION cap).")
    p.add_argument("--gev-workers", type=int, default=1,
                   help="Parallel processes for GEV fitting (default: 1 = serial).")
    p.add_argument("--out-dir", type=str, default=None,
                   help=f"Output directory (default: {_DEFAULT_OUT_DIR})")
    p.add_argument("--n-per-region", type=int, default=N_PER_REGION,
                   help=f"Events per region when --all-events is not set "
                        f"(default: {N_PER_REGION})")
    p.add_argument("--fit-rmt", action="store_true", default=False,
                   help="Also run the cheap-screen/plurality-vote/proper-fit "
                        "distribution logic for RMT, not just HV. RMT's raw "
                        "series (bbox, weights, daily/annual, event values) "
                        "are ALWAYS extracted regardless of this flag -- this "
                        "only controls whether a distribution gets fit to it.")
    p.add_argument("--target-member", type=str, nargs="+", default=list(TARGET_MEMBER_PREFERENCE),
                   help=f"Ordered preference list of ensemble members; each model uses the FIRST "
                        f"one it provides -- one member per model, never pooled across members "
                        f"(default: %(default)s). A model with none of them is skipped with an "
                        f"explicit warning.")
    return p.parse_args()


def main():
    args = parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else _DEFAULT_OUT_DIR
    n_per   = args.n_per_region
    t_total = time.time()

    model_label = "+".join(args.models)
    print("=" * 70)
    print(f"  temporal_pooling_scalable.py")
    print(f"  Models        : {model_label}")
    print(f"  Target member : {' then '.join(args.target_member)} (first available per model)")
    print(f"  All events    : {args.all_events}")
    print(f"  GEV workers   : {args.gev_workers}")
    print(f"  Fit RMT       : {args.fit_rmt}  (RMT series always extracted regardless)")
    print(f"  Regions       : {args.regions or 'all non-ocean'}")
    print(f"  Output dir    : {out_dir}")
    print("=" * 70)

    global FIT_RMT_GLOBAL
    FIT_RMT_GLOBAL = args.fit_rmt

    # ── ERA5 GMST ──────────────────────────────────────────────────────────────
    gmst_era5 = compute_era5_gmst()

    # ── Multi-model discovery + GMST caches ────────────────────────────────────
    combined_model_info = discover_all_models(args.models, target_member=args.target_member)
    if not combined_model_info:
        raise SystemExit("No model members found — check CMIP6NG_DIR, model names, "
                         "and --target-member.")

    # Member-index -> model-name lookup, built ONCE, before any
    # ProcessPoolExecutor is created (forked workers on Linux inherit this
    # module-level global automatically at fork time -- default
    # multiprocessing start method here). Order matches combined_model_info's
    # own key insertion order exactly, which is the SAME order
    # model_backup_series() (in the base script) uses to assign each pooled
    # point's member-index in the first place -- see that function's
    # docstring. This is what makes mem_*_mod_pad and bk_*_mem interpretable
    # as "which model did this point come from", going forward.
    global MEMBER_INDEX_TO_MODEL
    MEMBER_INDEX_TO_MODEL = [key.split("/")[0] for key in combined_model_info.keys()]
    out_dir.mkdir(parents=True, exist_ok=True)
    lookup_path = out_dir / "member_index_to_model.csv"
    pd.DataFrame({"member_index": range(len(MEMBER_INDEX_TO_MODEL)),
                 "member_key": list(combined_model_info.keys()),
                 "model": MEMBER_INDEX_TO_MODEL}).to_csv(lookup_path, index=False)
    print(f"Saved member-index -> model lookup ({len(MEMBER_INDEX_TO_MODEL)} members) "
          f"-> {lookup_path}")

    print(f"\nOpening {len(combined_model_info)} member dataset(s)...")
    model_handles = combined_model_handles(combined_model_info)

    # ── Catalogue ──────────────────────────────────────────────────────────────
    df, AR6 = load_catalogue()

    # ── Labeled file ───────────────────────────────────────────────────────────
    print("Opening flood-fill labeled file (lazy)...")
    import xarray as xr
    ds_lab = xr.open_dataset(ERA5_FLOODFILL_LABELED_FILE, use_cftime=True)
    v_lab  = next(v for v in ds_lab.data_vars if v != "time_bnds")
    da_lab = ds_lab[v_lab].transpose("time", "lat", "lon")
    exc_lat = da_lab.lat.values
    exc_lon = da_lab.lon.values

    # ── Region list ────────────────────────────────────────────────────────────
    available = sorted(df["ar6_region"].dropna().unique().astype(int))
    if args.regions is not None:
        regions_to_run = [r for r in args.regions if r in available]
    else:
        regions_to_run = [r for r in available if r not in REGIONS_SKIP]

    # ── Resume: skip already-done regions ──────────────────────────────────────
    region_dir = out_dir / "regions"
    done_regions = set()
    if region_dir.exists():
        for pq in region_dir.glob("region_*.parquet"):
            try:
                rid = int(pq.stem.split("_")[1])
                done_regions.add(rid)
            except (IndexError, ValueError):
                pass
    if done_regions:
        print(f"Resuming: {len(done_regions)} region(s) already done "
              f"({sorted(done_regions)})")
    regions_to_run = [r for r in regions_to_run if r not in done_regions]

    # ── Region loop ────────────────────────────────────────────────────────────
    for region_id in regions_to_run:
        df_reg = df[df["ar6_region"] == region_id].copy()
        if len(df_reg) == 0:
            continue

        if args.all_events:
            df_batch = df_reg.copy()
            df_batch["hv_quantile_region"] = df_batch["heat_volume"].rank(pct=True)
        else:
            # Temporarily override N_PER_REGION via the imported function
            import temporal_pooling_model_nonstationary as _base
            _orig = _base.N_PER_REGION
            _base.N_PER_REGION = n_per
            df_batch = select_events(df_reg)
            _base.N_PER_REGION = _orig

        n = len(df_batch)
        print(f"\n{'─'*70}")
        print(f"  Region {region_id:3d}  {AR6[region_id].abbrev:<8}  "
              f"{AR6[region_id].name}  ({n} events)")
        print(f"{'─'*70}")

        t_r = time.time()
        lat_min = df_batch["centroid_lat"].min() - 15
        lat_max = df_batch["centroid_lat"].max() + 15
        lon_min_360 = (df_batch["centroid_lon_plot"].min() - 15) % 360
        lon_max_360 = (df_batch["centroid_lon_plot"].max() + 15) % 360
        doy_min = max(1,   int(df_batch["start_date"].dt.dayofyear.min()) - SEASONAL_BUFFER + 1)
        doy_max = min(365, int((df_batch["start_date"].dt.dayofyear +
                                df_batch["duration_days"]).max()) + SEASONAL_BUFFER + 1)

        # union of the (circular) seasonal windows of all events in this batch:
        # ERA5 always uses it (windows may wrap over 31 Dec); the model cache
        # uses it only with MODEL_USE_EVENT_WINDOW, otherwise the legacy
        # [doy_min, doy_max] hull above (unchanged model behaviour).
        doy_mask = window_doy_mask(df_batch["start_date"].dt.dayofyear.values,
                                   df_batch["duration_days"].values,
                                   SEASONAL_BUFFER)
        try:
            anom = load_era5_anom_regional(lat_min, lat_max,
                                            lon_min_360, lon_max_360,
                                            doy_min, doy_max,
                                            doy_mask=doy_mask)
        except Exception as e:
            print(f"  ERROR loading ERA5 anomaly: {e}"); continue

        event_tidx, lab_cache, g2l = preload_labeled(df_batch, da_lab)

        try:
            model_region_cache = preload_model_region(
                combined_model_info, model_handles,
                lat_min, lat_max, lon_min_360, lon_max_360, doy_min, doy_max,
                doy_mask=doy_mask if MODEL_USE_EVENT_WINDOW else None)
        except Exception as e:
            print(f"  ERROR loading model region: {e}"); continue

        print(f"  Region setup: {time.time()-t_r:.1f}s")

        # ── Phase A: extract series (serial) ────────────────────────────────
        t_a = time.time()
        tasks = []
        n_a_err = 0
        for label, row in df_batch.iterrows():
            task = extract_event_series(
                row, anom, lab_cache, exc_lat, exc_lon,
                event_tidx, g2l, gmst_era5,
                combined_model_info, model_region_cache)
            task["_hv_quantile"] = float(df_batch.loc[label, "hv_quantile_region"])
            if task.get("error"):
                n_a_err += 1
            tasks.append(task)
        print(f"  Phase A (series): {time.time()-t_a:.1f}s  "
              f"({n_a_err} errors out of {n})")

        # ── Phase B: GEV fitting (optionally parallel) ───────────────────────
        t_b = time.time()
        if args.gev_workers > 1:
            with ProcessPoolExecutor(max_workers=args.gev_workers) as pool:
                phase_b_out = list(pool.map(fit_event_gevs, tasks,
                                            chunksize=max(1, n // (4 * args.gev_workers))))
        else:
            phase_b_out = [fit_event_gevs(t) for t in tasks]

        # fit_event_gevs() now returns (main_result, per_model_rows); errored
        # events return (dict, []) via the same tuple shape, so this unpacks
        # uniformly either way.
        region_results, permodel_lists = zip(*phase_b_out) if phase_b_out else ((), ())
        region_results = list(region_results)
        permodel_rows  = [row for rows in permodel_lists for row in rows]

        # Restore hv_quantile (lost through pickle round-trip if fields differ)
        for res, task in zip(region_results, tasks):
            res["hv_quantile_region"] = task["_hv_quantile"]

        n_ok = sum(1 for r in region_results if not r.get("error"))
        print(f"  Phase B (GEV fit): {time.time()-t_b:.1f}s  "
              f"({n_ok}/{n} ok, {args.gev_workers} worker(s), "
              f"{len(permodel_rows):,} per-model row(s))")

        save_region_outputs(region_results, region_id, out_dir)
        save_region_permodel_outputs(permodel_rows, region_id, out_dir)

        del model_region_cache, lab_cache, anom

    # ── Final combined save ────────────────────────────────────────────────────
    # Collect all region parquets and build the combined NC + parquet.
    all_pqs = sorted((out_dir / "regions").glob("region_*.parquet"))
    if all_pqs:
        dfs = [pd.read_parquet(p) for p in all_pqs]
        combined_df = pd.concat(dfs)
        print(f"\nCombined: {len(combined_df):,} events from "
              f"{len(all_pqs)} region file(s)")
        # Rebuild the list structure save_outputs expects. Pad-array columns
        # now round-trip through parquet as list-typed columns (see
        # save_region_outputs) -- save_outputs()'s own S() helper wraps each
        # value in np.asarray() before np.stack, so both plain numpy arrays
        # and the python lists parquet may hand back on read are fine.
        combined_records = combined_df.reset_index().to_dict("records")
        save_outputs(combined_records, out_dir,
                     model_name="+".join(args.models))
    else:
        print("No region outputs found — nothing to merge.")

    # ── Merge per-model outputs across regions ────────────────────────────────
    permodel_pqs = sorted((out_dir / "regions_permodel").glob("region_*_permodel.parquet"))
    if permodel_pqs:
        permodel_dfs = [pd.read_parquet(p) for p in permodel_pqs]
        combined_permodel = pd.concat(permodel_dfs, ignore_index=True)
        combined_permodel_path = out_dir / "temporal_pooling_era5_results_permodel.parquet"
        combined_permodel.to_parquet(combined_permodel_path, index=False)
        print(f"Combined per-model: {len(combined_permodel):,} (event, model, metric) rows "
              f"from {len(permodel_pqs)} region file(s) -> {combined_permodel_path}")
    else:
        print("No per-model region outputs found — nothing to merge "
              "(expected if MEMBER_INDEX_TO_MODEL was never populated).")

    ds_lab.close()
    close_model_member_datasets(model_handles)

    total_h = (time.time() - t_total) / 3600
    print(f"\n{'='*70}")
    print(f"  Done in {total_h:.2f} h  |  "
          f"Models: {model_label}  |  Output: {out_dir}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
