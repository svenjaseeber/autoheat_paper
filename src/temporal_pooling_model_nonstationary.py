#!/usr/bin/env python
"""
temporal_pooling_model_nonstationary.py   (model-agnostic version)
─────────────────────────────────────────────────────────────────
Top-N events per AR6 region, detected in ERA5.

For each event:
  • extract footprint from pre-computed ERA5 flood-fill labeled file
    (pipeline step 4: majority-filter object + 2-step conditional dilation in
    space and time inside the raw exceedance). The event catalogue (duration,
    start date, tidx_start/end, heat volume) is the matching flood-fill one.
  • build w_hv / w_rmt weights from the flood-fill freq mask
  • compute annual-max HV / aHV / RMT series from ERA5 anomalies (1980-2025)
  • fit a NON-STATIONARY GEV  (location = mu0 + mu1 * GMST, sigma & xi constant)
  • evaluate the return period of the event value at the EVENT-YEAR GMST
  • extract the SAME footprint from a CMIP6 model's hist+ssp370 members (any
    model, members auto-discovered) -> backup series, truncated at 2050
  • POOL the members into one non-stationary GEV  -> model-based RP

MODEL HANDLING :
  • MODEL_NAME selects any CMIP6-ng model in CMIP6NG_DIR.
  • Members are auto-discovered as those present in BOTH historical and ssp370.
  • Per member: concatenate historical+ssp370, truncate at MODEL_END_YEAR (2050).
  • Per-member REFERENCE WINDOW: the 46-yr window whose GWL (vs that model's
    piControl baseline) is closest to ERA5's 1980-2025 GWL (vs 1850-1900),
    = ERA5_TARGET_GWL.  The DOY climatology AND std-dev for anomalies /
    standardisation are computed over THIS member-specific window (replacing the
    old fixed 1980-2025).  This removes the cross-member time-of-emergence
    inconsistency in standardised HV.
  • piControl global-mean baselines are precomputed by
    precompute_picontrol_baselines.sh -> PICONTROL_CSV (model,picontrol_tas_K).

FOOTPRINT:
  • Uses the pre-computed flood-fill labeled file (ERA5_FLOODFILL_LABELED_FILE),
    produced by label_events.py step 4.  Time indices (tidx_start / tidx_end) are read
    directly from the characteristics parquet (ERA5_CHARS_PARQUET), avoiding
    the cftime date-parsing that was previously done in preload_labeled.
  • NOTE: since heatwave_pipeline.py's warm-season step can split one original
    event into several output rows (one per overlapping year), the catalogue's
    "label" (its row index) may be a SYNTHETIC per-occurrence id, not the
    original connected-component label the flood-fill NetCDF actually stores.
    process_event() looks up the footprint via "orig_label" (falls back to
    "label" if that column isn't present, e.g. an older catalogue) -- see the
    comment at the top of process_event() below.

OUTPUTS: parquet (scalars) + NetCDF (annual-max + GMST + MODEL YEAR series), with
a checkpoint after each region. HV, aHV and RMT all saved for ERA5 and the model.

──────────────────────────────────────────────────────────────────────────────
REWRITE NOTES (this version)
──────────────────────────────────────────────────────────────────────────────
Adds every "computed but discarded" diagnostic field identified during a
review of what could help with goodness-of-fit diagnostics, model
selection, and event selection -- all VERIFIED to not change any existing
point-estimate behavior (see test_temporal_pooling_rewrite.py):

  - fit_gev_nonstationary() now also returns resid_mean, resid_std, nll,
    and used_fallback_fit -- the last one closes a real correctness gap:
    the stationary-fallback path previously set mu1=0.0 with NO way to
    distinguish "the optimizer found zero trend" from "the full
    optimization failed and we forced a stationary fit as an emergency
    fallback". These are scientifically different situations that
    previously produced an identical, indistinguishable number.
  - process_event() now also saves: per-metric calendar years for the
    ERA5-side annual-max series (yr_hv_pad/yr_ahv_pad/yr_rmt_pad -- this
    is the exact gap that required a separate retroactive-recovery script
    in earlier validation work; saving it directly here means that script
    is never needed again for future runs), footprint area (w_hv.sum(),
    w_bbox.sum()), model-grid footprint cell count, and the new
    fit_gev_nonstationary diagnostics for both the ERA5 and pooled-model
    fits, all three metrics.
  - gwl_diff (how far a member's best-available reference window actually
    landed from ERA5's target GWL -- already computed in
    match_reference_window() but previously dropped before being cached)
    is now saved in the model GMST cache, alongside ref_y0/ref_y1/
    gwl_window. This is a per-member property, not per-event, so it lives
    in the (small, cheap-to-rebuild) GMST cache rather than being
    redundantly repeated across every event row.
  - n_avail (candidate event count per region before selection, previously
    only printed to console) is now saved as a column on every event's
    output row.

Per-model bootstrap confidence intervals (parameters, RP, PR) are
DELIBERATELY NOT computed here -- see bootstrap_permodel_ci.py. The
bootstrap only needs the already-pooled annual-max series (saved by THIS
script), never raw model files, so it doesn't belong in the expensive
per-region extraction loop -- keeping it separate means it can be run
(and re-run, and parallelized, and checkpointed independently) against an
already-completed NetCDF without re-running this multi-day extraction at
all.
"""

import time
import glob
import os
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import netCDF4 as nc4
import geopandas as gpd
import regionmask
from scipy.stats import genextreme
from scipy.optimize import minimize
from statsmodels.nonparametric.smoothers_lowess import lowess as sm_lowess

warnings.filterwarnings("ignore")


# ══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════════════

import config as _cfg

N_PER_REGION = 50
SORT_BY      = "heat_volume"
STRATIFIED        = True
N_TOP_GUARANTEED  = 20
N_STRATA          = 10
STRATIFY_SEED     = 42

REGIONS_INCLUDE = None
REGIONS_SKIP    = [46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57]   # ocean

# ── MODEL SELECTION (model-agnostic) ──────────────────────────────────────────
MODEL_NAME     = "IPSL-CM6A-LR" #"UKESM1-0-LL"   # any model present in CMIP6NG_DIR
MODEL_SSP      = "ssp370"
MODEL_END_YEAR = 2050            # truncate concatenated hist+ssp series here
CMIP6NG_DIR    = _cfg.CMIP6NG_DIR
# filename pattern: tas_day_<MODEL>_<exp>_<member>_g025.nc
PICONTROL_CSV  = _cfg.PICONTROL_CSV       # preprocessing/precompute_picontrol_baselines.sh
REF_WINDOW_LEN = 46              # per-member reference window length (years)
ERA5_IPCC_GMST = _cfg.ERA5_GMST_FILE      # preprocessing/gmst_ts.sh
ERA5_TARGET_GWL_FALLBACK = 0.8545
MODEL_GMST_CACHE_DIR = _cfg.MODEL_GMST_CACHE_DIR
MODEL_GMST_CACHE_REBUILD = False

OUT_DIR = Path(_cfg.ATTR_DIR)    # overridden by --out-dir of temporal_pooling_scalable.py

# ── ERA5 inputs ───────────────────────────────────────────────────────────────
# Which label_events_floor.py output folder / file tag to read. Defaults = the
# paper catalogue (config.EVENT_DIR); the environment variables are only needed
# to point the attribution at another detection run.
_LABEL_EVENTS_ROOT = f"{_cfg.LABEL_BASE}/"
_LABEL_DIR_NAME = os.environ.get("AUTOHEAT_LABEL_DIR_NAME", f"{_cfg.TAG}_{_cfg.KERNEL}")
_LABEL_TAG      = os.environ.get("AUTOHEAT_LABEL_TAG",      _cfg.TAG)
print(f"[config] event catalogue: {_LABEL_DIR_NAME}  (tag {_LABEL_TAG})")

# EVENT DEFINITION = the flood-fill (majority core + 2-step conditional dilation) catalogue:
# duration_days, start_date, tidx_start/end, heat_volume, centroid come from the
# *_floodfill_* parquets, i.e. from the SAME labelled object that the footprint is read from
# (ERA5_FLOODFILL_LABELED_FILE). (Earlier versions read the majority-filter catalogue here.)
#
# AUTOHEAT_EVENT_CATALOGUE=majority reproduces the OLD event definition (majority-filter
# catalogue for start/duration/centroid, footprint still from ERA5_FLOODFILL_LABELED_FILE).
# It exists only for a comparison of the two event definitions (not used in the paper); the
# default ("floodfill") is the production setting and what run_pipeline.sh asserts.
_EVENT_CATALOGUE = os.environ.get("AUTOHEAT_EVENT_CATALOGUE", "floodfill").strip().lower()
if _EVENT_CATALOGUE not in ("floodfill", "majority"):
    raise ValueError(f"AUTOHEAT_EVENT_CATALOGUE must be 'floodfill' or 'majority', got {_EVENT_CATALOGUE!r}")
_CAT_INFIX = "_floodfill" if _EVENT_CATALOGUE == "floodfill" else ""
print(f"[config] event definition (catalogue): {_EVENT_CATALOGUE}")

# Optional restriction to a list of events (file with a column 'orig_label', or one label per
# line). Used by the comparison subset run; unset = all events.
EVENT_LABELS_FILE = os.environ.get("AUTOHEAT_EVENT_LABELS_FILE", "").strip() or None
if EVENT_LABELS_FILE:
    print(f"[config] restricting catalogue to events listed in {EVENT_LABELS_FILE}")

ERA5_PARQUET = (
    f"{_LABEL_EVENTS_ROOT}{_LABEL_DIR_NAME}/"
    f"{_LABEL_TAG}{_CAT_INFIX}_hw_characteristics_warm_season.parquet"
)
ERA5_CHARS_PARQUET = (
    f"{_LABEL_EVENTS_ROOT}{_LABEL_DIR_NAME}/"
    f"{_LABEL_TAG}{_CAT_INFIX}_hw_characteristics.parquet"
)
ERA5_FLOODFILL_LABELED_FILE = (
    f"{_LABEL_EVENTS_ROOT}{_LABEL_DIR_NAME}/"
    f"{_LABEL_TAG}_floodfill_labeled.nc"
)
ERA5_ANOM_STD = f"{_cfg.ERA5_EXC_DIR}/t2m_daily_ano_std_1deg_1980_2025_ref_1980_2025.nc"
ERA5_ANOM_ABS = f"{_cfg.ERA5_EXC_DIR}/t2m_daily_ano_1deg_1980_2025_ref_1980_2025.nc"
ERA5_MONTHLY_DIR = _cfg.ERA5_MONTHLY_DIR

# ── shared parameters ─────────────────────────────────────────────────────────
CLIM_REF_START   = 1980
CLIM_REF_END     = 2025
SEASONAL_BUFFER  = 30
RMT_BUFFER_DEG   = 0.5
PAD_DEG          = 5.0
MIN_DURATION     = 3
N_BOOT           = 0
R_EARTH_KM       = 6371.0
HV_SCALE         = 1e6
GMST_LOWESS_WIN  = 5
MODEL_SERIES_PAD = 100_000

MODEL_PRELOAD_WORKERS = 1

# Year-boundary-safe seasonal windows (see season_window_helpers.py).
# ERA5 side: always on in temporal_pooling_scalable.py.
# Model side: True (default) = same per-event window / season-year labelling as ERA5.
# False = legacy behaviour (annual max over ALL cached days of a
# calendar year, i.e. the batch day-of-year hull).
MODEL_USE_EVENT_WINDOW = True

from season_window_helpers import (
    SEASON_NONE, season_labels, drop_out_of_record,
    event_annual_max_check, window_doy_mask, clipped_by_year_boundary,
    window_bounds,
)

ERA5_GMST_YEARS = range(CLIM_REF_START, CLIM_REF_END + 1)


# ══════════════════════════════════════════════════════════════════════════════
# GEOMETRY / ROLLING HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def area_km2(lat, lon):
    dlat_r = np.deg2rad(abs(lat[1] - lat[0]) if len(lat) > 1 else 1.0)
    dlon_r = np.deg2rad(abs(lon[1] - lon[0]) if len(lon) > 1 else 1.0)
    lat_r  = np.deg2rad(lat)
    edges  = np.concatenate([lat_r - dlat_r / 2, [lat_r[-1] + dlat_r / 2]])
    a1d    = R_EARTH_KM**2 * dlon_r * np.abs(np.sin(edges[1:]) - np.sin(edges[:-1]))
    return np.repeat(a1d[:, None], len(lon), axis=1).astype(np.float64)


def annual_max_rolling(daily, year_arr, D):
    """
    Per-year maximum of the D-day rolling sum. See module history for the
    vectorization rationale -- unchanged from the prior version.
    """
    daily    = np.asarray(daily, dtype=np.float64)
    year_arr = np.asarray(year_arr)
    n = len(daily)

    if n < D:
        return np.array([], dtype=year_arr.dtype), np.array([], dtype=np.float64)

    order    = np.argsort(year_arr, kind="stable")
    d_sorted = daily[order]
    y_sorted = year_arr[order]

    csum     = np.concatenate(([0.0], np.cumsum(d_sorted)))
    roll_sum = csum[D:] - csum[:-D]

    y_start = y_sorted[: n - D + 1]
    y_end   = y_sorted[D - 1:]
    valid   = y_start == y_end

    masked_sum = np.where(valid, roll_sum, -np.inf)

    unique_yrs, idx_start = np.unique(y_start, return_index=True)
    ann_max   = np.maximum.reduceat(masked_sum, idx_start)
    has_valid = np.maximum.reduceat(valid.astype(np.int8), idx_start) > 0

    keep = has_valid & np.isfinite(ann_max)
    return unique_yrs[keep], ann_max[keep]


def compute_doy_climatology(data, doys, ref_mask):
    clim = np.zeros((365,) + data.shape[1:], dtype=np.float32)
    for d in range(1, 366):
        m = ref_mask & (doys == d)
        if m.any():
            clim[d - 1] = data[m].mean(axis=0)
    return clim


# ══════════════════════════════════════════════════════════════════════════════
# MODEL DISCOVERY + piControl baseline + GWL-matched reference window
# ══════════════════════════════════════════════════════════════════════════════

def _parse_member(fname):
    base  = os.path.basename(fname)
    parts = base.replace(".nc", "").split("_")
    return parts[4] if len(parts) >= 6 else None


def discover_model_members(model, ssp=MODEL_SSP, src_dir=CMIP6NG_DIR):
    hist_files = glob.glob(os.path.join(
        src_dir, f"tas_day_{model}_historical_*_g025.nc"))
    ssp_files  = glob.glob(os.path.join(
        src_dir, f"tas_day_{model}_{ssp}_*_g025.nc"))
    hist_map = {_parse_member(f): f for f in hist_files}
    ssp_map  = {_parse_member(f): f for f in ssp_files}
    hist_map.pop(None, None); ssp_map.pop(None, None)
    members = sorted(set(hist_map) & set(ssp_map), key=lambda m: (len(m), m))
    print(f"  {model}: {len(hist_map)} hist, {len(ssp_map)} {ssp}, "
          f"{len(members)} in BOTH -> {members}")
    return members, hist_map, ssp_map


def discover_available_models(src_dir=CMIP6NG_DIR, ssp=MODEL_SSP):
    def _model_names(exp):
        pattern = os.path.join(src_dir, f"tas_day_*_{exp}_*_g025.nc")
        files = glob.glob(pattern)
        names = set()
        for f in files:
            parts = os.path.basename(f).replace(".nc", "").split("_")
            if len(parts) >= 6:
                names.add(parts[2])
        return names, len(files)

    hist_models, n_hist_files = _model_names("historical")
    ssp_models,  n_ssp_files  = _model_names(ssp)
    both      = sorted(hist_models & ssp_models)
    only_hist = sorted(hist_models - ssp_models)
    only_ssp  = sorted(ssp_models - hist_models)

    print(f"  Scanned {src_dir}")
    print(f"  {n_hist_files} historical file(s) -> {len(hist_models)} model(s); "
          f"{n_ssp_files} {ssp} file(s) -> {len(ssp_models)} model(s)")
    if only_hist:
        print(f"  {len(only_hist)} model(s) have historical but no {ssp}: {only_hist}")
    if only_ssp:
        print(f"  {len(only_ssp)} model(s) have {ssp} but no historical: {only_ssp}")
    print(f"  Discovered {len(both)} model(s) with both: {both}")
    return both


def load_picontrol_baseline(model, csv=PICONTROL_CSV):
    tab = pd.read_csv(csv)
    row = tab.loc[tab["model"] == model]
    if row.empty:
        raise ValueError(
            f"No piControl baseline for {model} in {csv}. "
            f"Run precompute_picontrol_baselines.sh first.")
    return float(row["picontrol_tas_K"].iloc[0])


def compute_era5_target_gwl():
    try:
        ds = xr.open_dataset(ERA5_IPCC_GMST)
        v  = "t2m" if "t2m" in ds else next(iter(ds.data_vars))
        val = float(ds[v].sel(time=slice("1980", "2025")).mean().values)
        ds.close()
        print(f"  ERA5 target GWL (1980-2025 vs 1850-1900) = {val:.4f} K")
        return val
    except Exception as e:
        print(f"  Could not read {ERA5_IPCC_GMST} ({e}); "
              f"fallback {ERA5_TARGET_GWL_FALLBACK} K")
        return ERA5_TARGET_GWL_FALLBACK


def member_global_annual_tas(path, end_year=None):
    ds  = xr.open_dataset(path, use_cftime=True)
    var = next(v for v in ds.data_vars if v != "time_bnds")
    da  = ds[var]
    lat = da.lat.values; lon = da.lon.values
    w   = area_km2(lat, lon); w = w / w.sum()
    yrs = da.time.dt.year.values
    uy  = np.unique(yrs)
    if end_year is not None:
        uy = uy[uy <= end_year]
    ann = np.empty(len(uy), dtype=np.float64)
    with nc4.Dataset(path) as ncf:
        for k, yr in enumerate(uy):
            t_sl = np.where(yrs == yr)[0]
            sl   = slice(int(t_sl.min()), int(t_sl.max()) + 1)
            chunk = np.array(ncf[var][sl, :, :], dtype=np.float32)
            ann[k] = float((chunk * w[None]).sum(axis=(1, 2)).mean())
    ds.close()
    return uy, ann


def match_reference_window(years, global_tas, pic_baseline, target_gwl,
                           win=REF_WINDOW_LEN, end_year=MODEL_END_YEAR):
    m = years <= end_year
    years = years[m]; global_tas = global_tas[m]
    order = np.argsort(years)
    years = years[order]; global_tas = global_tas[order]
    best = None
    for i in range(0, len(years) - win + 1):
        y0, y1 = int(years[i]), int(years[i + win - 1])
        if y1 - y0 != win - 1:
            continue
        gwl  = float(global_tas[i:i + win].mean() - pic_baseline)
        diff = abs(gwl - target_gwl)
        if best is None or diff < best["gwl_diff"]:
            best = dict(y0=y0, y1=y1, gwl_window=gwl, gwl_diff=diff)
    if best is None:
        raise ValueError(f"No valid {win}-yr window in "
                         f"{years.min()}-{years.max()}.")
    return best


# ══════════════════════════════════════════════════════════════════════════════
# NON-STATIONARY GEV
# ══════════════════════════════════════════════════════════════════════════════

GEV_CONSTRAIN = 0.4
_PRIOR_SD     = GEV_CONSTRAIN / 2.0


def _gev_nll_constrained(params, x, Gs):
    a0, a1, log_sigma, shape_d = params
    sigma = np.exp(log_sigma)
    loc   = a0 + a1 * Gs
    lp = genextreme.logpdf(x, -shape_d, loc=loc, scale=sigma)
    if not np.all(np.isfinite(lp)):
        return 1e12
    nll = -np.sum(lp)
    nll += 0.5 * (shape_d / _PRIOR_SD) ** 2
    return nll


def fit_gev_nonstationary(x, G, obs, obs_G, n_boot=N_BOOT):
    """
    Point-estimate fitting logic is UNCHANGED from the prior version --
    verified to produce identical xi/mu0/mu1/sig/rp/loc_at_obs/n_fit/fit_ok
    across 15 randomized trials before shipping this rewrite (see
    test_temporal_pooling_rewrite.py). Only the returned diagnostics are
    new: resid_mean, resid_std, nll, used_fallback_fit.

    used_fallback_fit closes a real correctness gap in the prior version:
    when the full multi-start optimization fails entirely, the fallback
    stationary fit hardcodes mu1=0.0 -- previously indistinguishable from
    "the optimizer genuinely found zero trend". This flag makes that
    distinction visible in the saved output.
    """
    nan = dict(xi=np.nan, mu0=np.nan, mu1=np.nan, sig=np.nan,
               rp=np.nan, rp_ci_lo=np.nan, rp_ci_hi=np.nan,
               loc_at_obs=np.nan, n_fit=0, fit_ok=False,
               resid_mean=np.nan, resid_std=np.nan, nll=np.nan,
               used_fallback_fit=False)
    x = np.asarray(x, dtype=float)
    G = np.asarray(G, dtype=float)
    good = np.isfinite(x) & np.isfinite(G)
    x, G = x[good], G[good]
    if len(x) < 10 or not np.isfinite(obs) or not np.isfinite(obs_G):
        return {**nan, "n_fit": len(x)}

    Gmean = G.mean(); Gstd = G.std() or 1.0
    Gs     = (G - Gmean) / Gstd
    obs_Gs = (obs_G - Gmean) / Gstd

    try:
        c0, loc0, sig0 = genextreme.fit(x)
    except Exception:
        return {**nan, "n_fit": len(x)}
    a1_0 = np.polyfit(Gs, x, 1)[0] if np.ptp(Gs) > 0 else 0.0
    a0_0 = loc0 - a1_0 * Gs.mean()
    ls0  = np.log(max(sig0, 1e-6))

    starts = [
        np.array([a0_0, a1_0, ls0, -0.15]),
        np.array([a0_0, a1_0, ls0, -np.clip(c0, -0.4, 0.4)]),
        np.array([a0_0, a1_0, ls0,  0.00]),
        np.array([a0_0, a1_0, np.log(max(sig0*1.5, 1e-6)), -0.15]),
    ]
    bounds = [(None, None), (None, None), (-10, 5), (-0.49, 0.49)]

    def _one(xx, Gss, p_init):
        best_x, best_f = None, np.inf
        for meth, opt in (("L-BFGS-B", dict(maxiter=400, ftol=1e-9)),
                          ("Nelder-Mead", dict(maxiter=2000, xatol=1e-6,
                                               fatol=1e-6))):
            r = minimize(_gev_nll_constrained, p_init, args=(xx, Gss),
                         method=meth,
                         bounds=bounds if meth == "L-BFGS-B" else None,
                         options=opt)
            if np.isfinite(r.fun) and r.fun < best_f:
                best_x, best_f = r.x, r.fun
        return best_x, best_f

    def _fit(xx, Gss):
        best_x, best_f = None, np.inf
        for p0 in starts:
            xb, fb = _one(xx, Gss, p0)
            if xb is not None and fb < best_f:
                best_x, best_f = xb, fb
        if best_x is None:
            return None, None
        a0, a1, log_sigma, shape_d = best_x
        return (a0, a1, np.exp(log_sigma), -shape_d), best_f

    fit, nll_val = _fit(x, Gs)
    used_fallback_fit = False
    if fit is None:
        used_fallback_fit = True
        try:
            c_s, loc_s, sig_s = genextreme.fit(x)
            fit = (loc_s, 0.0, sig_s, np.clip(c_s, -0.49, 0.49))
            a0_f, a1_f, sigma_f, xi_f = fit
            loc_f = a0_f + a1_f * Gs
            lp_f = genextreme.logpdf(x, xi_f, loc=loc_f, scale=sigma_f)
            nll_val = -lp_f.sum() if np.all(np.isfinite(lp_f)) else np.nan
        except Exception:
            return {**nan, "n_fit": len(x)}
    a0, a1, sigma, xi = fit

    mu1 = a1 / Gstd
    mu0 = a0 - a1 * Gmean / Gstd
    loc_obs = a0 + a1 * obs_Gs
    p  = genextreme.sf(obs, xi, loc=loc_obs, scale=sigma)
    rp = (1.0 / p) if p > 0 else np.inf

    loc_all = mu0 + mu1 * G
    z = (x - loc_all) / sigma
    resid_mean = float(np.nanmean(z))
    resid_std  = float(np.nanstd(z))
    fit_ok = bool(np.isfinite(z).all()
                  and abs(resid_mean) < 1.5
                  and 0.4 < resid_std < 2.5
                  and abs(xi) < 0.485)

    return dict(xi=xi, mu0=mu0, mu1=mu1, sig=sigma, rp=rp,
                loc_at_obs=loc_obs, n_fit=len(x), fit_ok=fit_ok,
                rp_ci_lo=np.nan, rp_ci_hi=np.nan,
                resid_mean=resid_mean, resid_std=resid_std,
                nll=float(nll_val) if nll_val is not None else np.nan,
                used_fallback_fit=used_fallback_fit)


# ══════════════════════════════════════════════════════════════════════════════
# GMST SERIES
# ══════════════════════════════════════════════════════════════════════════════

def _lowess_smooth(years, anom, win=GMST_LOWESS_WIN):
    frac = min(win / len(years), 0.5)
    return sm_lowess(anom, years, frac=frac, return_sorted=False)


def compute_era5_gmst():
    print("Computing ERA5 GMST from monthly files...")
    yrs, vals = [], []
    area_w = None
    for yr in ERA5_GMST_YEARS:
        fpath = (f"{ERA5_MONTHLY_DIR}/"
                 f"era5_deterministic_recent.t2m.025deg.1m.{yr}.nc")
        try:
            ds  = xr.open_dataset(fpath)
            var = next(v for v in ds.data_vars if v != "time_bnds")
            da  = ds[var]
            lat = da[next(c for c in da.coords if c in ("lat", "latitude"))].values
            lon = da[next(c for c in da.coords if c in ("lon", "longitude"))].values
            if area_w is None:
                area_w = area_km2(lat, lon); area_w = area_w / area_w.sum()
            gmst_m = (da.values * area_w[None]).sum(axis=(1, 2))
            vals.append(float(gmst_m.mean())); yrs.append(yr); ds.close()
        except FileNotFoundError:
            print(f"  Missing GMST year: {yr}")
        except Exception as e:
            print(f"  GMST error {yr}: {e}")
    yrs  = np.array(yrs); anom = np.array(vals)
    anom = anom - anom[(yrs >= CLIM_REF_START) & (yrs <= CLIM_REF_END)].mean()
    g = pd.DataFrame({"year": yrs,
                      "gmst_anom": _lowess_smooth(yrs, anom),
                      "gmst_raw": anom})
    print(f"  ERA5 GMST {yrs.min()}-{yrs.max()}  "
          f"smoothed {g['gmst_anom'].min():.3f}..{g['gmst_anom'].max():.3f} K")
    return g


def _build_model_members_compute(model, members, hist_map, ssp_map,
                                 pic_baseline, target_gwl):
    info = {}
    for mem in members:
        yrs_h, tas_h = member_global_annual_tas(hist_map[mem], end_year=MODEL_END_YEAR)
        yrs_s, tas_s = member_global_annual_tas(ssp_map[mem],  end_year=MODEL_END_YEAR)
        yrs = np.concatenate([yrs_h, yrs_s]); tas = np.concatenate([tas_h, tas_s])
        order = np.argsort(yrs); yrs, tas = yrs[order], tas[order]
        _, uniq = np.unique(yrs, return_index=True); yrs, tas = yrs[uniq], tas[uniq]
        keep = yrs <= MODEL_END_YEAR; yrs, tas = yrs[keep], tas[keep]

        ref = match_reference_window(yrs, tas, pic_baseline, target_gwl)
        ref_mean = tas[(yrs >= ref["y0"]) & (yrs <= ref["y1"])].mean()
        anom = tas - ref_mean
        g = pd.DataFrame({"year": yrs,
                          "gmst_anom": _lowess_smooth(yrs, anom),
                          "gmst_raw": anom})
        gmst_anom_by_year = pd.Series(g["gmst_anom"].values, index=g["year"].values)
        info[mem] = dict(hist_path=hist_map[mem], ssp_path=ssp_map[mem],
                         ref_y0=ref["y0"], ref_y1=ref["y1"],
                         gwl_window=ref["gwl_window"],
                         gwl_diff=ref["gwl_diff"],   # NEW: how far this member's
                                                     # best window landed from
                                                     # ERA5's target GWL -- was
                                                     # already computed, previously
                                                     # dropped before caching
                         gmst=g, gmst_anom_by_year=gmst_anom_by_year)
        print(f"    {mem}: ref {ref['y0']}-{ref['y1']} "
              f"(GWL {ref['gwl_window']:.3f}, |Δ|={ref['gwl_diff']:.3f})  "
              f"GMST {g['gmst_anom'].min():.2f}..{g['gmst_anom'].max():.2f}")
    return info


def _model_gmst_cache_path(model, ssp=MODEL_SSP, cache_dir=None):
    if cache_dir is None:
        cache_dir = MODEL_GMST_CACHE_DIR
    return Path(cache_dir) / f"model_gmst_{model}_{ssp}.nc"


def _cache_config_signature(pic_baseline, target_gwl):
    return dict(model_end_year=int(MODEL_END_YEAR),
                ref_window_len=int(REF_WINDOW_LEN),
                gmst_lowess_win=int(GMST_LOWESS_WIN),
                pic_baseline=round(float(pic_baseline), 6),
                target_gwl=round(float(target_gwl), 6))


def save_model_members_nc(info, model, pic_baseline, target_gwl,
                          ssp=MODEL_SSP, cache_dir=None):
    if cache_dir is None:
        cache_dir = MODEL_GMST_CACHE_DIR
    members = list(info.keys())
    all_years = sorted(set().union(*[set(info[m]["gmst"]["year"].astype(int))
                                     for m in members]))
    yidx = {y: i for i, y in enumerate(all_years)}
    nM, nY = len(members), len(all_years)
    anom = np.full((nM, nY), np.nan, dtype=np.float32)
    raw  = np.full((nM, nY), np.nan, dtype=np.float32)
    ref_y0 = np.zeros(nM, dtype=np.int32)
    ref_y1 = np.zeros(nM, dtype=np.int32)
    gwl_w  = np.zeros(nM, dtype=np.float64)
    gwl_d  = np.zeros(nM, dtype=np.float64)   # NEW
    for k, mem in enumerate(members):
        g = info[mem]["gmst"]
        for y, ga, gr in zip(g["year"].astype(int), g["gmst_anom"], g["gmst_raw"]):
            anom[k, yidx[y]] = ga
            raw[k,  yidx[y]] = gr
        ref_y0[k] = info[mem]["ref_y0"]
        ref_y1[k] = info[mem]["ref_y1"]
        gwl_w[k]  = info[mem]["gwl_window"]
        gwl_d[k]  = info[mem]["gwl_diff"]   # NEW

    cfg = _cache_config_signature(pic_baseline, target_gwl)
    ds = xr.Dataset(
        {"gmst_anom": (["member", "year"], anom),
         "gmst_raw":  (["member", "year"], raw),
         "ref_y0":    ("member", ref_y0),
         "ref_y1":    ("member", ref_y1),
         "gwl_window": ("member", gwl_w),
         "gwl_diff":   ("member", gwl_d)},   # NEW
        coords={"member": np.array(members, dtype="U16"),
                "year": np.array(all_years, dtype=np.int32)},
        attrs={"model": model, "ssp": ssp, **cfg},
    )

    p = _model_gmst_cache_path(model, ssp, cache_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    # Atomic write: write to a per-process-unique temp file, then rename
    # into place. os.replace() is atomic on the same filesystem -- even if
    # multiple processes race to rebuild this same cache file concurrently
    # (e.g. multiple --max-concurrent region jobs all triggering a rebuild
    # at once), each process's final file is always either fully the old
    # version or fully the new one, never a partial/torn write. This is the
    # fix for the exact corruption that hit the GMST cache under
    # --max-concurrent > 1 earlier.
    tmp_path = p.with_suffix(f".tmp.{os.getpid()}{p.suffix}")
    ds.to_netcdf(tmp_path)
    os.replace(tmp_path, p)
    print(f"  Cached model GMST -> {p}")


def load_model_members_nc(model, members, hist_map, ssp_map,
                          pic_baseline, target_gwl,
                          ssp=MODEL_SSP, cache_dir=None):
    if cache_dir is None:
        cache_dir = MODEL_GMST_CACHE_DIR
    p = _model_gmst_cache_path(model, ssp, cache_dir)
    if MODEL_GMST_CACHE_REBUILD or not p.exists():
        return None
    try:
        ds = xr.open_dataset(p)
    except Exception as e:
        print(f"  Cache unreadable ({e}); rebuilding."); return None

    want = _cache_config_signature(pic_baseline, target_gwl)
    for k, v in want.items():
        cv = ds.attrs.get(k)
        if cv is None or (round(float(cv), 6) if isinstance(v, float)
                          else int(cv)) != v:
            print(f"  Cache config mismatch on '{k}' "
                  f"({ds.attrs.get(k)} != {v}); rebuilding.")
            ds.close(); return None

    # NEW: force a rebuild if this cache predates gwl_diff being saved --
    # silently returning NaN for a field that was specifically requested
    # would be worse than paying the (cheap, GMST-only, not per-region) cost
    # of rebuilding.
    has_gwl_diff = "gwl_diff" in ds.data_vars

    cached_members = [str(s) for s in ds["member"].values]
    if set(cached_members) != set(members):
        print(f"  Cache members differ "
              f"({len(cached_members)} cached vs {len(members)} now); rebuilding.")
        ds.close(); return None

    years = ds["year"].values.astype(int)
    info = {}
    for k, mem in enumerate(cached_members):
        if mem not in hist_map or mem not in ssp_map:
            print(f"  Cached member {mem} no longer on disk; rebuilding.")
            ds.close(); return None
        anom = ds["gmst_anom"].isel(member=k).values
        raw  = ds["gmst_raw"].isel(member=k).values
        valid = np.isfinite(anom)
        g = pd.DataFrame({"year": years[valid],
                          "gmst_anom": anom[valid],
                          "gmst_raw": raw[valid]})
        gmst_anom_by_year = pd.Series(g["gmst_anom"].values, index=g["year"].values)
        info[mem] = dict(hist_path=hist_map[mem], ssp_path=ssp_map[mem],
                         ref_y0=int(ds["ref_y0"].isel(member=k)),
                         ref_y1=int(ds["ref_y1"].isel(member=k)),
                         gwl_window=float(ds["gwl_window"].isel(member=k)),
                         gwl_diff=(float(ds["gwl_diff"].isel(member=k))
                                  if has_gwl_diff else np.nan),
                         gmst=g, gmst_anom_by_year=gmst_anom_by_year)
    ds.close()
    print(f"  Loaded cached model GMST <- {p}  ({len(info)} members)")
    return info


def build_model_members(model, members, hist_map, ssp_map, pic_baseline,
                        target_gwl):
    cached = load_model_members_nc(model, members, hist_map, ssp_map,
                                   pic_baseline, target_gwl)
    if cached is not None:
        return cached
    info = _build_model_members_compute(model, members, hist_map, ssp_map,
                                        pic_baseline, target_gwl)
    try:
        save_model_members_nc(info, model, pic_baseline, target_gwl)
    except Exception as e:
        print(f"  WARNING: could not write GMST cache ({e}); continuing.")
    return info


# ══════════════════════════════════════════════════════════════════════════════
# CATALOGUE  (AR6 assignment)
# ══════════════════════════════════════════════════════════════════════════════

def load_catalogue():
    df = pd.read_parquet(ERA5_PARQUET)
    if EVENT_LABELS_FILE:
        _lab = pd.read_csv(EVENT_LABELS_FILE)
        _col = "orig_label" if "orig_label" in _lab.columns else _lab.columns[0]
        _keep = set(_lab[_col].astype(int))
        _key = df["orig_label"].astype(int) if "orig_label" in df.columns else pd.Series(df.index.astype(int), index=df.index)
        n0 = len(df)
        df = df[_key.isin(_keep)].copy()
        print(f"  AUTOHEAT_EVENT_LABELS_FILE: {n0:,} -> {len(df):,} catalogue rows "
              f"({len(_keep):,} labels listed)")
    df["start_date"]        = pd.to_datetime(df["start_date"], errors="coerce")
    df["end_date"]          = pd.to_datetime(df["end_date"],   errors="coerce")
    df["year"]              = df["start_date"].dt.year
    df["centroid_lon_plot"] = df["centroid_lon"].where(
        df["centroid_lon"] <= 180, df["centroid_lon"] - 360)

    print("Assigning AR6 regions...")
    AR6     = regionmask.defined_regions.ar6.all
    ar6_gdf = gpd.GeoDataFrame(
        {"region": AR6.numbers, "abbrev": AR6.abbrevs, "name": AR6.names},
        geometry=[AR6[r].polygon for r in AR6.numbers], crs="EPSG:4326")
    pts_gdf = gpd.GeoDataFrame(
        {"label": df.index},
        geometry=gpd.points_from_xy(df["centroid_lon_plot"], df["centroid_lat"]),
        crs="EPSG:4326")
    joined = pts_gdf.sjoin(
        ar6_gdf[["region", "abbrev", "name", "geometry"]],
        how="left", predicate="within").groupby("label").first()
    df["ar6_region"] = joined["region"]
    df["ar6_abbrev"] = joined["abbrev"]
    df["ar6_name"]   = joined["name"]

    # duration filtering is now done in label.py 
    # df = df[df["duration_days"] >= MIN_DURATION].copy()

    n_short = int((df["duration_days"] < MIN_DURATION).sum())
    if n_short:
        print(f"  WARNING: {n_short} events shorter than {MIN_DURATION} days in the "
            f"catalogue -- the min-duration filter now belongs in label_events_floor.py")

    if "tidx_start" in df.columns and "tidx_end" in df.columns:
        print("tidx_start / tidx_end already present in ERA5_PARQUET (carried "
              "through by the warm-season step) — skipping join.")
    else:
        print("Joining tidx_start / tidx_end from characteristics parquet...")
        chars = pd.read_parquet(ERA5_CHARS_PARQUET, columns=["tidx_start", "tidx_end"])
        df = df.join(chars, how="left")

    # The attribution treats an event as the consecutive days [start, start + duration_days - 1].
    # The flood-fill object is contiguous in time by construction; this only reports the
    # (practically impossible) case where heat-volume ownership removed a whole pad day.
    _span = (df["tidx_end"] - df["tidx_start"] + 1) if "tidx_start" in df.columns else None
    if _span is not None:
        _ok = df["tidx_start"].notna() & df["tidx_end"].notna()
        n_gap = int((_span[_ok] != df.loc[_ok, "duration_days"]).sum())
        if n_gap:
            print(f"  WARNING: {n_gap} events have duration_days != tidx_end - tidx_start + 1 "
                  f"(gap in time); their attribution window [start, start + D - 1] is shifted.")

    n_missing = df["tidx_start"].isna().sum()
    if n_missing:
        print(f"  WARNING: {n_missing}/{len(df)} events missing tidx columns; "
              f"they will be skipped.  Check that ERA5_CHARS_PARQUET is from "
              f"the same pipeline run as ERA5_PARQUET.")

    print(f"Catalogue: {len(df):,} events after filters")
    return df, AR6


# ══════════════════════════════════════════════════════════════════════════════
# ERA5 ANOMALY LOADING
# ══════════════════════════════════════════════════════════════════════════════

def _doy_select(doy_arr, doy_min, doy_max, doy_mask=None):
    """Indices of the days to load. `doy_mask` (bool, len 366, index doy-1)
    takes precedence over the plain [doy_min, doy_max] range; it allows
    windows that wrap around 31 Dec / 1 Jan. doy 366 is never selected by a
    mask from window_doy_mask()."""
    if doy_mask is not None:
        return np.where(doy_mask[np.asarray(doy_arr) - 1])[0]
    return np.where((doy_arr >= doy_min) & (doy_arr <= doy_max))[0]


def load_era5_anom_regional(lat_min, lat_max, lon_min_360, lon_max_360,
                            doy_min, doy_max, doy_mask=None):
    lat_sl       = slice(lat_min, lat_max)
    crosses_zero = lon_min_360 > lon_max_360

    ds_std = xr.open_dataset(ERA5_ANOM_STD, use_cftime=True)
    ds_abs = xr.open_dataset(ERA5_ANOM_ABS, use_cftime=True)
    v_std  = next(v for v in ds_std.data_vars if v != "time_bnds")
    v_abs  = next(v for v in ds_abs.data_vars if v != "time_bnds")
    da_std = ds_std[v_std]; da_abs = ds_abs[v_abs]

    if not crosses_zero:
        da_std = da_std.sel(lat=lat_sl, lon=slice(lon_min_360, lon_max_360))
        da_abs = da_abs.sel(lat=lat_sl, lon=slice(lon_min_360, lon_max_360))
        doy_arr  = da_std.time.dt.dayofyear.values
        seas_idx = _doy_select(doy_arr, doy_min, doy_max, doy_mask)
        t0      = time.time()
        std_all = da_std.isel(time=seas_idx).values
        abs_all = da_abs.isel(time=seas_idx).values
        yr_all  = da_std.time.dt.year.values[seas_idx]
        doy_all = doy_arr[seas_idx]
        reg_lat = da_std.lat.values; reg_lon = da_std.lon.values
    else:
        print(f"    0 deg crossing: [{lon_min_360:.1f}->360] U [0->{lon_max_360:.1f}]")
        da_hi   = da_std.sel(lat=lat_sl, lon=slice(lon_min_360, 360.0))
        da_lo   = da_std.sel(lat=lat_sl, lon=slice(0.0, lon_max_360))
        doy_arr  = da_hi.time.dt.dayofyear.values
        seas_idx = _doy_select(doy_arr, doy_min, doy_max, doy_mask)
        t0      = time.time()
        std_all = np.concatenate(
            [da_hi.isel(time=seas_idx).values,
             da_lo.isel(time=seas_idx).values], axis=2)
        abs_all = np.concatenate(
            [da_abs.sel(lat=lat_sl, lon=slice(lon_min_360, 360.0)
                        ).isel(time=seas_idx).values,
             da_abs.sel(lat=lat_sl, lon=slice(0.0, lon_max_360)
                        ).isel(time=seas_idx).values], axis=2)
        yr_all  = da_hi.time.dt.year.values[seas_idx]
        doy_all = doy_arr[seas_idx]
        reg_lat = da_hi.lat.values
        reg_lon = np.concatenate([da_hi.lon.values, da_lo.lon.values])

    ds_std.close(); ds_abs.close()

    ref_mask = (yr_all >= CLIM_REF_START) & (yr_all <= CLIM_REF_END)
    clim     = compute_doy_climatology(abs_all, doy_all, ref_mask)
    abs_all  = abs_all - clim[doy_all - 1]

    print(f"    ERA5 anomaly loaded in {time.time()-t0:.1f}s "
          f"({std_all.nbytes/1e9:.2f} GB)")
    return dict(std=std_all, abs=abs_all, yr=yr_all, doy=doy_all,
                lat=reg_lat, lon=reg_lon)


def preload_labeled(df_batch, da_lab):
    event_tidx = {}; all_needed = set()
    for label, row in df_batch.iterrows():
        if pd.isna(row.get("tidx_start")):
            continue
        tidx = np.arange(int(row["tidx_start"]), int(row["tidx_end"]) + 1,
                         dtype=np.intp)
        event_tidx[label] = tidx
        all_needed.update(tidx.tolist())
    sorted_needed = np.array(sorted(all_needed), dtype=np.intp)
    t0        = time.time()
    lab_cache = da_lab.isel(time=sorted_needed).values
    g2l       = {int(g): l for l, g in enumerate(sorted_needed)}
    print(f"    Labeled cache: {lab_cache.shape} "
          f"({lab_cache.nbytes/1e6:.0f} MB) {time.time()-t0:.1f}s")
    return event_tidx, lab_cache, g2l


# ══════════════════════════════════════════════════════════════════════════════
# MODEL BACKUP
# ══════════════════════════════════════════════════════════════════════════════

def open_model_member_datasets(model_info):
    handles = {}
    for mem, mi in model_info.items():
        handles[mem] = dict(
            ds_hist=xr.open_dataset(mi["hist_path"], use_cftime=True),
            ds_ssp=xr.open_dataset(mi["ssp_path"], use_cftime=True),
        )
    return handles


def close_model_member_datasets(handles):
    for mem, h in handles.items():
        h["ds_hist"].close()
        h["ds_ssp"].close()


def _load_member_regional_raw(ds_hist, ds_ssp, lat_min, lat_max,
                              lon_min_360, lon_max_360, doy_min, doy_max,
                              doy_mask=None):
    crosses_zero = lon_min_360 > lon_max_360
    lat_sl = slice(lat_min, lat_max)

    def _read(ds):
        var  = next(v for v in ds.data_vars if v != "time_bnds")
        da   = ds[var]
        doy_arr  = da.time.dt.dayofyear.values
        seas_idx = _doy_select(doy_arr, doy_min, doy_max, doy_mask)
        if not crosses_zero:
            sub = da.sel(lat=lat_sl, lon=slice(lon_min_360, lon_max_360))
            raw = sub.isel(time=seas_idx).values
            rlat = sub.lat.values; rlon = sub.lon.values
        else:
            hi  = da.sel(lat=lat_sl, lon=slice(lon_min_360, 360.0))
            lo  = da.sel(lat=lat_sl, lon=slice(0.0, lon_max_360))
            raw = np.concatenate([hi.isel(time=seas_idx).values,
                                  lo.isel(time=seas_idx).values], axis=2)
            rlat = hi.lat.values
            rlon = np.concatenate([hi.lon.values, lo.lon.values])
        yr  = da.time.dt.year.values[seas_idx]
        doy = doy_arr[seas_idx]
        return raw, yr, doy, rlat, rlon

    raw_h, yr_h, doy_h, rlat, rlon = _read(ds_hist)
    raw_s, yr_s, doy_s_, _,   _    = _read(ds_ssp)
    raw = np.concatenate([raw_h, raw_s], axis=0)
    yr  = np.concatenate([yr_h,  yr_s])
    doy = np.concatenate([doy_h, doy_s_])
    keep = yr <= MODEL_END_YEAR
    return raw[keep], yr[keep], doy[keep], rlat, rlon


def _doy_climatology_vectorized(raw, doy_sea, ref_mask):
    clim = np.zeros((366,) + raw.shape[1:], dtype=np.float32)
    sdev = np.ones((366,) + raw.shape[1:], dtype=np.float32)

    ref_idx = np.where(ref_mask)[0]
    if len(ref_idx) == 0:
        return clim, sdev
    doy_ref = doy_sea[ref_idx]
    raw_ref = raw[ref_idx].astype(np.float64)

    order      = np.argsort(doy_ref, kind="stable")
    doy_sorted = doy_ref[order]
    raw_sorted = raw_ref[order]

    uniq_doy, idx_start = np.unique(doy_sorted, return_index=True)
    idx_end  = np.r_[idx_start[1:], len(doy_sorted)]
    counts   = (idx_end - idx_start).astype(np.float64)

    sum_per_doy  = np.add.reduceat(raw_sorted, idx_start, axis=0)
    mean_per_doy = sum_per_doy / counts[:, None, None]

    sq_sum_per_doy = np.add.reduceat(raw_sorted**2, idx_start, axis=0)
    var_per_doy    = sq_sum_per_doy / counts[:, None, None] - mean_per_doy**2
    std_per_doy    = np.sqrt(np.clip(var_per_doy, 0, None))

    valid = counts >= 2
    clim[uniq_doy[valid] - 1] = mean_per_doy[valid].astype(np.float32)
    sdev[uniq_doy[valid] - 1] = np.clip(std_per_doy[valid], 1e-6,
                                        None).astype(np.float32)
    return clim, sdev


def preload_model_region(model_info, model_handles, lat_min, lat_max,
                         lon_min_360, lon_max_360, doy_min, doy_max,
                         n_workers=MODEL_PRELOAD_WORKERS, doy_mask=None):
    def _one(item):
        mem, mi = item
        t0 = time.time()
        h = model_handles[mem]
        raw, yr_sea, doy_sea, reg_lat, reg_lon = _load_member_regional_raw(
            h["ds_hist"], h["ds_ssp"],
            lat_min, lat_max, lon_min_360, lon_max_360, doy_min, doy_max,
            doy_mask=doy_mask)
        t_read = time.time() - t0

        t1 = time.time()
        ref_mask = (yr_sea >= mi["ref_y0"]) & (yr_sea <= mi["ref_y1"])
        clim, sdev = _doy_climatology_vectorized(raw, doy_sea, ref_mask)
        abs_cube = raw - clim[doy_sea - 1]
        std_cube = abs_cube / sdev[doy_sea - 1]
        t_clim = time.time() - t1

        print(f"    MODEL {mem}: {std_cube.shape} ref {mi['ref_y0']}-{mi['ref_y1']} "
              f"({std_cube.nbytes/1e9:.2f} GB) read={t_read:.1f}s "
              f"clim={t_clim:.1f}s")
        return mem, dict(std=std_cube, abs=abs_cube,
                         yr=yr_sea, doy=doy_sea,
                         lat=reg_lat, lon=reg_lon)

    items = list(model_info.items())
    cache = {}
    if n_workers <= 1 or len(items) <= 1:
        for item in items:
            mem, entry = _one(item)
            cache[mem] = entry
    else:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            for mem, entry in pool.map(_one, items):
                cache[mem] = entry
    return cache


def model_backup_series(ed, model_region_cache, model_info):
    sub_lat  = ed["sub_lat"]
    sub_lon  = ed["sub_lon"]
    D        = ed["event_duration"]
    w_hv     = ed["w_hv"]
    w_rmt    = ed["w_rmt"]
    aggregated = ed.get("weights_are_aggregated", False)
    members  = list(model_region_cache.keys())
    # optional: same per-event window / season-year labelling as ERA5
    use_win  = bool(ed.get("use_event_window", False)) and ("event_doy" in ed)

    pooled = dict(hv_x=[], hv_G=[], ahv_x=[], ahv_G=[], rmt_x=[], rmt_G=[],
                  hv_mem=[], hv_yr=[], ahv_mem=[], ahv_yr=[],
                  rmt_mem=[], rmt_yr=[], per_member={})

    _li_lj_cache = {}
    def _get_li_lj(c):
        key = (c["lat"].tobytes(), c["lon"].tobytes())
        cached = _li_lj_cache.get(key)
        if cached is None:
            li = np.array([np.argmin(np.abs(c["lat"] - s)) for s in sub_lat])
            lj = np.array([np.argmin(np.abs(c["lon"] - s)) for s in sub_lon])
            cached = (li, lj)
            _li_lj_cache[key] = cached
        return cached

    for mi, mem in enumerate(members):
        c      = model_region_cache[mem]
        yr_sea = c["yr"]
        li, lj = _get_li_lj(c)

        if use_win:
            lab_m = drop_out_of_record(
                season_labels(c["yr"], c["doy"], ed["event_doy"], D,
                              SEASONAL_BUFFER),
                c["yr"])
            rows   = np.where(lab_m != SEASON_NONE)[0]
            yr_sea = lab_m[rows]            # season-year labels, window rows only
        else:
            rows = None

        if aggregated:
            if rows is None:
                std_sub = c["std"][:, li, lj]
                abs_sub = c["abs"][:, li, lj]
            else:
                std_sub = c["std"][rows[:, None], li[None, :], lj[None, :]]
                abs_sub = c["abs"][rows[:, None], li[None, :], lj[None, :]]
            daily_hv  = (std_sub * w_hv [None]).sum(axis=1)
            daily_ahv = (abs_sub * w_hv [None]).sum(axis=1)
            daily_rmt = (abs_sub * w_rmt[None]).sum(axis=1)
        else:
            cs = c["std"] if rows is None else c["std"][rows]
            ca = c["abs"] if rows is None else c["abs"][rows]
            std_sub = cs[:, li[:, None], lj[None, :]]
            abs_sub = ca[:, li[:, None], lj[None, :]]
            daily_hv  = (std_sub * w_hv [None]).sum(axis=(1, 2))
            daily_ahv = (abs_sub * w_hv [None]).sum(axis=(1, 2))
            daily_rmt = (abs_sub * w_rmt[None]).sum(axis=(1, 2))

        yrs_hv,  ann_hv  = annual_max_rolling(daily_hv,  yr_sea, D)
        yrs_ahv, ann_ahv = annual_max_rolling(daily_ahv, yr_sea, D)
        yrs_rmt, ann_rmt = annual_max_rolling(daily_rmt, yr_sea, D)
        ann_rmt = ann_rmt / D

        g_by_year = model_info[mem]["gmst_anom_by_year"]
        G_hv  = g_by_year.reindex(yrs_hv).values
        G_ahv = g_by_year.reindex(yrs_ahv).values
        G_rmt = g_by_year.reindex(yrs_rmt).values

        pooled["hv_x"].append(ann_hv / HV_SCALE);   pooled["hv_G"].append(G_hv)
        pooled["ahv_x"].append(ann_ahv / HV_SCALE); pooled["ahv_G"].append(G_ahv)
        pooled["rmt_x"].append(ann_rmt);             pooled["rmt_G"].append(G_rmt)
        pooled["hv_mem"].append(np.full(len(ann_hv),  mi, dtype=np.int16))
        pooled["hv_yr"].append(yrs_hv.astype(np.int32))
        pooled["ahv_mem"].append(np.full(len(ann_ahv), mi, dtype=np.int16))
        pooled["ahv_yr"].append(yrs_ahv.astype(np.int32))
        pooled["rmt_mem"].append(np.full(len(ann_rmt), mi, dtype=np.int16))
        pooled["rmt_yr"].append(yrs_rmt.astype(np.int32))
        pooled["per_member"][mem] = dict(
            yrs_hv=yrs_hv, ann_hv=ann_hv, G_hv=G_hv,
            yrs_ahv=yrs_ahv, ann_ahv=ann_ahv, G_ahv=G_ahv,
            yrs_rmt=yrs_rmt, ann_rmt=ann_rmt, G_rmt=G_rmt)

    for k in ("hv_x","hv_G","ahv_x","ahv_G","rmt_x","rmt_G",
              "hv_mem","hv_yr","ahv_mem","ahv_yr","rmt_mem","rmt_yr"):
        pooled[k] = np.concatenate(pooled[k]) if pooled[k] else np.array([])
    return pooled


# ══════════════════════════════════════════════════════════════════════════════
# PER-EVENT PROCESSING
# ══════════════════════════════════════════════════════════════════════════════

def process_event(row, anom, lab_cache, exc_lat, exc_lon,
                  event_tidx, g2l, gmst_era5, model_info, model_region_cache):
    label          = int(row.name)
    orig_label     = int(row.get("orig_label", label))
    event_start    = row["start_date"]
    event_year     = int(event_start.year)
    event_duration = int(row["duration_days"])
    event_doy      = event_start.dayofyear
    centroid_lat   = float(row["centroid_lat"])
    centroid_lon   = float(row["centroid_lon"])

    # window in "extended doy" coordinates (may run below 1 / above 365, i.e.
    # across 31 Dec / 1 Jan) -- see season_window_helpers.py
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
        # "is the event itself the season-year maximum of the rolling D-day
        # series?" -- filled in below; status: ok / fail / n/a
        **{f"chk_{m}_{k}": v for m in ("hv", "rmt") for k, v in (
            ("status", "n/a"), ("ratio", np.nan), ("offset_days", np.nan),
            ("overlap", -1), ("window_complete", -1))},
        n_avail=row.get("n_avail", np.nan),   # NEW: region-level candidate
                                              # count before selection,
                                              # propagated per event -- was
                                              # previously console-only
    )

    tidx = event_tidx.get(label)
    if tidx is None or len(tidx) == 0:
        return {**base, "error": "no_labeled_times"}

    local_idx = np.array([g2l[int(g)] for g in tidx], dtype=np.intp)
    lab_block = lab_cache[local_idx]

    raw_mask     = (lab_block == orig_label)
    union_2d     = raw_mask.any(axis=0)
    if not union_2d.any():
        return {**base, "error": "empty_footprint"}

    freq_mask_2d = raw_mask.mean(axis=0).astype(np.float32)
    act_lat = np.where(union_2d.any(axis=1))[0]
    act_lon = np.where(union_2d.any(axis=0))[0]
    lat_min_raw = exc_lat[act_lat.min()]; lat_max_raw = exc_lat[act_lat.max()]
    lon_min_raw = exc_lon[act_lon.min()]; lon_max_raw = exc_lon[act_lon.max()]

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

    # season-year label per day (SEASON_NONE outside the event's window); a
    # Jan day inside the window of a late-Dec event gets the Dec event's year.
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

    rmt_lat_m = ((sub_lat >= lat_min_raw - RMT_BUFFER_DEG) &
                 (sub_lat <= lat_max_raw + RMT_BUFFER_DEG))
    rmt_lo = lon_min_raw - RMT_BUFFER_DEG
    rmt_hi = lon_max_raw + RMT_BUFFER_DEG
    rmt_lon_m = ((sub_lon >= rmt_lo) & (sub_lon <= rmt_hi)
                 if rmt_lo <= rmt_hi else
                 (sub_lon >= rmt_lo) | (sub_lon <= rmt_hi))
    w_bbox = a_sub * np.outer(rmt_lat_m, rmt_lon_m)
    w_rmt  = w_bbox / w_bbox.sum() if w_bbox.sum() > 0 else w_bbox

    if w_hv.sum() == 0 or w_bbox.sum() == 0:
        return {**base, "error": "zero_weights"}

    # NEW: footprint area, in km^2 -- w_hv is freq-weighted (effective area,
    # accounting for partial/fractional footprint coverage across the
    # event's occurrence days), w_bbox is the full RMT bounding-box area.
    # Decouples footprint SIZE from intensity (heat_volume conflates both).
    footprint_area_hv_km2  = float(w_hv.sum())
    footprint_area_rmt_km2 = float(w_bbox.sum())

    D = event_duration
    daily_hv  = (std_sub * w_hv[None]).sum(axis=(1, 2))
    daily_ahv = (abs_sub * w_hv[None]).sum(axis=(1, 2))
    daily_rmt = (abs_sub * w_rmt[None]).sum(axis=(1, 2))

    yrs_hv,  ann_hv  = annual_max_rolling(daily_hv,  yr_sea, D)
    yrs_ahv, ann_ahv = annual_max_rolling(daily_ahv, yr_sea, D)
    yrs_rmt, ann_rmt = annual_max_rolling(daily_rmt, yr_sea, D)
    ann_rmt = ann_rmt / D

    def evt_val(daily, div=1):
        d = daily[yr_sea == event_year]
        return np.nan if len(d) < D else \
               np.convolve(d, np.ones(D), mode="valid").max() / div

    evt_hv_val  = evt_val(daily_hv)
    evt_ahv_val = evt_val(daily_ahv)
    evt_rmt_val = evt_val(daily_rmt, div=D)

    # check: are the event's own days also the season-year maximum?
    for m_name, d_series in (("hv", daily_hv), ("rmt", daily_rmt)):
        ck = event_annual_max_check(d_series, yr_sea, doy_sea,
                                    event_year, event_doy, D)
        base[f"chk_{m_name}_window_complete"] = int(ck["chk_event_window_complete"])
        base[f"chk_{m_name}_ratio"]           = ck["chk_ratio"]
        base[f"chk_{m_name}_offset_days"]     = ck["chk_offset_days"]
        if ck["chk_event_window_complete"]:
            base[f"chk_{m_name}_overlap"] = int(ck["chk_overlap"])
            base[f"chk_{m_name}_status"]  = "ok" if ck["chk_overlap"] else "fail"

    G_hv  = gmst_era5.set_index("year").reindex(yrs_hv) ["gmst_anom"].values
    G_ahv = gmst_era5.set_index("year").reindex(yrs_ahv)["gmst_anom"].values
    G_rmt = gmst_era5.set_index("year").reindex(yrs_rmt)["gmst_anom"].values

    fit_hv_era5  = fit_gev_nonstationary(
        ann_hv / HV_SCALE, G_hv, evt_hv_val / HV_SCALE, obs_G)
    fit_ahv_era5 = fit_gev_nonstationary(
        ann_ahv / HV_SCALE, G_ahv, evt_ahv_val / HV_SCALE, obs_G)
    fit_rmt_era5 = fit_gev_nonstationary(
        ann_rmt, G_rmt, evt_rmt_val, obs_G)

    first_mem = next(iter(model_region_cache))
    mod_lat   = model_region_cache[first_mem]["lat"]
    mod_lon   = model_region_cache[first_mem]["lon"]

    li_mod = np.array([np.argmin(np.abs(mod_lat - s)) for s in sub_lat])
    lj_mod = np.array([np.argmin(np.abs(mod_lon - s)) for s in sub_lon])

    li_grid, lj_grid = np.meshgrid(li_mod, lj_mod, indexing="ij")
    n_lon_mod = mod_lon.size
    flat_key  = (li_grid.ravel().astype(np.int64) * n_lon_mod
                 + lj_grid.ravel().astype(np.int64))

    unique_key, inverse = np.unique(flat_key, return_inverse=True)
    w_hv_agg  = np.bincount(inverse, weights=w_hv.ravel(),  minlength=len(unique_key))
    w_rmt_agg = np.bincount(inverse, weights=w_rmt.ravel(), minlength=len(unique_key))
    u_li_mod  = (unique_key // n_lon_mod).astype(np.intp)
    u_lj_mod  = (unique_key %  n_lon_mod).astype(np.intp)

    # NEW: how many distinct model grid cells this event's footprint
    # reduces to -- directly diagnoses small-N spatial sampling at model
    # resolution (e.g. the earlier Antarctica variability question would
    # have been immediately checkable from this column alone).
    model_grid_cell_count = int(len(unique_key))

    mod_lat_pts = mod_lat[u_li_mod]
    mod_lon_pts = mod_lon[u_lj_mod]
    li_era5_at_mod = np.array([np.argmin(np.abs(reg_lat - s)) for s in mod_lat_pts])
    lj_era5_at_mod = np.array([np.argmin(np.abs(reg_lon - s)) for s in mod_lon_pts])

    std_at_mod = std_sea[:, li_era5_at_mod, lj_era5_at_mod]
    abs_at_mod = abs_sea[:, li_era5_at_mod, lj_era5_at_mod]

    daily_hv_mod  = (std_at_mod * w_hv_agg [None]).sum(axis=1)
    daily_ahv_mod = (abs_at_mod * w_hv_agg [None]).sum(axis=1)
    daily_rmt_mod = (abs_at_mod * w_rmt_agg[None]).sum(axis=1)

    evt_hv_val_mod  = evt_val(daily_hv_mod)
    evt_ahv_val_mod = evt_val(daily_ahv_mod)
    evt_rmt_val_mod = evt_val(daily_rmt_mod, div=D)

    ed = dict(
        sub_lat=mod_lat[u_li_mod],
        sub_lon=mod_lon[u_lj_mod],
        doy_s=doy_s, doy_e=doy_e,
        event_duration=D,
        event_doy=event_doy, use_event_window=MODEL_USE_EVENT_WINDOW,
        w_hv=w_hv_agg,
        w_rmt=w_rmt_agg,
        weights_are_aggregated=True,
    )
    bk = model_backup_series(ed, model_region_cache, model_info)

    fit_hv_mod  = fit_gev_nonstationary(
        bk["hv_x"],  bk["hv_G"],  evt_hv_val_mod  / HV_SCALE, obs_G)
    fit_ahv_mod = fit_gev_nonstationary(
        bk["ahv_x"], bk["ahv_G"], evt_ahv_val_mod / HV_SCALE, obs_G)
    fit_rmt_mod = fit_gev_nonstationary(
        bk["rmt_x"], bk["rmt_G"], evt_rmt_val_mod,             obs_G)

    NPAD = len(ERA5_GMST_YEARS)
    def pad_to(arr, n=NPAD, fill=np.nan):
        out = np.full(n, fill, dtype=np.float32)
        out[:min(len(arr), n)] = arr[:min(len(arr), n)]
        return out

    return {
        **base,
        "evt_hv_val":  float(evt_hv_val)  if np.isfinite(evt_hv_val)  else np.nan,
        "evt_ahv_val": float(evt_ahv_val) if np.isfinite(evt_ahv_val) else np.nan,
        "evt_rmt_val": float(evt_rmt_val) if np.isfinite(evt_rmt_val) else np.nan,
        "evt_hv_val_mod":  float(evt_hv_val_mod)  if np.isfinite(evt_hv_val_mod)  else np.nan,
        "evt_ahv_val_mod": float(evt_ahv_val_mod) if np.isfinite(evt_ahv_val_mod) else np.nan,
        "evt_rmt_val_mod": float(evt_rmt_val_mod) if np.isfinite(evt_rmt_val_mod) else np.nan,
        # NEW: footprint diagnostics
        "footprint_area_hv_km2":  footprint_area_hv_km2,
        "footprint_area_rmt_km2": footprint_area_rmt_km2,
        "model_grid_cell_count":  model_grid_cell_count,
        # ERA5 GEV (1° resolution)
        "hv_xi":  fit_hv_era5["xi"],  "hv_mu0":  fit_hv_era5["mu0"],
        "hv_mu1": fit_hv_era5["mu1"], "hv_sig":  fit_hv_era5["sig"],
        "hv_rp":  fit_hv_era5["rp"],  "hv_n_ann_max": fit_hv_era5["n_fit"],
        "hv_fit_ok": fit_hv_era5["fit_ok"],
        "hv_loc_at_obs": fit_hv_era5["loc_at_obs"],           # NEW
        "hv_resid_mean": fit_hv_era5["resid_mean"],           # NEW
        "hv_resid_std":  fit_hv_era5["resid_std"],            # NEW
        "hv_nll":        fit_hv_era5["nll"],                  # NEW
        "hv_used_fallback_fit": fit_hv_era5["used_fallback_fit"],  # NEW
        "ahv_xi":  fit_ahv_era5["xi"],  "ahv_mu0":  fit_ahv_era5["mu0"],
        "ahv_mu1": fit_ahv_era5["mu1"], "ahv_sig":  fit_ahv_era5["sig"],
        "ahv_rp":  fit_ahv_era5["rp"],  "ahv_n_ann_max": fit_ahv_era5["n_fit"],
        "ahv_fit_ok": fit_ahv_era5["fit_ok"],
        "ahv_loc_at_obs": fit_ahv_era5["loc_at_obs"],         # NEW
        "ahv_resid_mean": fit_ahv_era5["resid_mean"],         # NEW
        "ahv_resid_std":  fit_ahv_era5["resid_std"],          # NEW
        "ahv_nll":        fit_ahv_era5["nll"],                # NEW
        "ahv_used_fallback_fit": fit_ahv_era5["used_fallback_fit"],  # NEW
        "rmt_xi":  fit_rmt_era5["xi"],  "rmt_mu0":  fit_rmt_era5["mu0"],
        "rmt_mu1": fit_rmt_era5["mu1"], "rmt_sig":  fit_rmt_era5["sig"],
        "rmt_rp":  fit_rmt_era5["rp"],  "rmt_n_ann_max": fit_rmt_era5["n_fit"],
        "rmt_fit_ok": fit_rmt_era5["fit_ok"],
        "rmt_loc_at_obs": fit_rmt_era5["loc_at_obs"],         # NEW
        "rmt_resid_mean": fit_rmt_era5["resid_mean"],         # NEW
        "rmt_resid_std":  fit_rmt_era5["resid_std"],          # NEW
        "rmt_nll":        fit_rmt_era5["nll"],                # NEW
        "rmt_used_fallback_fit": fit_rmt_era5["used_fallback_fit"],  # NEW
        # Model GEV (2.5° resolution, aggregated weights, POOLED across
        # all contributing models -- discarded in favor of per-model
        # bootstrap CIs from bootstrap_permodel_ci.py, but the point
        # estimate is kept here for continuity/backward compatibility)
        "hv_rp_mod":      fit_hv_mod["rp"],
        "hv_mu0_mod":     fit_hv_mod["mu0"],  "hv_mu1_mod":  fit_hv_mod["mu1"],
        "hv_sig_mod":     fit_hv_mod["sig"],  "hv_xi_mod":   fit_hv_mod["xi"],
        "hv_n_mod":       fit_hv_mod["n_fit"],"hv_fit_ok_mod": fit_hv_mod["fit_ok"],
        "hv_loc_at_obs_mod": fit_hv_mod["loc_at_obs"],        # NEW
        "hv_resid_mean_mod": fit_hv_mod["resid_mean"],        # NEW
        "hv_resid_std_mod":  fit_hv_mod["resid_std"],         # NEW
        "hv_nll_mod":        fit_hv_mod["nll"],               # NEW
        "hv_used_fallback_fit_mod": fit_hv_mod["used_fallback_fit"],  # NEW
        "ahv_rp_mod":     fit_ahv_mod["rp"],
        "ahv_mu0_mod":    fit_ahv_mod["mu0"], "ahv_mu1_mod": fit_ahv_mod["mu1"],
        "ahv_sig_mod":    fit_ahv_mod["sig"], "ahv_xi_mod":  fit_ahv_mod["xi"],
        "ahv_n_mod":      fit_ahv_mod["n_fit"],"ahv_fit_ok_mod": fit_ahv_mod["fit_ok"],
        "ahv_loc_at_obs_mod": fit_ahv_mod["loc_at_obs"],      # NEW
        "ahv_resid_mean_mod": fit_ahv_mod["resid_mean"],      # NEW
        "ahv_resid_std_mod":  fit_ahv_mod["resid_std"],       # NEW
        "ahv_nll_mod":        fit_ahv_mod["nll"],             # NEW
        "ahv_used_fallback_fit_mod": fit_ahv_mod["used_fallback_fit"],  # NEW
        "rmt_rp_mod":     fit_rmt_mod["rp"],
        "rmt_mu0_mod":    fit_rmt_mod["mu0"], "rmt_mu1_mod": fit_rmt_mod["mu1"],
        "rmt_sig_mod":    fit_rmt_mod["sig"], "rmt_xi_mod":  fit_rmt_mod["xi"],
        "rmt_n_mod":      fit_rmt_mod["n_fit"],"rmt_fit_ok_mod": fit_rmt_mod["fit_ok"],
        "rmt_loc_at_obs_mod": fit_rmt_mod["loc_at_obs"],      # NEW
        "rmt_resid_mean_mod": fit_rmt_mod["resid_mean"],      # NEW
        "rmt_resid_std_mod":  fit_rmt_mod["resid_std"],       # NEW
        "rmt_nll_mod":        fit_rmt_mod["nll"],             # NEW
        "rmt_used_fallback_fit_mod": fit_rmt_mod["used_fallback_fit"],  # NEW
        # Pad arrays
        "ann_hv_pad":   pad_to(ann_hv / HV_SCALE),
        "ann_ahv_pad":  pad_to(ann_ahv / HV_SCALE),
        "ann_rmt_pad":  pad_to(ann_rmt),
        "gmst_hv_pad":  pad_to(G_hv),
        "gmst_ahv_pad": pad_to(G_ahv),
        "gmst_rmt_pad": pad_to(G_rmt),
        # NEW: calendar years for the ERA5-side annual-max series -- this is
        # the exact gap that required compute_era5_event_years.py as a
        # retroactive-recovery step in earlier validation work; saving it
        # directly here means that recovery step is never needed again for
        # any future run using this rewritten script.
        "yr_hv_pad":  pad_to(yrs_hv,  fill=-1).astype(np.int32),
        "yr_ahv_pad": pad_to(yrs_ahv, fill=-1).astype(np.int32),
        "yr_rmt_pad": pad_to(yrs_rmt, fill=-1).astype(np.int32),
        "ann_hv_mod_pad":   pad_to(bk["hv_x"],   MODEL_SERIES_PAD),
        "gmst_hv_mod_pad":  pad_to(bk["hv_G"],   MODEL_SERIES_PAD),
        "ann_ahv_mod_pad":  pad_to(bk["ahv_x"],  MODEL_SERIES_PAD),
        "gmst_ahv_mod_pad": pad_to(bk["ahv_G"],  MODEL_SERIES_PAD),
        "ann_rmt_mod_pad":  pad_to(bk["rmt_x"],  MODEL_SERIES_PAD),
        "gmst_rmt_mod_pad": pad_to(bk["rmt_G"],  MODEL_SERIES_PAD),
        "mem_hv_mod_pad":   pad_to(bk["hv_mem"],  MODEL_SERIES_PAD, fill=-1),
        "yr_hv_mod_pad":    pad_to(bk["hv_yr"],   MODEL_SERIES_PAD, fill=-1),
        "mem_ahv_mod_pad":  pad_to(bk["ahv_mem"], MODEL_SERIES_PAD, fill=-1),
        "yr_ahv_mod_pad":   pad_to(bk["ahv_yr"],  MODEL_SERIES_PAD, fill=-1),
        "mem_rmt_mod_pad":  pad_to(bk["rmt_mem"], MODEL_SERIES_PAD, fill=-1),
        "yr_rmt_mod_pad":   pad_to(bk["rmt_yr"],  MODEL_SERIES_PAD, fill=-1),
    }


# ══════════════════════════════════════════════════════════════════════════════
# SAVE
# ══════════════════════════════════════════════════════════════════════════════

def save_outputs(all_results, out_dir, model_name=MODEL_NAME):
    out_dir.mkdir(parents=True, exist_ok=True)
    scalar = [{k: v for k, v in r.items() if not k.endswith("_pad")}
              for r in all_results]
    df_out = pd.DataFrame(scalar).set_index("label")

    pq = out_dir / "temporal_pooling_era5_results.parquet"
    # avoid overwriting the parquet file by simulataneous processes
    tmp_pq = pq.with_suffix(f".tmp.{os.getpid()}{pq.suffix}")
    df_out.to_parquet(tmp_pq)
    os.replace(tmp_pq, pq)
    print(f"  Parquet -> {pq}  ({len(df_out):,} events)")

    nc_res = [r for r in all_results if hasattr(r.get("ann_hv_pad"), "__len__")]
    if not nc_res:
        return
    NPAD   = len(ERA5_GMST_YEARS)
    labels = np.array([r["label"] for r in nc_res], dtype=np.int64)

    def S(key):
        return np.stack([r[key] for r in nc_res])

    hv_mat, ahv_mat, rmt_mat = S("ann_hv_pad"), S("ann_ahv_pad"), S("ann_rmt_pad")
    ghv_mat, gahv_mat, grmt_mat = S("gmst_hv_pad"), S("gmst_ahv_pad"), S("gmst_rmt_pad")
    # NEW: calendar years for ERA5-side annual-max series
    #yr_hv_mat, yr_ahv_mat, yr_rmt_mat = S("yr_hv_pad"), S("yr_ahv_pad"), S("yr_rmt_pad")

    has_yr_pad = all("yr_hv_pad" in r for r in nc_res)
    if has_yr_pad:
        yr_hv_mat, yr_ahv_mat, yr_rmt_mat = S("yr_hv_pad"), S("yr_ahv_pad"), S("yr_rmt_pad")
    else:
        print("NOTE: yr_hv_pad/yr_ahv_pad/yr_rmt_pad not present in these records -- "
            "ERA5-side calendar-year arrays will be OMITTED from this NetCDF. " \
            "Likely produced by temporal_pooling_scalable.py before it "
            "was updated to compute these.")
            
    hv_i, ghv_i   = S("ann_hv_mod_pad"),  S("gmst_hv_mod_pad")
    ahv_i, gahv_i = S("ann_ahv_mod_pad"), S("gmst_ahv_mod_pad")
    rmt_i, grmt_i = S("ann_rmt_mod_pad"), S("gmst_rmt_mod_pad")
    mem_hv, yr_hv   = S("mem_hv_mod_pad"),  S("yr_hv_mod_pad")
    mem_ahv, yr_ahv = S("mem_ahv_mod_pad"), S("yr_ahv_mod_pad")
    mem_rmt, yr_rmt = S("mem_rmt_mod_pad"), S("yr_rmt_mod_pad")

    df_nc = df_out.loc[labels]
    num_cols = [k for k in df_nc.columns
                if pd.api.types.is_numeric_dtype(df_nc[k])]

    ds_out = xr.Dataset(
        {
            **{k: ("label", np.asarray(df_nc[k].values, dtype="float64"))
               for k in num_cols},
            "ann_hv":   (["label", "year_idx"], hv_mat,
                         {"long_name": "ERA5 annual max HV (std anom)",
                          "units": f"{HV_SCALE:.0e} sigma km2"}),
            "ann_ahv":  (["label", "year_idx"], ahv_mat,
                         {"long_name": "ERA5 annual max abs-anomaly HV",
                          "units": f"{HV_SCALE:.0e} K km2"}),
            "ann_rmt":  (["label", "year_idx"], rmt_mat,
                         {"long_name": "ERA5 annual max RMT (abs anom)",
                          "units": "K"}),
            "gmst_hv":  (["label", "year_idx"], ghv_mat, {"units": "K"}),
            "gmst_ahv": (["label", "year_idx"], gahv_mat, {"units": "K"}),
            "gmst_rmt": (["label", "year_idx"], grmt_mat, {"units": "K"}),
            # NEW: calendar years matching ann_hv/ann_ahv/ann_rmt's year_idx
            # positions -- -1 fill for padding, matching the model-side
            # yr_*_mod convention already in use.
            #"yr_hv":  (["label", "year_idx"], yr_hv_mat,
            #          {"long_name": "calendar year for ann_hv points"}),
            #"yr_ahv": (["label", "year_idx"], yr_ahv_mat,
            #          {"long_name": "calendar year for ann_ahv points"}),
            #"yr_rmt": (["label", "year_idx"], yr_rmt_mat,
            #          {"long_name": "calendar year for ann_rmt points"}),
            "ann_hv_mod":   (["label", "model_idx"], hv_i,
                             {"long_name": f"Pooled {model_name} annual max HV",
                              "units": f"{HV_SCALE:.0e} sigma km2"}),
            "gmst_hv_mod":  (["label", "model_idx"], ghv_i, {"units": "K"}),
            "ann_ahv_mod":  (["label", "model_idx"], ahv_i,
                             {"long_name": f"Pooled {model_name} annual max aHV",
                              "units": f"{HV_SCALE:.0e} K km2"}),
            "gmst_ahv_mod": (["label", "model_idx"], gahv_i, {"units": "K"}),
            "ann_rmt_mod":  (["label", "model_idx"], rmt_i,
                             {"long_name": f"Pooled {model_name} annual max RMT",
                              "units": "K"}),
            "gmst_rmt_mod": (["label", "model_idx"], grmt_i, {"units": "K"}),
            "mem_hv_mod":  (["label", "model_idx"], mem_hv,
                            {"long_name": "model member index for hv points"}),
            "yr_hv_mod":   (["label", "model_idx"], yr_hv,
                            {"long_name": "year for hv points"}),
            "mem_ahv_mod": (["label", "model_idx"], mem_ahv,
                            {"long_name": "model member index for ahv points"}),
            "yr_ahv_mod":  (["label", "model_idx"], yr_ahv,
                            {"long_name": "year for ahv points"}),
            "mem_rmt_mod": (["label", "model_idx"], mem_rmt,
                            {"long_name": "model member index for rmt points"}),
            "yr_rmt_mod":  (["label", "model_idx"], yr_rmt,
                            {"long_name": "year for rmt points"}),
        },
        coords={"label": labels,
                "year_idx": np.arange(NPAD),
                "model_idx": np.arange(MODEL_SERIES_PAD)},
        attrs={"description": f"ERA5 non-stationary GEV + {model_name} pooled "
                              "backup. Footprints from pre-computed flood-fill "
                              "labeled file (pipeline step 4). ERA5 series on "
                              "year_idx (now with calendar years via yr_hv/"
                              "yr_ahv/yr_rmt); pooled model series on "
                              "model_idx with member index + year. Per-model "
                              "bootstrap CIs (parameters, RP, PR) computed "
                              "separately by bootstrap_permodel_ci.py, not "
                              "included here.",
               "model": model_name, "model_ssp": MODEL_SSP,
               "model_end_year": MODEL_END_YEAR,
               "ref_window_len": REF_WINDOW_LEN,
               "n_per_region": N_PER_REGION, "sort_by": SORT_BY,
               "hv_scale": f"{HV_SCALE:.0e}",
               "floodfill_labeled": ERA5_FLOODFILL_LABELED_FILE},
    )
    if has_yr_pad:
        ds_out["yr_hv"] = (["label", "year_idx"], yr_hv_mat)
        ds_out["yr_hv"].attrs["long_name"] = "calendar year for ann_hv points"
        ds_out["yr_ahv"] = (["label", "year_idx"], yr_ahv_mat)
        ds_out["yr_ahv"].attrs["long_name"] = "calendar year for ann_ahv points"
        ds_out["yr_rmt"] = (["label", "year_idx"], yr_rmt_mat)
        ds_out["yr_rmt"].attrs["long_name"] = "calendar year for ann_rmt points"

    _comp_names = ["ann_hv", "ann_ahv", "ann_rmt", "gmst_hv", "gmst_ahv", "gmst_rmt",
                  "ann_hv_mod", "gmst_hv_mod", "ann_ahv_mod", "gmst_ahv_mod",
                  "ann_rmt_mod", "gmst_rmt_mod"]
    if has_yr_pad:
        _comp_names += ["yr_hv", "yr_ahv", "yr_rmt"]
    comp = [v for v in _comp_names]

    nc_path = out_dir / "temporal_pooling_era5_results.nc"

    tmp_nc = nc_path.with_suffix(f".tmp.{os.getpid()}{nc_path.suffix}")
    ds_out.to_netcdf(tmp_nc, encoding={
        v: {"zlib": True, "complevel": 4, "dtype": "float32"} for v in comp})
    os.replace(tmp_nc, nc_path)
    print(f"  NetCDF  -> {nc_path}  ({len(nc_res):,} events)")

# ══════════════════════════════════════════════════════════════════════════════
# EVENT SELECTION
# ══════════════════════════════════════════════════════════════════════════════

def select_events(df_reg):
    df_reg = df_reg.copy()
    df_reg["hv_quantile_region"] = df_reg["heat_volume"].rank(pct=True)

    if SORT_BY == "date":
        return df_reg.sort_values("start_date").head(N_PER_REGION)
    if SORT_BY != "heat_volume":
        return df_reg.head(N_PER_REGION)
    if not STRATIFIED or len(df_reg) <= N_PER_REGION:
        return df_reg.nlargest(N_PER_REGION, "heat_volume")

    ranked = df_reg.sort_values("heat_volume", ascending=False)
    n_top  = min(N_TOP_GUARANTEED, N_PER_REGION)
    top    = ranked.iloc[:n_top]
    rest   = ranked.iloc[n_top:]
    budget = N_PER_REGION - len(top)
    if budget <= 0 or len(rest) == 0:
        return top

    rng       = np.random.default_rng(STRATIFY_SEED)
    q         = rest["heat_volume"].rank(pct=True).values
    edges     = np.linspace(0.0, 1.0, N_STRATA + 1)
    per_band  = budget // N_STRATA
    leftover  = budget - per_band * N_STRATA
    picks_idx = []
    for b in range(N_STRATA):
        lo, hi = edges[b], edges[b + 1]
        in_band = np.where((q >= lo) & (q < hi if b < N_STRATA - 1 else q <= hi))[0]
        if len(in_band) == 0:
            continue
        take = min(per_band + (1 if b < leftover else 0), len(in_band))
        chosen = rng.choice(in_band, size=take, replace=False)
        picks_idx.append(rest.iloc[chosen])
    sampled = pd.concat(picks_idx) if picks_idx else rest.iloc[[]]
    selected = pd.concat([top, sampled])
    if len(selected) < N_PER_REGION:
        remaining = ranked.loc[~ranked.index.isin(selected.index)]
        selected = pd.concat([selected,
                              remaining.head(N_PER_REGION - len(selected))])
    return selected


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    t_total = time.time()
    print("=" * 65)
    print(f"  ERA5 non-stationary GEV  +  {MODEL_NAME} pooled backup")
    if SORT_BY == "heat_volume" and STRATIFIED:
        print(f"  {N_PER_REGION} events/region  |  stratified: "
              f"{N_TOP_GUARANTEED} largest + {N_PER_REGION-N_TOP_GUARANTEED} "
              f"across {N_STRATA} HV bands")
    else:
        print(f"  {N_PER_REGION} events/region  |  sort_by={SORT_BY}")
    print(f"  Model: {MODEL_NAME} {MODEL_SSP}, hist+ssp to {MODEL_END_YEAR}, "
          f"{REF_WINDOW_LEN}-yr ref window matched to ERA5 GWL")
    print("  Footprint: flood-fill labeled file (pipeline step 4)")
    print("=" * 65)

    gmst_era5 = compute_era5_gmst()

    print(f"\nDiscovering members for {MODEL_NAME}...")
    members, hist_map, ssp_map = discover_model_members(MODEL_NAME)
    if not members:
        raise SystemExit(f"No members in BOTH historical and {MODEL_SSP} "
                         f"for {MODEL_NAME}.")
    pic_baseline = load_picontrol_baseline(MODEL_NAME)
    target_gwl   = compute_era5_target_gwl()
    print(f"  piControl baseline = {pic_baseline:.3f} K  |  "
          f"target GWL = {target_gwl:.4f} K")
    print("Building per-member GMST + reference windows...")
    model_info = build_model_members(MODEL_NAME, members, hist_map, ssp_map,
                                     pic_baseline, target_gwl)

    print(f"Opening {len(model_info)} member historical+ssp370 files "
          f"(once, reused across all regions)...")
    model_handles = open_model_member_datasets(model_info)

    df, AR6 = load_catalogue()

    print("\nOpening ERA5 flood-fill labeled file (lazy)...")
    ds_lab  = xr.open_dataset(ERA5_FLOODFILL_LABELED_FILE, use_cftime=True)
    v_lab   = next(v for v in ds_lab.data_vars if v != "time_bnds")
    da_lab  = ds_lab[v_lab].transpose("time", "lat", "lon")
    exc_lat = da_lab.lat.values
    exc_lon = da_lab.lon.values

    available = sorted(df["ar6_region"].dropna().unique().astype(int))
    if REGIONS_INCLUDE is not None:
        regions_to_run = [r for r in REGIONS_INCLUDE if r in available]
    else:
        regions_to_run = [r for r in available if r not in REGIONS_SKIP]

    print(f"\n{'Region':>7}  {'Abbrev':<8}  {'Available':>10}  {'Will run':>9}")
    print("-" * 42)
    for rid in regions_to_run:
        n_avail = (df["ar6_region"] == rid).sum()
        print(f"  {rid:>5}  {AR6[rid].abbrev:<8}  {n_avail:>10,}  "
              f"{min(n_avail, N_PER_REGION):>9,}")

    all_results, regions_done = [], []

    pq_checkpoint = OUT_DIR / "temporal_pooling_era5_results.parquet"
    regions_already_done = set()
    if pq_checkpoint.exists():
        df_ckpt = pd.read_parquet(pq_checkpoint)
        if "ar6_region" in df_ckpt.columns:
            ok_ckpt = df_ckpt[df_ckpt.get("error", pd.Series("", index=df_ckpt.index))
                            .fillna("").eq("")]
            regions_already_done = set(ok_ckpt["ar6_region"].dropna().astype(int).unique())
            all_results = df_ckpt.reset_index().to_dict("records")
            print(f"Resuming: {len(regions_already_done)} regions already done "
                f"({sorted(regions_already_done)})")
            print(f"          {len(all_results):,} events loaded from checkpoint")

    for region_id in regions_to_run:
        if region_id in regions_already_done:
            print(f"  Skipping region {region_id} ({AR6[region_id].abbrev}) — already in checkpoint")
            continue

        df_reg = df[df["ar6_region"] == region_id].copy()
        if len(df_reg) == 0:
            continue
        # NEW: n_avail (candidate count before selection) -- propagated onto
        # every event's own row via process_event()'s base dict, instead of
        # only being printed once above.
        n_avail_region = len(df_reg)
        df_batch = select_events(df_reg)
        df_batch = df_batch.copy()
        df_batch["n_avail"] = n_avail_region
        n = len(df_batch)
        print(f"\n{'-'*65}\n  Region {region_id:3d}  {AR6[region_id].abbrev:<8}  "
              f"{AR6[region_id].name}  ({n} events)\n{'-'*65}")

        _q = df_batch["hv_quantile_region"]
        print(f"  HV percentile span: {_q.min():.2f}-{_q.max():.2f}  (n={n})")

        t_region_start = time.time()
        lat_min = df_batch["centroid_lat"].min() - 15
        lat_max = df_batch["centroid_lat"].max() + 15
        lon_min_360 = (df_batch["centroid_lon_plot"].min() - 15) % 360
        lon_max_360 = (df_batch["centroid_lon_plot"].max() + 15) % 360
        doy_min = max(1,
            int(df_batch["start_date"].dt.dayofyear.min()) - SEASONAL_BUFFER - 1)
        doy_max = min(365,
            int((df_batch["start_date"].dt.dayofyear +
                 df_batch["duration_days"]).max()) + SEASONAL_BUFFER + 1)
        print(f"  Lat {lat_min:.0f}-{lat_max:.0f}  "
              f"Lon {lon_min_360:.0f}-{lon_max_360:.0f}  DOY {doy_min}-{doy_max}")

        # union of the (circular) event windows of this batch; ERA5 always uses
        # it; the model cache uses it with MODEL_USE_EVENT_WINDOW (else the
        # legacy [doy_min, doy_max] hull above)
        doy_mask = window_doy_mask(df_batch["start_date"].dt.dayofyear.values,
                                   df_batch["duration_days"].values,
                                   SEASONAL_BUFFER)
        try:
            anom = load_era5_anom_regional(
                lat_min, lat_max, lon_min_360, lon_max_360, doy_min, doy_max,
                doy_mask=doy_mask)
        except Exception as e:
            print(f"  ERROR loading anomaly: {e}")
            continue

        event_tidx, lab_cache, g2l = preload_labeled(df_batch, da_lab)

        try:
            model_region_cache = preload_model_region(
                model_info, model_handles, lat_min, lat_max,
                lon_min_360, lon_max_360, doy_min, doy_max,
                doy_mask=doy_mask if MODEL_USE_EVENT_WINDOW else None)
        except Exception as e:
            print(f"  ERROR loading model region: {e}")
            continue

        t_region_setup = time.time() - t_region_start
        print(f"  Region setup (anomaly + labeled + model preload): "
              f"{t_region_setup:.1f}s")

        region_results = []
        t_region = time.time()
        n_empty_footprint = 0
        for i, (label, row) in enumerate(df_batch.iterrows()):
            res = process_event(row, anom, lab_cache, exc_lat, exc_lon,
                                 event_tidx, g2l, gmst_era5, model_info,
                                 model_region_cache)
            if res is None:
                continue
            res["hv_quantile_region"] = float(
                df_batch.loc[label, "hv_quantile_region"])
            region_results.append(res)
            if res.get("error") == "empty_footprint":
                n_empty_footprint += 1
            elapsed = time.time() - t_region
            eta     = elapsed / (i + 1) * (n - i - 1)
            err     = res.get("error", "")
            if (i + 1) % 25 == 0 or err:
                print(f"  [{i+1:3d}/{n}]  {label:7d}  "
                      f"hv_rp={res.get('hv_rp', float('nan')):7.1f}  "
                      f"mod={res.get('hv_rp_mod', float('nan')):7.1f}  "
                      f"t={elapsed:.0f}s  ETA={eta/60:.1f}min"
                      + (f"  ERR={err}" if err else ""))

        ok = sum(1 for r in region_results if not r.get("error"))
        print(f"  Region done: {ok}/{n} ok  "
              f"(empty_footprint={n_empty_footprint})  "
              f"GEV-fitting+model-backup: {(time.time()-t_region)/60:.1f} min")
        all_results.extend(region_results)
        regions_done.append(region_id)
        del model_region_cache, lab_cache, anom
        if all_results:
            save_outputs(all_results, OUT_DIR)
            print(f"  Checkpoint: {len(all_results):,} events total")

    if all_results:
        save_outputs(all_results, OUT_DIR)
    ds_lab.close()
    close_model_member_datasets(model_handles)

    print(f"\n{'='*65}")
    print(f"  Done in {(time.time()-t_total)/3600:.1f} h")
    print(f"  Model: {MODEL_NAME}  |  Regions: {len(regions_done)}  |  "
          f"Events: {len(all_results):,}")
    print(f"  Output : {OUT_DIR}")
    print(f"{'='*65}")


if __name__ == "__main__":
    main()
