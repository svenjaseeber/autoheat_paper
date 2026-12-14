#!/usr/bin/env python
"""
bootstrap_permodel_ci.py (v2)
------------------------------
Multi-distribution bootstrap confidence intervals for PR, intensity, and
distribution parameters -- replaces the GEV-only version entirely.

WHAT CHANGED FROM v1:

  - GEV-only fitting (fit_single_start, bootstrap_gev_ci) replaced by
    multi_distribution_gof_check_v3.py's generic_joint_bootstrap logic,
    MODIFIED to accept a PRECOMPUTED point estimate rather than re-fitting
    one: temporal_pooling_scalable.py's new Phase B already decided, for
    every event, ONE shared distribution family across ALL sources (via
    cheap-screen-then-plurality-vote) and already ran the full multi-start
    "proper" fit for each source. Re-fitting that here would be pure
    waste (same data, same optimizer -> same deterministic result) and
    risks silent inconsistency if the two code paths ever drifted apart.
    Only the per-resample refits (still genuinely needed -- that IS the
    bootstrap) happen in this script.

  - The three GEV-specific goodness-of-fit checks (Check 1 qq_contained,
    Check 2 sig_ci_overlap_era5, Check 3 frac_qq_upper /
    --qq-upper-check) are REMOVED entirely, per explicit confirmation --
    these were built when only GEV was used. Replaced conceptually by
    pit_mae/gof_bcrit/gof_pass/fout/fout_pvalue (computed here, calibrated
    via the same lookup-table approach as multi_distribution_gof_check_v3.py)
    and by the family-agnostic wwa_gof_pass diagnostic computed separately,
    downstream, in compute_final_attribution_estimates.py.

  - Member-index -> model-name mapping is now read DIRECTLY from
    member_index_to_model.csv (written reliably by the new
    temporal_pooling_scalable.py's main()), removing the dependency on
    reconstruct_permodel_from_existing.py's reconstruction-from-existing-
    data approach entirely -- that workaround is no longer needed once the
    mapping is saved directly by the run that produced everything else.

  - --save-full-bootstrap is effectively always-on for log10_pr and
    intensity (log10_pr_boot_full, intensity_boot_full) -- these are
    needed by the weighted-mixture-pooling final aggregation step
    (compute_final_attribution_estimates.py); NOT a user-facing flag
    since that downstream step depends on them unconditionally. Full
    chains for mu0/mu1/scale/shape are NOT saved (that aggregation is
    scoped to PR/intensity only, not raw parameters -- see that script's
    own docstring for why raw parameters aren't comparable across
    different winning families).

  - Metric is now HV by default; RMT only if the upstream run used
    --fit-rmt (detected automatically: this script checks for
    rmt_distribution's presence/non-null values in the ERA5 parquet
    rather than requiring a matching flag here).

PRESERVED UNCHANGED FROM v1 (per explicit request): multi-machine sharding
(--num-shards/--shard-index/--merge-shards), nice/ionice priority control,
and the checkpoint/resume scheme (batch_*.parquet + attempted_keys.parquet,
succeeded vs attempted-but-unfittable distinction) -- these are generic,
worker_fn-agnostic infrastructure and needed no changes for the new
fitting logic.

Usage (sharding):
    python bootstrap_permodel_ci.py --out-dir ... --gof-lookup-table ... \\
        --num-shards 2 --shard-index 0 --workers 16 --nice 5 --ionice-class 2
    python bootstrap_permodel_ci.py --out-dir ... --gof-lookup-table ... \\
        --num-shards 2 --shard-index 1 --workers 16 --nice 5 --ionice-class 2
    python bootstrap_permodel_ci.py --out-dir ... --merge-shards --num-shards 2
"""

# -- MUST be before any numpy/scipy import -- matches v1's own reasoning --
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import argparse
import sys
import time
import traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import genextreme, skewnorm, powernorm, binomtest
from scipy.optimize import minimize
from scipy.interpolate import RegularGridInterpolator

METRICS_CANDIDATES = ["hv", "rmt"]  # rmt only used if detected present -- see main()


def _apply_nice_ionice(nice_level, ionice_class, ionice_value):
    if nice_level is not None:
        os.nice(nice_level)
    if ionice_class is not None:
        import psutil
        p = psutil.Process()
        ioclass_map = {1: psutil.IOPRIO_CLASS_RT, 2: psutil.IOPRIO_CLASS_BE,
                      3: psutil.IOPRIO_CLASS_IDLE}
        if ionice_class == 3:
            print("    NOTE: ionice class 3 (idle) means this process gets NO "
                 "disk I/O at all while anything else on the machine is "
                 "actively using the disk. If this looks stalled with "
                 "near-zero progress despite free CPU, this is the first "
                 "thing to suspect.")
        p.ionice(ioclass_map[ionice_class], value=ionice_value)


def _worker_init(nice_level, ionice_class, ionice_value):
    _apply_nice_ionice(nice_level, ionice_class, ionice_value)


N_BOOT_GLOBAL = None
G_PI_GLOBAL = None
GOF_LOOKUP_PATH_GLOBAL = None
_GOF_LOOKUP_WORKER = None
CI_PERCENTILES = (2.5, 5.0, 50.0, 95.0, 97.5)

from config import ERA5_GMST_FILE as ERA5_GMST_PATH_DEFAULT


def compute_g_pi_from_era5(era5_gmst_path=ERA5_GMST_PATH_DEFAULT):
    ds = xr.open_dataset(era5_gmst_path)
    v = "t2m" if "t2m" in ds else list(ds.data_vars)[0]
    target_gwl = float(ds[v].sel(time=slice("1980", "2025")).mean().values)
    ds.close()
    return -target_gwl


# ══════════════════════════════════════════════════════════════════════
# Multi-distribution fitting -- warm-started refits for bootstrap
# resamples only. Point estimates are NEVER computed here (see module
# docstring) -- only consumed, already-computed, from upstream parquets.
# ══════════════════════════════════════════════════════════════════════

GEV_CONSTRAIN = 0.4
_PRIOR_SD = GEV_CONSTRAIN / 2.0
from shape_priors import (sn_penalty, pn_penalty, SN_SOFT_BOUND, PN_SOFT_BOUNDS, GEV_NEAR_BOUND)   # soft priors + soft bounds


def _gev_nll(params, x, Gs):
    a0, a1, ls, sd = params
    sigma = np.exp(ls); loc = a0 + a1 * Gs
    lp = genextreme.logpdf(x, -sd, loc=loc, scale=sigma)
    if not np.all(np.isfinite(lp)):
        return 1e12
    return -np.sum(lp) + 0.5 * (sd / _PRIOR_SD) ** 2


def fit_gev_warmstart(x, G, warm):
    Gm, Gsd = G.mean(), G.std() or 1.0
    Gs = (G - Gm) / Gsd
    a0_0 = warm["mu0"] + warm["mu1"] * Gm
    p0 = [a0_0, warm["mu1"] * Gsd, np.log(max(warm["scale"], 1e-6)), warm["shape"]]   # shape = xi = sd
    bounds = [(None, None), (None, None), (-10, 5), (-0.49, 0.49)]
    r = minimize(_gev_nll, p0, args=(x, Gs), method="L-BFGS-B", bounds=bounds, options=dict(maxiter=200))
    a0, a1, ls, sd = r.x
    return dict(mu0=a0 - a1 * Gm / Gsd, mu1=a1 / Gsd, scale=np.exp(ls), shape=sd, nll=r.fun)  # GEV shape stored as xi = sd (= -scipy c); cdf/ppf/logsf below use c = -shape


def _sn_nll(params, x, G):
    mu0, mu1, ls, alpha = params
    sigma = np.exp(ls); loc = mu0 + mu1 * G
    lp = skewnorm.logpdf(x, alpha, loc=loc, scale=sigma)
    if not np.all(np.isfinite(lp)):
        return 1e12
    return -np.sum(lp) + sn_penalty(alpha)      # soft Gaussian prior on alpha (see shape_priors.py)


def fit_skewnorm_warmstart(x, G, warm):
    bounds = [(None, None), (None, None), (-10, 5), (-30, 30)]
    p0 = [warm["mu0"], warm["mu1"], np.log(max(warm["scale"], 1e-6)), warm["shape"]]
    r = minimize(_sn_nll, p0, args=(x, G), method="L-BFGS-B", bounds=bounds, options=dict(maxiter=200))
    return dict(mu0=r.x[0], mu1=r.x[1], scale=np.exp(r.x[2]), shape=r.x[3], nll=r.fun)


def _pn_nll(params, x, G):
    mu0, mu1, ls, lc = params
    scale, c = np.exp(ls), np.exp(lc)
    loc = mu0 + mu1 * G
    lp = powernorm.logpdf(x, c, loc=loc, scale=scale)
    if not np.all(np.isfinite(lp)):
        return 1e12
    return -np.sum(lp) + pn_penalty(lc)         # soft Gaussian prior on log c (see shape_priors.py)


def fit_powernorm_warmstart(x, G, warm):
    bounds = [(None, None), (None, None), (-2, 5), (-4, 4)]
    ls0 = max(np.log(max(warm["scale"], 1e-6)), -1.9)
    p0 = [warm["mu0"], warm["mu1"], ls0, np.log(max(warm["shape"], 1e-6))]
    r = minimize(_pn_nll, p0, args=(x, G), method="L-BFGS-B", bounds=bounds, options=dict(maxiter=200))
    return dict(mu0=r.x[0], mu1=r.x[1], scale=np.exp(r.x[2]), shape=np.exp(r.x[3]), nll=r.fun)


def gev_ppf(p, shape): return genextreme.ppf(p, -shape)
def gev_cdf(z, shape): return genextreme.cdf(z, -shape)
def gev_logsf(v, loc, scale, shape): return genextreme.logsf(v, -shape, loc=loc, scale=scale)
def sn_ppf(p, shape): return skewnorm.ppf(p, shape)
def sn_cdf(z, shape): return skewnorm.cdf(z, shape)
def sn_logsf(v, loc, scale, shape): return skewnorm.logsf(v, shape, loc=loc, scale=scale)
def pn_ppf(p, shape): return powernorm.ppf(p, shape)
def pn_cdf(z, shape): return powernorm.cdf(z, shape)
def pn_logsf(v, loc, scale, shape): return powernorm.logsf(v, shape, loc=loc, scale=scale)

DISTS = {
    "gev": dict(fit_fast=fit_gev_warmstart, ppf=gev_ppf, cdf=gev_cdf, logsf=gev_logsf),
    "skewnorm": dict(fit_fast=fit_skewnorm_warmstart, ppf=sn_ppf, cdf=sn_cdf, logsf=sn_logsf),
    "powernorm": dict(fit_fast=fit_powernorm_warmstart, ppf=pn_ppf, cdf=pn_cdf, logsf=pn_logsf),
}

# `frac_shape_near_bound` = share of bootstrap resamples whose fitted shape lies OUTSIDE the SOFT bounds
# (CHANGED with the shape priors: the old thresholds sat next to the hard optimiser bounds, which the
# priors make unreachable). Soft bounds are defined in shape_priors.py:
#   GEV |xi| > 0.45 (unchanged), skew-normal |alpha| > 4, power-normal c outside [0.1, 30].
# The column name is kept so downstream notebooks keep working; its meaning is now "outside soft bounds".
NEAR_BOUND_CHECKS = {
    "gev": lambda shape_arr: np.abs(shape_arr) > GEV_NEAR_BOUND,
    "skewnorm": lambda shape_arr: np.abs(shape_arr) > SN_SOFT_BOUND,
    "powernorm": lambda shape_arr: (shape_arr > PN_SOFT_BOUNDS[1]) | (shape_arr < PN_SOFT_BOUNDS[0]),
}

_SAVE_PCTS = [2.5, 10, 25, 50, 75, 90, 97.5]
_LOG_OVERFLOW_GUARD = 700.0


def pit_mae(u):
    n = len(u)
    u_sorted = np.sort(u)
    p_ranks = (np.arange(1, n + 1) - 0.5) / n
    return float(np.mean(np.abs(u_sorted - p_ranks)))


class GofLookup:
    """Unchanged from multi_distribution_gof_check_v3.py -- see
    build_gof_lookup_tables.py for how this table is built."""
    def __init__(self, path):
        df = pd.read_parquet(path)
        self.interpolators = {}
        self.ranges = {}
        for dist_key, grp in df.groupby("distribution"):
            grp = grp.dropna(subset=["bcrit"])
            if grp.empty:
                continue
            if grp["shape"].isna().all():
                grp = grp.sort_values("n")
                self.interpolators[dist_key] = ("1d", grp["n"].values, grp["bcrit"].values)
                self.ranges[dist_key] = (grp["n"].min(), grp["n"].max(), None, None)
            else:
                n_vals = np.sort(grp["n"].unique())
                shape_vals = np.sort(grp["shape"].unique())
                grid = grp.pivot(index="n", columns="shape", values="bcrit").reindex(
                    index=n_vals, columns=shape_vals).values
                interp = RegularGridInterpolator((n_vals, shape_vals), grid, bounds_error=False, fill_value=None)
                self.interpolators[dist_key] = ("2d", interp)
                self.ranges[dist_key] = (n_vals.min(), n_vals.max(), shape_vals.min(), shape_vals.max())

    def get_bcrit(self, dist_key, n, shape=None):
        if dist_key not in self.interpolators:
            return np.nan
        kind = self.interpolators[dist_key][0]
        n_lo, n_hi, s_lo, s_hi = self.ranges[dist_key]
        n_clipped = np.clip(n, n_lo, n_hi)
        if kind == "1d":
            _, xs, ys = self.interpolators[dist_key]
            return float(np.interp(n_clipped, xs, ys))
        _, interp = self.interpolators[dist_key]
        shape_clipped = np.clip(shape, s_lo, s_hi)
        return float(interp([[n_clipped, shape_clipped]])[0])


def generic_joint_bootstrap(x, G, evt_val, obs_G, G_PI, dist_key, precomputed_fit0,
                            n_boot, seed, gof_lookup=None):
    """precomputed_fit0: dict with mu0/mu1/scale/shape/nll -- the ALREADY-
    COMPUTED point estimate from temporal_pooling_scalable.py. Never
    re-fit here -- see module docstring."""
    spec = DISTS[dist_key]
    fit0 = precomputed_fit0
    n = len(x)

    loc_now0 = fit0["mu0"] + fit0["mu1"] * obs_G
    log_p_now0 = spec["logsf"](evt_val, loc_now0, fit0["scale"], fit0["shape"])
    p_now0 = np.exp(log_p_now0) if log_p_now0 > -_LOG_OVERFLOW_GUARD else 0.0
    p_fixed = 1 - p_now0 if (np.isfinite(p_now0) and 0 < p_now0 < 1) else 0.98

    rng = np.random.default_rng(seed)
    pit_curves = []
    log_pr_boot, intensity_boot = [], []
    mu0_boot, mu1_boot, scale_boot, shape_boot = [], [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        try:
            fb = spec["fit_fast"](x[idx], G[idx], fit0)
        except Exception:
            continue
        shape_b = fb["shape"]
        if not all(np.isfinite(v) for v in (fb["mu0"], fb["mu1"], fb["scale"], shape_b)) or fb["scale"] <= 0:
            continue
        mu0_boot.append(fb["mu0"]); mu1_boot.append(fb["mu1"])
        scale_boot.append(fb["scale"]); shape_boot.append(shape_b)

        z_b = np.sort((x - (fb["mu0"] + fb["mu1"] * G)) / fb["scale"])
        try:
            u_b = spec["cdf"](z_b, shape_b)
        except Exception:
            u_b = np.full(n, np.nan)
        pit_curves.append(u_b)

        loc_now = fb["mu0"] + fb["mu1"] * obs_G
        loc_pi = fb["mu0"] + fb["mu1"] * G_PI
        log_p_now_b = spec["logsf"](evt_val, loc_now, fb["scale"], shape_b)
        log_p_pi_b = spec["logsf"](evt_val, loc_pi, fb["scale"], shape_b)
        log_pr_boot.append(log_p_now_b - log_p_pi_b)

        x_now = fb["mu0"] + fb["mu1"] * obs_G + fb["scale"] * spec["ppf"](p_fixed, shape_b)
        x_pi = fb["mu0"] + fb["mu1"] * G_PI + fb["scale"] * spec["ppf"](p_fixed, shape_b)
        intensity_boot.append(x_now - x_pi)

    if len(pit_curves) < max(10, n_boot * 0.3):
        return None
    pit_curves = np.array(pit_curves)
    valid_boot = np.all(np.isfinite(pit_curves), axis=1)
    if valid_boot.sum() < max(10, n_boot * 0.3):
        return None
    pit_curves = pit_curves[valid_boot]
    mu0_boot = np.array(mu0_boot)[valid_boot]
    mu1_boot = np.array(mu1_boot)[valid_boot]
    scale_boot = np.array(scale_boot)[valid_boot]
    shape_boot = np.array(shape_boot)[valid_boot]
    log_pr_boot = np.array(log_pr_boot)[valid_boot]
    intensity_boot = np.array(intensity_boot)[valid_boot]

    pit_lo, pit_med, pit_hi = np.percentile(pit_curves, [2.5, 50, 97.5], axis=0)

    z0 = np.sort((x - (fit0["mu0"] + fit0["mu1"] * G)) / fit0["scale"])
    try:
        u0 = spec["cdf"](z0, fit0["shape"])
    except Exception:
        return None
    if not np.all(np.isfinite(u0)):
        return None

    gof_stat = pit_mae(u0)
    gof_bcrit, gof_pass = np.nan, None
    if gof_lookup is not None:
        gof_bcrit = gof_lookup.get_bcrit(dist_key, n, fit0["shape"])
        if np.isfinite(gof_bcrit):
            gof_pass = bool(gof_stat <= gof_bcrit)

    fout = int(np.sum((u0 < pit_lo) | (u0 > pit_hi)))
    fout_frac = fout / n
    try:
        fout_pvalue = binomtest(fout, n, p=0.05, alternative="greater").pvalue
    except Exception:
        fout_pvalue = np.nan

    rp0 = np.exp(-log_p_now0) if log_p_now0 > -_LOG_OVERFLOW_GUARD else np.inf
    log_p_pi0 = spec["logsf"](evt_val, fit0["mu0"] + fit0["mu1"] * G_PI, fit0["scale"], fit0["shape"])
    log_pr0 = log_p_now0 - log_p_pi0
    pr0 = np.exp(log_pr0) if abs(log_pr0) < _LOG_OVERFLOW_GUARD else (np.inf if log_pr0 > 0 else 0.0)
    log10_pr0 = log_pr0 / np.log(10)
    intensity0 = (fit0["mu0"] + fit0["mu1"]*obs_G + fit0["scale"]*spec["ppf"](p_fixed, fit0["shape"])) - \
                (fit0["mu0"] + fit0["mu1"]*G_PI + fit0["scale"]*spec["ppf"](p_fixed, fit0["shape"]))

    result = dict(
        mu0=fit0["mu0"], mu1=fit0["mu1"], scale=fit0["scale"], shape=fit0["shape"], nll=fit0["nll"], n=n,
        pit_mae=gof_stat, gof_bcrit=gof_bcrit, gof_pass=gof_pass,
        fout=fout, fout_frac=fout_frac, fout_pvalue=fout_pvalue,
        p_fixed=p_fixed, rp=rp0, pr=pr0, log10_pr=log10_pr0, intensity=intensity0,
        n_boot_valid=int(valid_boot.sum()),
        # RESTORED (was missing from an earlier pass of this rewrite --
        # caught on audit): pit_lo/pit_med/pit_hi are the joint bootstrap
        # PIT band, needed for QQ/PIT diagnostic plotting AND for
        # compute_final_attribution_estimates.py's wwa_gof_flag(), which
        # reads exactly these two fields. z0/u0 are the point-estimate
        # standardized residuals and their PIT values -- needed for the
        # same plotting, and for recomputing pit_mae by hand if ever
        # needed without rerunning the bootstrap.
        pit_lo=pit_lo, pit_med=pit_med, pit_hi=pit_hi, z0=z0, u0=u0,
        # ALWAYS saved -- needed by the weighted-mixture-pooling final
        # aggregation step, not a user-facing --save-full-bootstrap flag
        # here (see module docstring).
        log10_pr_boot_full=(log_pr_boot / np.log(10)).astype(np.float32),
        intensity_boot_full=intensity_boot.astype(np.float32),
        # ADDED: full per-resample chains for the distribution parameters
        # themselves, not just PR/intensity -- ~1.3GB total at this
        # project's full scale (checked directly before adding this),
        # entirely reasonable. The point is exactly what was asked: if a
        # future fix needs different inputs than this script currently
        # produces (a different percentile, a different summary, a
        # completely different downstream calculation), it's already
        # here rather than requiring a rerun of the whole bootstrap.
        mu0_boot_full=mu0_boot.astype(np.float32),
        mu1_boot_full=mu1_boot.astype(np.float32),
        scale_boot_full=scale_boot.astype(np.float32),
        shape_boot_full=shape_boot.astype(np.float32),
    )
    for pname, arr in [("mu0", mu0_boot), ("mu1", mu1_boot), ("scale", scale_boot), ("shape", shape_boot)]:
        for pct in _SAVE_PCTS:
            result[f"{pname}_boot_p{str(pct).replace('.', '_')}"] = float(np.percentile(arr, pct))
    # RESTORED (was dropped during the rewrite from v3): fraction of
    # bootstrap resamples where the fitted shape lands near its
    # optimization bound. A shape pinned at its bound for the point
    # estimate can ALSO pin in most/all bootstrap resamples, which would
    # make shape's own bootstrap CI look deceptively narrow (stuck at
    # the bound every time) despite the fit being genuinely unstable --
    # this fraction is the direct diagnostic for that, separate from
    # whether the resulting log10_pr CI itself ends up wide or narrow
    # (mu0/mu1/scale can still vary even when shape is pinned).
    if dist_key in NEAR_BOUND_CHECKS:
        result["frac_shape_near_bound"] = float(NEAR_BOUND_CHECKS[dist_key](shape_boot).mean())
    # BUG FIX: log10_pr_boot can genuinely contain +/-inf (a valid,
    # meaningful "essentially impossible/certain" outcome for a specific
    # resample -- not corrupted data). Default linear percentile
    # interpolation computes inf + fraction*(inf-inf) = NaN whenever the
    # requested percentile falls between two +inf values -- this is the
    # SAME numpy quirk already found and fixed in
    # compute_final_attribution_estimates.py's summarize_pooled(), just
    # not yet fixed at this earlier, per-event location. Verified
    # directly: median stayed finite (32.965) while p97_5 came back NaN
    # on a synthetic chain with 4% +inf draws, using the exact reported
    # real-event pattern as the test case. method="lower" avoids the
    # interpolation entirely by picking an actual data point.
    for pct in _SAVE_PCTS:
        result[f"log10_pr_p{str(pct).replace('.', '_')}"] = (
            float(np.percentile(log_pr_boot, pct, method="lower")) / np.log(10))
    return result


# ══════════════════════════════════════════════════════════════════════
# --verify-only: NEW verification, different in kind from v1's. v1
# independently re-derived model membership from raw CMIP6-ng files and
# cross-checked it against the .nc file -- this script no longer touches
# raw files at all (the point of not needing --models anymore), so it
# can't do that. Instead this targets the risk specific to the NEW
# architecture: temporal_pooling_scalable.py runs once PER REGION, each
# independently building its own member-index ordering; if that ever
# silently diverges between regions, the same integer index could mean a
# DIFFERENT model in different regions once merged.
#
# LIMITATION, stated directly rather than implied: Check 2 (sampled
# re-fit consistency) only catches a swap between models with genuinely
# different climatologies -- verified directly: two models with similar
# mu0 swapped without detection in testing, while models differing by
# ~7 degrees were correctly caught (6/10 sampled pairs flagged). This is
# a real, useful safety net, not a guarantee.
# ══════════════════════════════════════════════════════════════════════

def verify_member_index_mapping(ds, df_permodel, lookup_path, n_sample=20, seed=0, tolerance=0.05):
    df_lookup = pd.read_csv(lookup_path).sort_values("member_index")
    csv_indices = set(df_lookup["member_index"])
    csv_models = df_lookup["model"].tolist()

    nc_indices_present = set()
    for metric in METRICS_CANDIDATES:
        key = f"mem_{metric}_mod"
        if key in ds:
            vals = ds[key].values
            nc_indices_present.update(int(v) for v in np.unique(vals) if v >= 0)

    missing_from_csv = nc_indices_present - csv_indices
    unused_in_nc = csv_indices - nc_indices_present
    print(f"  Distinct models in {lookup_path.name}: {len(csv_models)} -> {csv_models}")
    if missing_from_csv:
        print(f"  FAIL: index/indices {sorted(missing_from_csv)} appear in the .nc file's "
             f"mem_*_mod arrays but have NO row in {lookup_path.name} -- mapping is incomplete.")
    else:
        print("  OK: every index present in the .nc file has a matching row in the lookup CSV.")
    if unused_in_nc:
        unused_models = [csv_models[i] for i in unused_in_nc if i < len(csv_models)]
        print(f"  NOTE: index/indices {sorted(unused_in_nc)} ({unused_models}) are in the lookup "
             f"CSV but never appear in the .nc file -- not necessarily wrong (that model may have "
             f"had zero valid events), but worth a glance.")

    model_to_index = {m: i for i, m in enumerate(csv_models)}
    label_to_pos = {int(lab): i for i, lab in enumerate(ds["label"].values)}

    df_ok = df_permodel[df_permodel["fit_ok"] == True]  # noqa: E712
    n_checked_total, n_mismatch_total = 0, 0
    for metric in df_ok["metric"].unique():
        df_m = df_ok[df_ok["metric"] == metric]
        sample = df_m.sample(n=min(n_sample, len(df_m)), random_state=seed)
        n_checked, n_mismatch = 0, 0
        for _, r in sample.iterrows():
            label, model = int(r["label"]), r["model"]
            if label not in label_to_pos or model not in model_to_index:
                continue
            ann, gmst = extract_permodel_series(ds, label_to_pos[label], metric, model_to_index[model])
            if len(ann) < 10:
                continue
            warm = dict(mu0=r["mu0"], mu1=r["mu1"], scale=r["scale"], shape=r["shape"])
            try:
                refit = DISTS[r["final_distribution"]]["fit_fast"](ann, gmst, warm)
            except Exception:
                continue
            n_checked += 1
            rel_diff = abs(refit["mu0"] - r["mu0"]) / (abs(r["mu0"]) + 1e-6)
            if rel_diff > tolerance:
                n_mismatch += 1
                print(f"    FAIL: label={label} model={model} metric={metric}: "
                     f"refit mu0={refit['mu0']:.3f} vs recorded {r['mu0']:.3f} "
                     f"(relative diff {rel_diff:.1%}) -- possible index misalignment")
        n_checked_total += n_checked
        n_mismatch_total += n_mismatch
        if n_checked == 0:
            print(f"  NOTE ({metric}): could not sample-check any pairs (no valid fit_ok=True rows?).")
        elif n_mismatch == 0:
            print(f"  OK ({metric}): all {n_checked} sampled pairs re-fit consistently "
                 f"(within {tolerance:.0%}).")
        else:
            print(f"  FAIL ({metric}): {n_mismatch}/{n_checked} sampled pairs did NOT "
                 f"re-fit consistently -- strongly suggests an index misalignment between regions.")

    return len(missing_from_csv) == 0 and n_mismatch_total == 0


# ══════════════════════════════════════════════════════════════════════
# Task building -- reads temporal_pooling_scalable.py's new schema.
# ══════════════════════════════════════════════════════════════════════

def build_era5_tasks(ds, df_attr, metric, regions_to_run=None):
    fit_ok_col = f"{metric}_fit_ok"
    dist_col = f"{metric}_distribution"
    if fit_ok_col not in df_attr.columns:
        return []

    keep_labels = None
    if regions_to_run is not None and "ar6_region" in df_attr.columns:
        keep_labels = set(df_attr[df_attr["ar6_region"].isin(regions_to_run)].index)

    labels_all = ds["label"].values
    tasks = []
    for i, label_raw in enumerate(labels_all):
        label = int(label_raw)
        if label not in df_attr.index:
            continue
        if keep_labels is not None and label not in keep_labels:
            continue
        row = df_attr.loc[label]
        if not bool(row.get(fit_ok_col, False)):
            continue
        dist_key = row.get(dist_col)
        if dist_key not in DISTS:
            continue

        evt_col = f"evt_{metric}_val"
        evt_val = row.get(evt_col, np.nan)
        # BUG FIX: this used to divide by `scale` (1e6 for hv/ahv) again here.
        # evt_hv_val is ALREADY correctly scaled upstream, in
        # temporal_pooling_scalable.py's extract_event_series (matching
        # ann_hv_pad, which is also divided by HV_SCALE there) -- confirmed
        # directly: the raw stored value for a real event (155.06) matched
        # that event's own ann_hv value at its occurrence year exactly.
        # Dividing by `scale` a second time here shrank every event value to
        # ~1e-6 of its correct magnitude, making it look completely
        # unremarkable against the fitted distribution regardless of the fit
        # itself -- this was corrupting PR/RP for every single event and
        # source in the entire pipeline. This is exactly the double-division
        # trap flagged when the original re-multiplication bug (the opposite
        # direction of this same mistake) was fixed further upstream; that
        # warning was not actually acted on when this script was written.
        obs_G = row.get("event_gmst", np.nan)
        if not (pd.notna(evt_val) and pd.notna(obs_G)):
            continue

        ann = ds[f"ann_{metric}"].values[i]
        gmst = ds[f"gmst_{metric}"].values[i]
        valid = np.isfinite(ann) & np.isfinite(gmst)
        ann, gmst = ann[valid], gmst[valid]
        if len(ann) < 10:
            continue

        precomputed_fit0 = dict(mu0=row[f"{metric}_mu0"], mu1=row[f"{metric}_mu1"],
                                scale=row[f"{metric}_scale"], shape=row[f"{metric}_shape"],
                                nll=row[f"{metric}_nll"])
        tasks.append(dict(label=label, metric=metric, ann=ann, gmst=gmst,
                          evt_val=evt_val, obs_G=obs_G, seed=label,
                          dist_key=dist_key, precomputed_fit0=precomputed_fit0))
    return tasks


def extract_permodel_series(ds, pos, metric, member_index):
    mem = ds[f"mem_{metric}_mod"].values[pos]
    ann = ds[f"ann_{metric}_mod"].values[pos]
    gmst = ds[f"gmst_{metric}_mod"].values[pos]
    valid = (mem == member_index) & np.isfinite(ann) & np.isfinite(gmst)
    return ann[valid], gmst[valid]


def build_permodel_tasks(ds, df_attr, df_permodel, metric, member_index_to_model,
                         regions_to_run=None):
    model_to_index = {}
    for idx, model in enumerate(member_index_to_model):
        model_to_index.setdefault(model, idx)  # one member per model -- first (only) occurrence

    keep_labels = None
    if regions_to_run is not None and "ar6_region" in df_attr.columns:
        keep_labels = set(df_attr[df_attr["ar6_region"].isin(regions_to_run)].index)

    label_to_pos = {int(lab): i for i, lab in enumerate(ds["label"].values)}
    df_m = df_permodel[(df_permodel["metric"] == metric) & (df_permodel["fit_ok"] == True)]  # noqa: E712

    tasks = []
    for _, r in df_m.iterrows():
        label = int(r["label"])
        if label not in df_attr.index or label not in label_to_pos:
            continue
        if keep_labels is not None and label not in keep_labels:
            continue
        model = r["model"]
        if model not in model_to_index:
            continue
        member_index = model_to_index[model]

        evt_col = f"evt_{metric}_val_mod"
        evt_val = df_attr.loc[label].get(evt_col, np.nan)
        # Same fix as build_era5_tasks above -- evt_hv_val_mod is also
        # already correctly scaled upstream (matching ann_hv_mod_pad).
        obs_G = df_attr.loc[label].get("event_gmst", np.nan)
        if not (pd.notna(evt_val) and pd.notna(obs_G)):
            continue

        ann, gmst = extract_permodel_series(ds, label_to_pos[label], metric, member_index)
        if len(ann) < 10:
            continue
        dist_key = r["final_distribution"]
        if dist_key not in DISTS:
            continue

        precomputed_fit0 = dict(mu0=r["mu0"], mu1=r["mu1"], scale=r["scale"], shape=r["shape"], nll=r["nll"])
        tasks.append(dict(label=label, model=model, metric=metric, ann=ann, gmst=gmst,
                          evt_val=evt_val, obs_G=obs_G, seed=label,
                          dist_key=dist_key, precomputed_fit0=precomputed_fit0))
    return tasks


# ══════════════════════════════════════════════════════════════════════
# Workers
# ══════════════════════════════════════════════════════════════════════

def _init_worker(nice_level, ionice_class, ionice_value, gof_lookup_path):
    _apply_nice_ionice(nice_level, ionice_class, ionice_value)
    global _GOF_LOOKUP_WORKER
    _GOF_LOOKUP_WORKER = GofLookup(gof_lookup_path) if gof_lookup_path else None


def _fit_one_pair(task):
    try:
        ci = generic_joint_bootstrap(task["ann"], task["gmst"], task["evt_val"], task["obs_G"],
                                     G_PI_GLOBAL, task["dist_key"], task["precomputed_fit0"],
                                     n_boot=N_BOOT_GLOBAL, seed=task["seed"], gof_lookup=_GOF_LOOKUP_WORKER)
        if ci is None:
            return None
        return dict(label=task["label"], model=task["model"], metric=task["metric"],
                   distribution=task["dist_key"], **ci)
    except Exception as e:
        print(f"    ERROR label={task.get('label')} model={task.get('model')}: {e}")
        print(traceback.format_exc())
        return None


def _fit_one_era5_task(task):
    try:
        ci = generic_joint_bootstrap(task["ann"], task["gmst"], task["evt_val"], task["obs_G"],
                                     G_PI_GLOBAL, task["dist_key"], task["precomputed_fit0"],
                                     n_boot=N_BOOT_GLOBAL, seed=task["seed"], gof_lookup=_GOF_LOOKUP_WORKER)
        if ci is None:
            return None
        return dict(label=task["label"], metric=task["metric"], distribution=task["dist_key"], **ci)
    except Exception as e:
        print(f"    ERROR label={task.get('label')}: {e}")
        print(traceback.format_exc())
        return None


# ══════════════════════════════════════════════════════════════════════
# Checkpoint/resume + sharding infrastructure -- UNCHANGED from v1,
# worker_fn-agnostic, needed no changes for the new fitting logic.
# ══════════════════════════════════════════════════════════════════════

def _collect_done_and_attempted(checkpoint_dirs):
    done_keys = set()
    attempted_keys = set()
    for cd in checkpoint_dirs:
        if not cd.exists():
            continue
        for bp in sorted(cd.glob("batch_*.parquet")):
            done_df = pd.read_parquet(bp)
            for _, row in done_df.iterrows():
                if "model" in done_df.columns:
                    done_keys.add((row["label"], row["model"]))
                else:
                    done_keys.add(row["label"])
        att_path = cd / "attempted_keys.parquet"
        if att_path.exists():
            att_df = pd.read_parquet(att_path)
            if "model" in att_df.columns:
                attempted_keys.update(zip(att_df["label"], att_df["model"]))
            else:
                attempted_keys.update(att_df["label"])
    return done_keys, attempted_keys


def run_checkpointed_batches(tasks, checkpoint_dir, workers, batch_size,
                             worker_fn, key_fn, nice, ionice_class, gof_lookup_path,
                             item_label="pair", extra_readonly_dirs=()):
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    done_keys, attempted_keys = _collect_done_and_attempted(
        [checkpoint_dir, *extra_readonly_dirs])
    existing_batches = sorted(checkpoint_dir.glob("batch_*.parquet"))
    attempted_path = checkpoint_dir / "attempted_keys.parquet"

    already_covered = done_keys | attempted_keys
    if existing_batches or attempted_keys:
        extra_note = f" (+{len(extra_readonly_dirs)} read-only dir(s))" if extra_readonly_dirs else ""
        print(f"  Resuming{extra_note}: {len(done_keys):,} {item_label}(s) succeeded, "
             f"{len(attempted_keys - done_keys):,} more previously attempted "
             f"but unfittable (won't be re-attempted) -- "
             f"{len(already_covered):,} covered total.")

    todo_tasks = [t for t in tasks if key_fn(t) not in already_covered]
    print(f"  {len(todo_tasks):,} {item_label}(s) remaining out of {len(tasks):,} total.\n")

    if todo_tasks:
        batch_idx = len(existing_batches)
        n_done_this_run = 0
        t_start = time.time()
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                 initargs=(nice, ionice_class, 4, gof_lookup_path)) as pool:
            for batch_start in range(0, len(todo_tasks), batch_size):
                batch = todo_tasks[batch_start:batch_start + batch_size]
                batch_rows = []
                for task, result in zip(batch, pool.map(worker_fn, batch)):
                    if result is not None:
                        batch_rows.append(result)

                batch_df = pd.DataFrame(batch_rows)
                batch_path = checkpoint_dir / f"batch_{batch_idx:05d}.parquet"
                batch_df.to_parquet(batch_path, index=False)

                batch_keys = [key_fn(t) for t in batch]
                if batch_keys and isinstance(batch_keys[0], tuple):
                    new_attempted_df = pd.DataFrame(
                        {"label": [k[0] for k in batch_keys],
                        "model": [k[1] for k in batch_keys]})
                else:
                    new_attempted_df = pd.DataFrame({"label": batch_keys})
                if attempted_path.exists():
                    new_attempted_df = pd.concat(
                        [pd.read_parquet(attempted_path), new_attempted_df],
                        ignore_index=True)
                new_attempted_df.to_parquet(attempted_path, index=False)

                n_done_this_run += len(batch)
                elapsed = time.time() - t_start
                rate = n_done_this_run / elapsed if elapsed > 0 else 0
                remaining = len(todo_tasks) - n_done_this_run
                eta_h = (remaining / rate / 3600) if rate > 0 else float("nan")
                print(f"  Batch {batch_idx}: {len(batch)} {item_label}(s) attempted, "
                     f"{len(batch_df)} succeeded -> {batch_path}  "
                     f"[{len(already_covered)+n_done_this_run:,}/{len(tasks):,} total, "
                     f"{rate:.3f} {item_label}s/s this run, ETA {eta_h:.1f}h]")
                batch_idx += 1

    all_batches = sorted(checkpoint_dir.glob("batch_*.parquet"))
    if not all_batches:
        return None
    combined = pd.concat([pd.read_parquet(p) for p in all_batches], ignore_index=True)
    return combined


def merge_all_shards(checkpoint_dir_base, metric, num_shards, out_path, item_label="pair"):
    """out_path is an EXPLICIT, full destination path -- see v1's own
    docstring for the exact bug this avoids (both per-model and ERA5
    merges computing the same internal path and silently overwriting
    each other)."""
    metric_dir = checkpoint_dir_base / metric
    all_dirs = [metric_dir] + [
        metric_dir / f"shard_{i}_of_{num_shards}" for i in range(num_shards)]

    all_batches = []
    for d in all_dirs:
        if d.exists():
            all_batches.extend(sorted(d.glob("batch_*.parquet")))

    if not all_batches:
        print(f"  No batches found for metric={metric} across {len(all_dirs)} "
             f"director{'y' if len(all_dirs)==1 else 'ies'} -- nothing to merge.")
        return None

    combined = pd.concat([pd.read_parquet(p) for p in all_batches], ignore_index=True)
    key_cols = ["label", "model"] if "model" in combined.columns else ["label"]
    n_before = len(combined)
    combined = combined.drop_duplicates(subset=key_cols, keep="first")
    n_dropped = n_before - len(combined)
    if n_dropped:
        print(f"  Dropped {n_dropped:,} duplicate {item_label}(s) found across "
             f"multiple shard/original directories (expected occasionally, "
             f"harmless -- see merge_all_shards docstring).")

    combined.to_parquet(out_path, index=False)
    print(f"  Merged {len(all_batches)} batch file(s) across {len(all_dirs)} "
         f"director{'y' if len(all_dirs)==1 else 'ies'} -> "
         f"{len(combined):,} row(s) -> {out_path}")
    return out_path


def run_era5_bootstrap(ds, df_attr, out_dir, metric, args):
    checkpoint_dir_base = out_dir / "bootstrap_ci_era5_batches"
    print(f"{'='*70}\n  ERA5 -- METRIC: {metric.upper()}\n{'='*70}")
    print("  Building task list...")
    t0 = time.time()
    tasks = build_era5_tasks(ds, df_attr, metric, regions_to_run=args.regions)
    print(f"  {len(tasks):,} event(s) to process ({time.time()-t0:.1f}s to build task list)\n")

    metric_dir = checkpoint_dir_base / metric
    if args.num_shards > 1:
        tasks = tasks[args.shard_index::args.num_shards]
        checkpoint_dir = metric_dir / f"shard_{args.shard_index}_of_{args.num_shards}"
        extra_readonly = [metric_dir]
        print(f"  Sharding: this is shard {args.shard_index}/{args.num_shards} -- "
             f"{len(tasks):,} event(s) assigned to this shard.")
    else:
        checkpoint_dir = metric_dir
        extra_readonly = []

    combined = run_checkpointed_batches(
        tasks, checkpoint_dir, args.workers, args.batch_size,
        worker_fn=_fit_one_era5_task, key_fn=lambda t: t["label"],
        nice=args.nice, ionice_class=args.ionice_class, gof_lookup_path=args.gof_lookup_table,
        item_label="event", extra_readonly_dirs=extra_readonly)

    if combined is not None and args.num_shards <= 1:
        out_path = out_dir / f"bootstrap_ci_era5_{metric}.parquet"
        combined.to_parquet(out_path, index=False)
        print(f"\n  Merged -> {len(combined):,} row(s) -> {out_path}")
    elif combined is not None:
        print(f"\n  Shard {args.shard_index}/{args.num_shards} complete -- "
             f"run --merge-shards once ALL shards have finished.")
    print()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--gof-lookup-table", default=None,
                   help="Path to gof_lookup_tables.parquet (build_gof_lookup_tables.py). "
                       "If omitted, gof_bcrit/gof_pass are left NaN/None.")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--g-pi", type=float, default=None)
    p.add_argument("--era5-gmst-path", default=ERA5_GMST_PATH_DEFAULT)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=200)
    p.add_argument("--nice", type=int, default=None)
    p.add_argument("--ionice-class", type=int, default=None, choices=[1, 2, 3])
    p.add_argument("--regions", nargs="+", type=int, default=None)
    p.add_argument("--era5-only", action="store_true", default=False)
    p.add_argument("--skip-era5", action="store_true", default=False)
    p.add_argument("--verify-only", action="store_true", default=False,
                   help="Run the member-index mapping verification (index "
                        "coverage + sampled re-fit consistency) and stop -- "
                        "matches the safety role v1's --verify-only played "
                        "before committing to the full, multi-day run.")
    p.add_argument("--skip-verify", action="store_true", default=False,
                   help="Skip verification entirely and proceed straight to "
                        "the full run. Not recommended before a large run.")
    p.add_argument("--n-verify-events", type=int, default=20)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--merge-shards", action="store_true", default=False)
    args = p.parse_args()

    if args.num_shards > 1 and not (0 <= args.shard_index < args.num_shards):
        raise SystemExit(f"--shard-index must be in [0, {args.num_shards}) -- got {args.shard_index}.")

    out_dir = Path(args.out_dir)

    if args.merge_shards:
        print(f"Merging shards (--num-shards={args.num_shards})...")
        pq_path_check = out_dir / "temporal_pooling_era5_results.parquet"
        df_check = pd.read_parquet(pq_path_check) if pq_path_check.exists() else pd.DataFrame()
        metrics_present = [m for m in METRICS_CANDIDATES if f"{m}_distribution" in df_check.columns]
        for metric in metrics_present:
            print(f"\n{metric.upper()} (per-model):")
            merge_all_shards(out_dir / "bootstrap_ci_batches", metric, args.num_shards,
                            out_dir / f"bootstrap_ci_{metric}.parquet", item_label="pair")
        for metric in metrics_present:
            print(f"\nERA5 {metric.upper()}:")
            merge_all_shards(out_dir / "bootstrap_ci_era5_batches", metric, args.num_shards,
                            out_dir / f"bootstrap_ci_era5_{metric}.parquet", item_label="event")
        return

    global G_PI_GLOBAL, N_BOOT_GLOBAL
    if args.g_pi is not None:
        print(f"Using explicitly-provided --g-pi={args.g_pi}.")
        G_PI_GLOBAL = args.g_pi
    else:
        G_PI_GLOBAL = compute_g_pi_from_era5(args.era5_gmst_path)
        print(f"Computed G_PI automatically from {args.era5_gmst_path}: {G_PI_GLOBAL:.4f}")
    N_BOOT_GLOBAL = args.n_boot

    if args.nice is not None or args.ionice_class is not None:
        print(f"Applying nice={args.nice}, ionice_class={args.ionice_class} to the main process.")
        _apply_nice_ionice(args.nice, args.ionice_class, ionice_value=4)

    if args.gof_lookup_table:
        print(f"Loading GOF lookup table from {args.gof_lookup_table} ...")
        _ = GofLookup(args.gof_lookup_table)  # fail fast here if the file is bad
        print("  OK.")
    else:
        print("WARNING: no --gof-lookup-table given. gof_bcrit/gof_pass will be NaN/None.")

    nc_path = out_dir / "temporal_pooling_era5_results.nc"
    pq_path = out_dir / "temporal_pooling_era5_results.parquet"
    if not nc_path.exists() or not pq_path.exists():
        raise SystemExit(f"{nc_path} or {pq_path} not found -- check --out-dir.")

    ds = xr.open_dataset(nc_path)
    df_attr = pd.read_parquet(pq_path)
    print(f"Loaded {nc_path}  ({ds.sizes['label']:,} events)")
    print(f"G_PI = {G_PI_GLOBAL}, N_BOOT = {N_BOOT_GLOBAL}\n")

    # RMT was fit upstream only if --fit-rmt was used in
    # temporal_pooling_scalable.py -- detected here rather than requiring
    # a matching flag, since it's a property of the input, not a new choice.
    metrics = [m for m in METRICS_CANDIDATES
              if f"{m}_distribution" in df_attr.columns and df_attr[f"{m}_distribution"].notna().any()]
    if not metrics:
        raise SystemExit("No metric with a decided distribution found in "
                        f"{pq_path} -- check that temporal_pooling_scalable.py's "
                        "new Phase B actually ran (hv_distribution should be present).")
    print(f"Metrics detected (upstream ran distribution fitting for): {metrics}\n")

    if args.num_shards > 1:
        print(f"SHARDING ENABLED: this is shard {args.shard_index}/{args.num_shards}.\n")

    permodel_pq_path = out_dir / "temporal_pooling_era5_results_permodel.parquet"
    lookup_path = out_dir / "member_index_to_model.csv"
    have_permodel = permodel_pq_path.exists() and lookup_path.exists()
    if have_permodel:
        df_permodel = pd.read_parquet(permodel_pq_path)
        df_lookup = pd.read_csv(lookup_path).sort_values("member_index")
        member_index_to_model = df_lookup["model"].tolist()
    else:
        print(f"NOTE: {permodel_pq_path if not permodel_pq_path.exists() else lookup_path} "
             f"not found -- per-model bootstrap and verification will be skipped.\n")

    if have_permodel and not args.skip_verify:
        print(f"{'='*70}\n  VERIFY: member-index mapping\n{'='*70}")
        verify_ok = verify_member_index_mapping(ds, df_permodel, lookup_path, n_sample=args.n_verify_events)
        print()
        if args.verify_only:
            print("--verify-only set -- stopping here." + ("" if verify_ok else
                 " Verification FAILED -- do not proceed to the full run until this is resolved."))
            ds.close()
            return
    elif args.verify_only:
        print("--verify-only set but per-model files are missing (or --skip-verify set) -- "
             "nothing to check, stopping.")
        ds.close()
        return
    elif not have_permodel:
        pass
    else:
        print("--skip-verify set -- proceeding WITHOUT the member-index safety check.\n")

    for metric in metrics:
        if not args.skip_era5:
            run_era5_bootstrap(ds, df_attr, out_dir, metric, args)
        if args.era5_only:
            continue

        if not have_permodel:
            continue

        print(f"{'='*70}\n  METRIC: {metric.upper()} (per-model)\n{'='*70}")
        print("  Building task list...")
        t0 = time.time()
        tasks = build_permodel_tasks(ds, df_attr, df_permodel, metric, member_index_to_model,
                                     regions_to_run=args.regions)
        print(f"  {len(tasks):,} (event, model) pairs to process ({time.time()-t0:.1f}s)\n")

        metric_dir = (out_dir / "bootstrap_ci_batches") / metric
        if args.num_shards > 1:
            tasks = tasks[args.shard_index::args.num_shards]
            checkpoint_dir = metric_dir / f"shard_{args.shard_index}_of_{args.num_shards}"
            extra_readonly = [metric_dir]
            print(f"  Sharding: {len(tasks):,} (event, model) pair(s) assigned to this shard.")
        else:
            checkpoint_dir = metric_dir
            extra_readonly = []

        combined = run_checkpointed_batches(
            tasks, checkpoint_dir, args.workers, args.batch_size,
            worker_fn=_fit_one_pair, key_fn=lambda t: (t["label"], t["model"]),
            nice=args.nice, ionice_class=args.ionice_class, gof_lookup_path=args.gof_lookup_table,
            item_label="pair", extra_readonly_dirs=extra_readonly)

        if combined is not None and args.num_shards <= 1:
            out_path = out_dir / f"bootstrap_ci_{metric}.parquet"
            combined.to_parquet(out_path, index=False)
            print(f"\n  Merged -> {len(combined):,} row(s) -> {out_path}")
        elif combined is not None:
            print(f"\n  Shard {args.shard_index}/{args.num_shards} complete -- run --merge-shards "
                 f"once ALL shards have finished.")
        print()

    ds.close()


if __name__ == "__main__":
    main()
