#!/usr/bin/env python
"""
compute_final_attribution_estimates.py
────────────────────────────────────────
Final, weighted, discard-filtered PR and delta-intensity estimates,
combining ERA5 and CMIP6 models with a fixed 50:50 weighting -- built on
top of multi_distribution_gof_check_v3.py's per-(event, source, metric,
distribution) output (with the full bootstrap chain saved).

PIPELINE, per (event, metric):
  1. Select the best-fitting distribution per source (lowest pit_mae),
     same logic as the v3 analysis notebook's Section 3.
  2. Discard rule (CHANGED, see apply_discard_rule): a source fails if
     gof_pass is False (pit_mae > gof_bcrit) OR fout_pvalue < 0.05; if
     MORE THAN HALF of (ERA5 + contributing models) fail, discard the
     event for this metric (--discard-criteria both|gof|fout; 'fout'
     reproduces the old rule described in the rest of this paragraph).
     OLD TEXT: if MORE THAN HALF of (ERA5 + contributing models),
     using each one's own winning distribution, have fout_pvalue < 0.05,
     discard the event for this metric. This is a per-event decision,
     matching Quilcaille et al.'s own "median goodness-of-fit > 0.05 ->
     discard" logic in spirit -- but using fout_pvalue (a binomial
     significance test) rather than their raw fout_frac > 0.05 cutoff,
     per explicit instruction; this is a known, quantified departure
     (verified: fout_pvalue<0.05 requires roughly double the
     outside-band points to trigger, at n=46, compared to their raw
     0.05 fraction cutoff). ALL surviving datasets contribute to the
     weighted estimate regardless of their own individual fit quality --
     confirmed directly in Quilcaille et al.'s own code (figure_goodness/
     figure_decomposition): no per-dataset exclusion beyond the
     event-level discard check.
  3. Model-ensemble combination: WEIGHTED MIXTURE POOLING of each
     surviving model's own full bootstrap chain (log10_pr_boot_full,
     intensity_boot_full), weighted by that model's ClimWIP
     (performance+independence) weight, renormalized over just the
     models actually present for this event. This replaces an earlier,
     simpler "random-effects + inflation" design: pooling needs no
     symmetric/normal-distribution assumption (verified PR's own
     bootstrap distribution is often heavily skewed even in log space),
     and inter-model disagreement widens the pooled result automatically
     -- verified directly: three individually-confident but disagreeing
     synthetic models pool to an honestly wide range, while three
     genuinely agreeing models pool to a properly narrow one, with no
     separate heterogeneity-detection step needed at all.
  4. Obs+model merge: the SAME weighted mixture pooling, now with
     exactly two components -- ERA5's own bootstrap chain (weight 0.5)
     and the already-pooled model-ensemble chain from step 3 (weight
     0.5) -- fixed and unconditional, regardless of whether obs and
     models agree (per explicit instruction; this is a known departure
     from WWA's own conditional "average if they agree, else widen or
     abandon" language, and from a literal reading of Quilcaille et al.'s
     0.5*(obs+mod) formula, which is computed the same way but was
     confirmed unconditional in their own code too).
  5. wwa_gof_pass: computed and reported per (event, model) as a
     DIAGNOSTIC-ONLY column, never used for filtering. Genuinely
     reinterpreted from Quilcaille/Philip et al.'s own sigma/xi
     CI-overlap check, which is GEV-specific and does not directly
     generalize here, since different sources can select DIFFERENT
     winning distribution families (a model's shape parameter and
     ERA5's shape parameter are not directly comparable if one selected
     skew-normal and the other GEV). The check used here instead compares
     each source's OWN fitted quantile (evaluated at a fixed probability
     level, in original physical units) against the OTHER source's own
     bootstrap CI for that same quantile -- family-agnostic, and the
     same underlying question (do these two sources' fitted
     distributions actually agree at the shape/tail level) as the
     original check.
  6. RETURN PERIODS (added): per-resample chains of log10(return period)
     of the event value in the event-year climate (rp_now = 1/p_now) and
     in the preindustrial climate (rp_pi = 1/p_pi) are RECOMPUTED from the
     saved parameter chains (mu0/mu1/scale/shape_boot_full) with the same
     formulas bootstrap_permodel_ci.py uses for PR (loc = mu0 + mu1*G), and
     then pooled EXACTLY like the PR chains (steps 3-4). Output columns:
     {era5,model,final}_log10rp_{now,pi}_{median,p2_5,p97_5} and the
     linear versions {era5,model,final}_rp_{now,pi}_{median,p2_5,p97_5}
     (years). The existing PR/intensity columns are NOT affected (the
     return-period pools use their own seeds, seed+4 ... seed+8).
     rp_check_era5_median_abs_diff is a built-in consistency check: median
     |recomputed log10 PR - saved log10_pr_boot_full| for ERA5's chain
     (should be ~0; float32 parameter storage allows small differences).

DELIBERATE SCOPE LIMIT: this script produces ONE averaged PR and ONE
averaged intensity-change estimate per event/metric -- it does NOT
attempt to average raw distribution parameters (mu0/mu1/scale/shape)
across sources, because these are not comparable when different sources
select different distribution families (a skew-normal's shape parameter
and a GEV's shape parameter measure fundamentally different things).
Flagging this explicitly rather than silently dropping the "one
averaged estimate per parameter" part of the original request.

Usage:
    python compute_final_attribution_estimates.py \\
        --bootstrap-dir final_clean_rerun \\
        --weights-parquet weights_all_regions.parquet \\
        --attr-parquet temporal_pooling_era5_results.parquet \\
        --n-pool 20000 --seed 0 --workers 8 \\
        --out-path final_attribution_estimates.parquet

    # timing test on the first 200 events, with and without return periods:
    python compute_final_attribution_estimates.py ... --max-events 200 --out-path /tmp/test.parquet
    python compute_final_attribution_estimates.py ... --max-events 200 --skip-return-periods --out-path /tmp/test2.parquet
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")           # avoid thread oversubscription when using several worker processes

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import genextreme, skewnorm, powernorm


from config import ERA5_GMST_FILE as ERA5_GMST_PATH_DEFAULT


# ══════════════════════════════════════════════════════════════════════
# Weighted mixture pooling -- verified directly: honestly widens for
# disagreeing sources, stays properly narrow for agreeing ones, and
# correctly reduces (without zeroing) a downweighted outlier's pull.
# ══════════════════════════════════════════════════════════════════════

def weighted_mixture_pool(chains, weights, n_pool=20000, seed=0):
    """chains: list of 1D arrays (each source's own full bootstrap
    draws). weights: per-source weight (need not be pre-normalized).
    Returns a single pooled array of length n_pool."""
    rng = np.random.default_rng(seed)
    weights = np.asarray(weights, dtype=float)
    weights = weights / weights.sum()
    chain_idx = rng.choice(len(chains), size=n_pool, p=weights)
    pooled = np.empty(n_pool, dtype=np.float64)
    for k in range(len(chains)):
        mask = chain_idx == k
        n_k = mask.sum()
        if n_k > 0:
            pooled[mask] = rng.choice(chains[k], size=n_k, replace=True)
    return pooled


def summarize_pooled(pooled):
    # method="lower" avoids a real numpy issue: default linear
    # interpolation computes inf + fraction*(inf-inf) = NaN whenever both
    # neighboring sorted values it interpolates between are +/-inf (which
    # legitimately happens here -- an inf-dominated pool is a valid,
    # meaningful result, e.g. "essentially certain" PR). Verified
    # directly: default method gave NaN on an inf-heavy array where
    # method="lower"/"higher" correctly gave inf. np.median has no
    # interpolation-method parameter, so it's replaced with
    # percentile(50, method="lower") for the same reason.
    return dict(median=float(np.percentile(pooled, 50, method="lower")),
               p2_5=float(np.percentile(pooled, 2.5, method="lower")),
               p97_5=float(np.percentile(pooled, 97.5, method="lower")))


# ══════════════════════════════════════════════════════════════════════
# Step 1: load bootstrap_permodel_ci.py's ACTUAL output directly.
#
# REPLACES an earlier version of this function that expected v3's
# original per-family-folder structure (results_dir/gev/gev_results.parquet,
# etc.) and did its own lowest-pit_mae selection across three separate
# files. That structure no longer exists: temporal_pooling_scalable.py's
# Phase B now DECIDES the family per event (cheap-screen + plurality vote
# across all sources) BEFORE bootstrap_permodel_ci.py ever runs, so each
# source only ever gets bootstrapped once, with its one, already-decided
# family. bootstrap_permodel_ci.py's own output --
# bootstrap_ci_era5_{metric}.parquet and bootstrap_ci_{metric}.parquet --
# already has exactly one row per (event, source, metric), each already
# carrying its own "distribution" column. There is no more 3-way choice
# left to make here; this step is now just loading and tagging, not
# selecting.
# ══════════════════════════════════════════════════════════════════════

def load_bootstrap_results(bootstrap_dir, metrics=("hv", "rmt")):
    """bootstrap_dir: the SAME --out-dir bootstrap_permodel_ci.py was run
    with (temporal_pooling_scalable.py's out-dir). Returns one combined
    DataFrame across every metric actually found, with a "source" column
    ("ERA5" or the model name) -- this IS the "winners" table; no further
    selection step is needed."""
    dfs = []
    for metric in metrics:
        era5_path = bootstrap_dir / f"bootstrap_ci_era5_{metric}.parquet"
        if era5_path.exists():
            d = pd.read_parquet(era5_path)
            d["source"] = "ERA5"
            d["metric"] = metric
            dfs.append(d)
        model_path = bootstrap_dir / f"bootstrap_ci_{metric}.parquet"
        if model_path.exists():
            d = pd.read_parquet(model_path)
            d["source"] = d["model"]
            d["metric"] = metric
            dfs.append(d)
    if not dfs:
        raise SystemExit(f"No bootstrap_ci_*.parquet files found under {bootstrap_dir} for "
                        f"metrics {metrics} -- check that bootstrap_permodel_ci.py has been run.")
    return pd.concat(dfs, ignore_index=True)


# ══════════════════════════════════════════════════════════════════════
# Step 2: discard rule -- per (event, metric).
#
# CHANGED: a source now counts as FAILING if EITHER criterion fails
# (criteria="both", the default):
#   - gof : gof_pass is False, i.e. pit_mae > gof_bcrit (the Monte Carlo
#           critical value from the lookup table). This is the actual
#           goodness-of-fit test of the distribution family.
#   - fout: fout_pvalue < 0.05 (the previous, only criterion). Verified on
#           synthetic data that this does NOT detect a wrong family (the
#           bootstrap band is centred on the point-estimate curve itself);
#           it is kept as a stability check only.
# The event is discarded if MORE THAN HALF of its sources fail.
# A source whose gof_pass is missing (None/NaN: no lookup table given, or
# no critical value for it) is NOT counted as failing the gof criterion;
# these are counted in n_gof_missing so they stay visible.
# ══════════════════════════════════════════════════════════════════════

def source_fail_flags(winners, criteria="both"):
    """Per-source failure flag with exactly the same definition as in apply_discard_rule (bool array aligned to winners)."""
    use_gof, use_fout = criteria in ("both", "gof"), criteria in ("both", "fout")
    fail_fout = (winners["fout_pvalue"] < 0.05).to_numpy()
    if "gof_pass" in winners.columns:
        fail_gof = winners["gof_pass"].map(lambda v: v is not None and v == False).to_numpy(dtype=bool)  # noqa: E712
    else:
        fail_gof = np.zeros(len(winners), dtype=bool)
    return (fail_fout & use_fout) | (fail_gof & use_gof)


def apply_discard_rule(winners, criteria="both"):
    use_gof = criteria in ("both", "gof")
    use_fout = criteria in ("both", "fout")
    has_gof_col = "gof_pass" in winners.columns
    if use_gof and (not has_gof_col or winners["gof_pass"].isna().all()):
        raise SystemExit("gof_pass is missing or empty in the bootstrap output -- "
                         "bootstrap_permodel_ci.py was probably run without "
                         "--gof-lookup-table. Rerun it with the table, or use "
                         "--discard-criteria fout to reproduce the old rule.")
    w = winners[["label", "metric"]].copy()
    w["fail_fout"] = (winners["fout_pvalue"] < 0.05).to_numpy()
    if has_gof_col:
        # explicit comparison: None/NaN must NOT count as a failure
        w["fail_gof"] = winners["gof_pass"].map(lambda v: v is not None and v == False).to_numpy(dtype=bool)  # noqa: E712
        w["gof_missing"] = winners["gof_pass"].isna().to_numpy()
    else:
        w["fail_gof"] = False
        w["gof_missing"] = True
    w["fail_any"] = (w["fail_fout"] & use_fout) | (w["fail_gof"] & use_gof)

    keep_flags = []
    for (label, metric), grp in w.groupby(["label", "metric"]):
        n_total = len(grp)
        n_fail_any = int(grp["fail_any"].sum())
        keep_flags.append(dict(
            label=label, metric=metric, n_total=n_total,
            n_unstable=int(grp["fail_fout"].sum()),      # unchanged meaning: fout_pvalue < 0.05
            n_fail_gof=int(grp["fail_gof"].sum()),       # pit_mae > gof_bcrit
            n_fail_any=n_fail_any,                       # fails the criteria actually applied
            n_gof_missing=int(grp["gof_missing"].sum()),
            keep_event=n_fail_any <= n_total / 2))
    return pd.DataFrame(keep_flags)


# ══════════════════════════════════════════════════════════════════════
# Step 5: family-agnostic WWA-style GoF flag (diagnostic only)
# ══════════════════════════════════════════════════════════════════════

def wwa_gof_flag(row_a, row_b, q_check=0.9):
    """Does row_a's fitted quantile at q_check fall within row_b's own
    bootstrap CI for that quantile, and vice versa? Uses the already-
    saved joint bootstrap PIT band (pit_lo/pit_hi) evaluated at the
    nearest available rank to q_check, in place of re-deriving a fresh
    quantile CI -- avoids needing to refit anything for this
    diagnostic-only check."""
    def _nearest_rank_value(row, q):
        n = len(row["pit_med"])
        idx = int(round(q * n)) - 1
        idx = max(0, min(n - 1, idx))
        return row["pit_lo"][idx], row["pit_hi"][idx]

    try:
        lo_a, hi_a = _nearest_rank_value(row_a, q_check)
        lo_b, hi_b = _nearest_rank_value(row_b, q_check)
    except Exception:
        return None
    # both sides must "agree" for a pass -- matching the original AND framing
    return bool((lo_a <= hi_b) and (lo_b <= hi_a))


def compute_wwa_gof_flags(winners):
    rows = []
    for (label, metric), grp in winners.groupby(["label", "metric"]):
        era5_rows = grp[grp["source"] == "ERA5"]
        if era5_rows.empty:
            continue
        era5_row = era5_rows.iloc[0]
        for _, model_row in grp[grp["source"] != "ERA5"].iterrows():
            flag = wwa_gof_flag(model_row, era5_row)
            rows.append(dict(label=label, metric=metric, model=model_row["source"], wwa_gof_pass=flag))
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════
# Steps 3-4: weighted model-ensemble pooling, then 50:50 obs+model merge
# ══════════════════════════════════════════════════════════════════════

def _clean_chain(raw):
    """Drops NaN (genuinely undefined, e.g. inf-inf from a doubly-underflowed
    bootstrap resample) while KEEPING +/-inf (a valid, meaningful
    "essentially certain/impossible" PR value) -- np.median/np.percentile
    propagate NaN across the WHOLE result if even one element is NaN, so
    an unfiltered chain can silently poison an entire summary statistic
    even when only a small fraction of draws were undefined. Verified
    directly: chains with up to 70% NaN content (from deliberately extreme
    test event values) were producing an all-NaN final result before this
    fix. Returns None if nothing valid remains."""
    arr = np.asarray(raw, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    return arr if len(arr) else None


# ══════════════════════════════════════════════════════════════════════
# Step 6 (added): return-period chains recomputed from the saved
# parameter chains
# ══════════════════════════════════════════════════════════════════════

def compute_g_pi_from_era5(path=ERA5_GMST_PATH_DEFAULT):
    """Same definition as bootstrap_permodel_ci.py: G_PI = -mean(GMST anomaly 1980-2025)."""
    import xarray as xr
    ds = xr.open_dataset(path)
    v = "t2m" if "t2m" in ds else list(ds.data_vars)[0]
    g = float(ds[v].sel(time=slice("1980", "2025")).mean().values)
    ds.close()
    return -g


def _logsf(dist_key, v, loc, scale, shape):
    if dist_key == "gev":       return genextreme.logsf(v, -shape, loc=loc, scale=scale)   # shape = -scipy c
    if dist_key == "skewnorm":  return skewnorm.logsf(v, shape, loc=loc, scale=scale)
    if dist_key == "powernorm": return powernorm.logsf(v, shape, loc=loc, scale=scale)
    raise ValueError(f"unknown distribution {dist_key}")


def rp_chains_from_params(row, evt_val, obs_G, g_pi):
    """Per-resample chains of log10(return period) in the event-year climate (rp_now) and the preindustrial
    climate (rp_pi), recomputed from the saved parameter chains exactly as bootstrap_permodel_ci.py computes
    PR (loc = mu0 + mu1*G). NaN dropped, +inf kept (same convention as _clean_chain).
    Returns (chain_now, chain_pi, check) where check = median |recomputed log10 PR - saved log10_pr_boot_full|."""
    try:
        dist_key = row["distribution"]
        mu0, mu1, scale, shape = (np.asarray(row[f"{k}_boot_full"], dtype=np.float64) for k in ("mu0", "mu1", "scale", "shape"))
        with np.errstate(all="ignore"):
            lp_now = _logsf(dist_key, evt_val, mu0 + mu1 * obs_G, scale, shape)
            lp_pi  = _logsf(dist_key, evt_val, mu0 + mu1 * g_pi,  scale, shape)
            ln10 = np.log(10.0)
            saved = np.asarray(row["log10_pr_boot_full"], dtype=np.float64)
            rec = (lp_now - lp_pi) / ln10
            both = np.isfinite(rec) & np.isfinite(saved)
            check = float(np.median(np.abs(rec[both] - saved[both]))) if both.any() else np.nan
            return _clean_chain(-lp_now / ln10), _clean_chain(-lp_pi / ln10), check
    except Exception:
        return None, None, np.nan


def _isf(dist_key, q, loc, scale, shape):
    if dist_key == "gev":       return genextreme.isf(q, -shape, loc=loc, scale=scale)     # same sign convention as _logsf
    if dist_key == "skewnorm":  return skewnorm.isf(q, shape, loc=loc, scale=scale)
    if dist_key == "powernorm": return powernorm.isf(q, shape, loc=loc, scale=scale)
    raise ValueError(f"unknown distribution {dist_key}")


RP_FIXED_YEARS = 10   # default for --rp-fixed-years


def rp_fixed_rarity_chain(row, obs_G, g_pi, T=RP_FIXED_YEARS):
    """Per-resample chain of log10(PREINDUSTRIAL return period) of the event-year 1-in-T-year level:
    x_T = level with exceedance probability 1/T in the event-year climate (loc = mu0 + mu1*obs_G), then its
    return period in the preindustrial climate (loc = mu0 + mu1*g_pi). = log10(T) + log10 PR evaluated at x_T,
    i.e. the climate-change shift at FIXED current rarity, independent of the observed event's magnitude.
    NaN dropped, +inf kept (x_T beyond a bounded preindustrial GEV tail)."""
    try:
        dist_key = row["distribution"]
        mu0, mu1, scale, shape = (np.asarray(row[f"{k}_boot_full"], dtype=np.float64) for k in ("mu0", "mu1", "scale", "shape"))
        with np.errstate(all="ignore"):
            x_T = _isf(dist_key, 1.0 / T, mu0 + mu1 * obs_G, scale, shape)
            lp_pi = _logsf(dist_key, x_T, mu0 + mu1 * g_pi, scale, shape)
            return _clean_chain(-lp_pi / np.log(10.0))
    except Exception:
        return None


def _to_linear(x):
    # 10**x overflows to inf in float64 well before x=300 -> report inf directly
    return float(10 ** x) if x < 300 else np.inf


_NAN_SUMMARY = dict(median=np.nan, p2_5=np.nan, p97_5=np.nan)


def _is_failed(row, exclude_failed):
    """True if exclude_failed is on and this source failed the fit checks (column 'src_fail', set in main() with the same
    criteria as the discard rule: gof_pass False and/or fout_pvalue < 0.05; a missing gof_pass does NOT count as failing)."""
    if not exclude_failed:
        return False
    try:
        return bool(row["src_fail"])
    except (KeyError, TypeError, ValueError):
        return False


def process_event_metric(label, metric, grp, weights_lookup, n_pool, seed, rp_ctx=None, exclude_failed=False):
    """exclude_failed=False (default): every source contributes (original behaviour).
    exclude_failed=True: sources that failed the fit checks (src_fail) are left out of the POOLS that make the final estimate
      (ERA5 failed -> final = model pool only; all models failed -> final = ERA5 only; both -> no estimate).
      The era5_* columns still describe ERA5 itself; the model_* columns describe the models that were used."""
    era5_rows = grp[grp["source"] == "ERA5"]
    model_rows = grp[grp["source"] != "ERA5"]
    if era5_rows.empty or model_rows.empty:
        return None
    era5_row = era5_rows.iloc[0]
    era5_failed = _is_failed(era5_row, exclude_failed)
    use_era5 = not era5_failed

    model_weights, model_chains_pr, model_chains_int, used_names = [], [], [], []
    n_valid_models, n_models_failed = 0, 0
    for _, mrow in model_rows.iterrows():
        w = weights_lookup.get(mrow["source"])
        if w is None or not np.isfinite(w) or w <= 0:
            continue
        chain_pr = _clean_chain(mrow["log10_pr_boot_full"])
        chain_int = _clean_chain(mrow["intensity_boot_full"])
        if chain_pr is None or chain_int is None:
            continue
        n_valid_models += 1
        if _is_failed(mrow, exclude_failed):
            n_models_failed += 1
            continue
        model_weights.append(w)
        model_chains_pr.append(chain_pr)
        model_chains_int.append(chain_int)
        used_names.append(mrow["source"])

    if n_valid_models == 0:
        return None
    have_models = len(model_weights) > 0

    era5_chain_pr = _clean_chain(era5_row["log10_pr_boot_full"])
    era5_chain_int = _clean_chain(era5_row["intensity_boot_full"])
    if era5_chain_pr is None or era5_chain_int is None:
        return None
    if not have_models and not use_era5:
        return None                                     # every source failed the checks (only possible with exclude_failed)

    # Step 3: pool across (stable) models, weighted by (renormalized) ClimWIP weight
    if have_models:
        model_pool_pr = weighted_mixture_pool(model_chains_pr, model_weights, n_pool=n_pool, seed=seed)
        model_pool_int = weighted_mixture_pool(model_chains_int, model_weights, n_pool=n_pool, seed=seed + 1)
        model_summary_pr, model_summary_int = summarize_pooled(model_pool_pr), summarize_pooled(model_pool_int)
    else:
        model_pool_pr = model_pool_int = None
        model_summary_pr = model_summary_int = _NAN_SUMMARY

    # Step 4: fixed 50:50 pool of ERA5's own chain and the model-ensemble pool (a single component keeps weight 1)
    comps_pr = ([era5_chain_pr] if use_era5 else []) + ([model_pool_pr] if have_models else [])
    comps_int = ([era5_chain_int] if use_era5 else []) + ([model_pool_int] if have_models else [])
    final_pool_pr = weighted_mixture_pool(comps_pr, [1.0] * len(comps_pr), n_pool=n_pool, seed=seed + 2)
    final_pool_int = weighted_mixture_pool(comps_int, [1.0] * len(comps_int), n_pool=n_pool, seed=seed + 3)

    # ERA5's own uncertainty range (always summarised, also when ERA5 is left out of the final pool)
    era5_summary_pr = summarize_pooled(era5_chain_pr)
    era5_summary_int = summarize_pooled(era5_chain_int)
    final_summary_pr = summarize_pooled(final_pool_pr)
    final_summary_int = summarize_pooled(final_pool_int)

    # ── return periods (event-year and preindustrial), pooled exactly like the PR chains ──
    # own seeds (seed+4 ... seed+8) so the PR/intensity pools above are unchanged
    rp_out = {}
    if rp_ctx is not None:
        era5_now, era5_pi, era5_check = rp_chains_from_params(era5_row, rp_ctx["evt_era5"], rp_ctx["obs_G"], rp_ctx["g_pi"])
        m_now, m_pi, m_w = [], [], []
        for _, mrow in model_rows.iterrows():
            w = weights_lookup.get(mrow["source"])
            if w is None or not np.isfinite(w) or w <= 0:
                continue
            if _is_failed(mrow, exclude_failed):
                continue
            a_, b_, _chk = rp_chains_from_params(mrow, rp_ctx["evt_model"], rp_ctx["obs_G"], rp_ctx["g_pi"])
            if a_ is None or b_ is None:
                continue
            m_now.append(a_); m_pi.append(b_); m_w.append(w)
        if era5_now is not None and era5_pi is not None and (m_w or use_era5):
            for name, chain_e, chains_m, s0 in (("rp_now", era5_now, m_now, 4), ("rp_pi", era5_pi, m_pi, 7)):
                model_pool = weighted_mixture_pool(chains_m, m_w, n_pool=n_pool, seed=seed + s0) if m_w else None
                comps = ([chain_e] if use_era5 else []) + ([model_pool] if model_pool is not None else [])
                final_pool = weighted_mixture_pool(comps, [1.0] * len(comps), n_pool=n_pool, seed=seed + s0 + 1)
                for src, arr in (("era5", chain_e), ("model", model_pool), ("final", final_pool)):
                    s = summarize_pooled(arr) if arr is not None else _NAN_SUMMARY
                    for k in ("median", "p2_5", "p97_5"):
                        rp_out[f"{src}_log10{name}_{k}"] = s[k]          # e.g. final_log10rp_now_p2_5
                        rp_out[f"{src}_{name}_{k}"] = _to_linear(s[k])   # e.g. final_rp_now_p2_5 (years)
            rp_out["rp_check_era5_median_abs_diff"] = era5_check            # recomputed vs saved log10 PR chain (should be ~0)

            # preindustrial return period of the event-year 1-in-T-year level (fixed current rarity), same pooling;
            # own model list so the rp_now / rp_pi pools above stay exactly as before; own seeds (seed+10, seed+11)
            T = rp_ctx.get("rp_fixed_years", RP_FIXED_YEARS)
            fix_e = rp_fixed_rarity_chain(era5_row, rp_ctx["obs_G"], rp_ctx["g_pi"], T)
            fix_m, fix_w = [], []
            for _, mrow in model_rows.iterrows():
                w = weights_lookup.get(mrow["source"])
                if w is None or not np.isfinite(w) or w <= 0 or _is_failed(mrow, exclude_failed):
                    continue
                c_ = rp_fixed_rarity_chain(mrow, rp_ctx["obs_G"], rp_ctx["g_pi"], T)
                if c_ is not None:
                    fix_m.append(c_); fix_w.append(w)
            if fix_e is not None and (fix_w or use_era5):
                model_pool = weighted_mixture_pool(fix_m, fix_w, n_pool=n_pool, seed=seed + 10) if fix_w else None
                comps = ([fix_e] if use_era5 else []) + ([model_pool] if model_pool is not None else [])
                final_pool = weighted_mixture_pool(comps, [1.0] * len(comps), n_pool=n_pool, seed=seed + 11)
                for src, arr in (("era5", fix_e), ("model", model_pool), ("final", final_pool)):
                    s = summarize_pooled(arr) if arr is not None else _NAN_SUMMARY
                    for k in ("median", "p2_5", "p97_5"):
                        rp_out[f"{src}_log10rp_pi_fixed_{k}"] = s[k]       # e.g. final_log10rp_pi_fixed_median
                        rp_out[f"{src}_rp_pi_fixed_{k}"] = _to_linear(s[k])
            rp_out["rp_fixed_years"] = T

    def _to_linear_pr(log10pr_value):
        # Same overflow guard as final_pr_* below -- 10**x overflows to inf
        # in float64 well before x=300, so anything at or beyond that is
        # reported as inf directly rather than raising or silently
        # producing garbage.
        return float(10 ** log10pr_value) if log10pr_value < 300 else np.inf

    result = dict(
        label=label, metric=metric,
        n_models_used=len(model_weights),
        models_used=",".join(used_names),
        n_models_excluded_failed=n_models_failed,
        era5_excluded_failed=bool(era5_failed),
        model_log10pr_median=model_summary_pr["median"], model_log10pr_p2_5=model_summary_pr["p2_5"],
        model_log10pr_p97_5=model_summary_pr["p97_5"],
        model_pr_median=_to_linear_pr(model_summary_pr["median"]),
        model_pr_p2_5=_to_linear_pr(model_summary_pr["p2_5"]),
        model_pr_p97_5=_to_linear_pr(model_summary_pr["p97_5"]),
        model_intensity_median=model_summary_int["median"], model_intensity_p2_5=model_summary_int["p2_5"],
        model_intensity_p97_5=model_summary_int["p97_5"],
        era5_log10pr_median=era5_summary_pr["median"], era5_log10pr_p2_5=era5_summary_pr["p2_5"],
        era5_log10pr_p97_5=era5_summary_pr["p97_5"],
        era5_pr_median=_to_linear_pr(era5_summary_pr["median"]),
        era5_pr_p2_5=_to_linear_pr(era5_summary_pr["p2_5"]),
        era5_pr_p97_5=_to_linear_pr(era5_summary_pr["p97_5"]),
        era5_intensity_median=era5_summary_int["median"], era5_intensity_p2_5=era5_summary_int["p2_5"],
        era5_intensity_p97_5=era5_summary_int["p97_5"],
        final_log10pr_median=final_summary_pr["median"], final_log10pr_p2_5=final_summary_pr["p2_5"],
        final_log10pr_p97_5=final_summary_pr["p97_5"],
        final_pr_median=_to_linear_pr(final_summary_pr["median"]),
        final_pr_p2_5=_to_linear_pr(final_summary_pr["p2_5"]),
        final_pr_p97_5=_to_linear_pr(final_summary_pr["p97_5"]),
        final_intensity_median=final_summary_int["median"], final_intensity_p2_5=final_summary_int["p2_5"],
        final_intensity_p97_5=final_summary_int["p97_5"],
    )
    result.update(rp_out)
    return result


def _run_task(t):
    """Top-level (picklable) wrapper so events can be processed in worker processes."""
    return process_event_metric(*t)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--bootstrap-dir", required=True, type=Path,
                   help="The SAME --out-dir bootstrap_permodel_ci.py was run with "
                       "(temporal_pooling_scalable.py's out-dir) -- reads "
                       "bootstrap_ci_era5_<metric>.parquet and bootstrap_ci_<metric>.parquet "
                       "directly from it.")
    p.add_argument("--weights-parquet", required=True, type=Path)
    p.add_argument("--attr-parquet", required=True, type=Path)
    p.add_argument("--n-pool", type=int, default=20000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-path", required=True, type=Path)
    p.add_argument("--g-pi", type=float, default=None,
                   help="Preindustrial GMST covariate; default computed from ERA5 as in bootstrap_permodel_ci.py")
    p.add_argument("--era5-gmst-path", default=ERA5_GMST_PATH_DEFAULT)
    p.add_argument("--skip-return-periods", action="store_true", default=False)
    p.add_argument("--rp-fixed-years", type=float, default=RP_FIXED_YEARS,
                   help="T for the extra output final_rp_pi_fixed_*: preindustrial return period of the level that is a "
                        "1-in-T-year event in the event-year climate (default 10).")
    p.add_argument("--workers", type=int, default=8, help="Worker processes for the per-event pooling")
    p.add_argument("--max-events", type=int, default=None, help="Process only the first N kept events (timing tests)")
    p.add_argument("--discard-criteria", choices=["both", "gof", "fout"], default="both",
                   help="Which per-source criteria count as a failed fit: 'gof' = gof_pass is False "
                        "(pit_mae > gof_bcrit), 'fout' = fout_pvalue < 0.05 (the old rule), "
                        "'both' = either one (default).")
    p.add_argument("--exclude-failed-sources", action="store_true", default=False,
                   help="Leave sources that FAIL the fit checks (same criteria as --discard-criteria: gof_pass False and/or "
                        "fout_pvalue < 0.05) out of the pools that make the FINAL estimate. ERA5 failed -> models only; "
                        "all models failed -> ERA5 only; both -> no estimate. The event-discard rule is NOT changed. "
                        "Use a different --out-path so the default result is kept.")
    args = p.parse_args()
    exclude_failed = args.exclude_failed_sources

    print("Loading bootstrap_permodel_ci.py results...")
    winners = load_bootstrap_results(args.bootstrap_dir)
    print(f"  {len(winners):,} (event, source, metric) row(s) loaded -- "
         f"each already carries its own decided distribution, no selection needed.")
    if exclude_failed:
        winners["src_fail"] = source_fail_flags(winners, args.discard_criteria)
        f = winners["src_fail"]
        print(f"Excluding failed sources from the final pools (criteria={args.discard_criteria}): "
              f"{f.sum():,} of {len(winners):,} source rows ({f.mean():.1%}); ERA5 rows {f[winners['source'] == 'ERA5'].mean():.1%}.")

    print(f"Applying discard rule (criteria={args.discard_criteria}; event discarded if > half of sources fail)...")
    discard_df = apply_discard_rule(winners, criteria=args.discard_criteria)
    kept = discard_df[discard_df["keep_event"]]
    print(f"  {len(kept):,}/{len(discard_df):,} (event, metric) combination(s) kept.")
    half = discard_df["n_total"] / 2
    print(f"  For comparison -- would be discarded by fout alone: {(discard_df['n_unstable'] > half).sum():,}; "
          f"by gof_pass alone: {(discard_df['n_fail_gof'] > half).sum():,}; "
          f"sources with missing gof_pass: {discard_df['n_gof_missing'].sum():,}.")

    print("Computing WWA-style GoF flags (diagnostic only, not used for filtering)...")
    wwa_df = compute_wwa_gof_flags(winners)
    if len(wwa_df):
        print(f"  {wwa_df['wwa_gof_pass'].mean():.1%} of (event, model) pairs would pass "
             f"WWA's own sigma/xi-equivalent CI-overlap check.")

    print("Loading region mapping and weights...")
    want = ["ar6_region", "event_gmst"] + [f"evt_{m}_val" for m in ("hv", "rmt")] + [f"evt_{m}_val_mod" for m in ("hv", "rmt")]
    have = set(pq.ParquetFile(args.attr_parquet).schema_arrow.names)
    attr = pd.read_parquet(args.attr_parquet, columns=[c for c in want if c in have])
    G_PI = None if args.skip_return_periods else (args.g_pi if args.g_pi is not None else compute_g_pi_from_era5(args.era5_gmst_path))
    if G_PI is not None:
        print(f"Return periods: G_PI = {G_PI:.4f}")
    weights_all = pd.read_parquet(args.weights_parquet)

    kept_rows = kept.to_dict("records")
    if args.max_events:
        kept_rows = kept_rows[:args.max_events]

    def _build(krow):
        label, metric = krow["label"], krow["metric"]
        grp = winners[(winners.label == label) & (winners.metric == metric)]
        region_number = attr.loc[label, "ar6_region"] if label in attr.index else None
        region_weights = weights_all[weights_all["region_number"] == region_number]
        weights_lookup = dict(zip(region_weights["model"], region_weights["weight"]))

        def _a(col):
            return attr.at[label, col] if (label in attr.index and col in attr.columns) else np.nan
        rp_ctx = None if G_PI is None else dict(g_pi=G_PI, obs_G=_a("event_gmst"),
                                                evt_era5=_a(f"evt_{metric}_val"), evt_model=_a(f"evt_{metric}_val_mod"),
                                                rp_fixed_years=args.rp_fixed_years)
        return (label, metric, grp, weights_lookup, args.n_pool, args.seed + int(label), rp_ctx, exclude_failed)

    print(f"Pooling model ensembles and merging with ERA5 (50:50) -- {len(kept_rows):,} events, {args.workers} worker(s)...")
    results, t0, BATCH = [], time.time(), 200
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i in range(0, len(kept_rows), BATCH):
            tasks = [_build(k) for k in kept_rows[i:i + BATCH]]
            for res in ex.map(_run_task, tasks, chunksize=4):
                if res is not None:
                    results.append(res)
            done, el = min(i + BATCH, len(kept_rows)), time.time() - t0
            print(f"  {done:,}/{len(kept_rows):,} events | {el/60:.1f} min | ETA {el/done*(len(kept_rows)-done)/60:.1f} min", flush=True)

    out_df = pd.DataFrame(results)
    out_df = out_df.merge(discard_df, on=["label", "metric"], how="right")
    out_df = out_df.merge(wwa_df.groupby(["label", "metric"])["wwa_gof_pass"].mean().rename("wwa_gof_pass_frac"),
                          on=["label", "metric"], how="left")
    out_df.to_parquet(args.out_path, index=False)

    if "rp_check_era5_median_abs_diff" in out_df.columns:
        c = out_df["rp_check_era5_median_abs_diff"].dropna()
        print(f"  return-period check: median |recomputed - saved log10 PR chain| = {c.median():.2e}; "
              f"{(c > 0.05).sum():,} of {len(c):,} events above 0.05 (should be ~0)")

    if exclude_failed and "era5_excluded_failed" in out_df.columns:
        v = out_df[out_df["final_log10pr_median"].notna()]
        kept_n = int(out_df["keep_event"].sum())
        print(f"  kept events: {kept_n:,}; with a final estimate: {len(v):,} "
              f"({kept_n - len(v):,} left without one because no passing source remained); "
              f"ERA5 left out for {int(v['era5_excluded_failed'].sum()):,}; "
              f"final estimates with >=1 model left out: {int((v['n_models_excluded_failed'] > 0).sum()):,}.")

    print(f"\nSaved {len(out_df):,} row(s) -> {args.out_path}")
    print(f"  ({out_df['final_log10pr_median'].notna().sum():,} with a valid final estimate; "
         f"the rest were discarded or missing data.)")


if __name__ == "__main__":
    main()
