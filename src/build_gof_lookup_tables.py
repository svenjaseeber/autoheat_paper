#!/usr/bin/env python
"""
build_gof_lookup_tables.py
───────────────────────────
Builds Bcrit(n, shape_hat) lookup tables for the pit_mae goodness-of-fit
statistic, for GEV, skew-normal, and power-normal, following the
Lilliefors/Laio (2004) correction for estimated (not known) parameters.

WHY THIS EXISTS: pit_mae = mean(|sorted(PIT) - expected_uniform_ranks|)
computed with KNOWN, independently-specified parameters has a
well-defined reference distribution (just simulate n Uniform(0,1) points
directly). But our parameters are ESTIMATED from the same data being
tested, which makes pit_mae look systematically better (smaller) than
the known-parameter case -- verified directly: at n=46, 0% of
estimated-parameter GEV fits exceeded the known-parameter 95th
percentile (should be ~5%). Using the known-parameter threshold would
be far too lenient.

The fix (Lilliefors 1967; Laio 2004): simulate from a KNOWN true model,
fit the SAME family to each simulated sample (once, no need for the fit
to "recover" the true parameters -- this is what makes this approach
robust even though we've separately shown GEV/skewnorm/powernorm
shape-parameter REFITTING is itself extremely unstable), compute
pit_mae with the FITTED parameters, and take the 95th percentile across
many such simulations as the threshold.

VERIFIED FINDINGS THAT SHAPE THIS SCRIPT'S DESIGN:
- mu1 (trend) and scale are properly profiled out -- Bcrit is
  completely insensitive to them (confirmed: identical Bcrit whether
  mu1=0, 5, or 15). So the grid only needs to vary over shape and n.
- GEV: Bcrit varies ~50% across plausible true shape (-0.3 to 0.2) --
  needs a genuine 2D (n, shape) lookup.
- Skew-normal: Bcrit varies ~28% across true alpha (0 to 25) -- also
  needs the 2D lookup, though alpha itself pins at its +-30 bound very
  often (up to 83% of fits for stronger true skew), making the lookup
  index noisier than GEV's.
- Power-normal: ONCE THE SCALE-COLLAPSE BUG IS FIXED (see the paired
  fix in multi_distribution_gof_check_v2.py -- log-scale lower bound
  tightened from -5 to -2), Bcrit is remarkably stable (~5% variation
  across true c from 1 to 20) -- a single Bcrit(n) per sample size
  suffices, no shape dimension needed.

INDEXING (CHANGED -- shape priors run): the GEV and skew-normal tables are
indexed by the FITTED shape, not by the true simulation shape. Reason:
bootstrap_permodel_ci.py's GofLookup is queried with the point-estimate
(fitted) shape, and with the shape priors the fitted shape is strongly
shrunk (true alpha = 15 gives alpha_hat ~ 4). Indexing by the true shape
would therefore read the wrong row. Now: for each n, the simulations from
ALL true-shape grid points are pooled, binned by the fitted shape (fixed bin
centres, FITTED_SHAPE_BINS), and Bcrit = 95th percentile of pit_mae within
each bin. The pooled sample weights every true-shape grid point equally, so
Bcrit(alpha_hat) is conditional on that (implicit, uniform-over-grid) mix of
truths; the table schema (distribution, n, shape, bcrit, n_valid) is
unchanged, where "shape" is now the fitted-shape bin centre. The raw
per-simulation results are saved to gof_lookup_raw.parquet.

Usage:
    python build_gof_lookup_tables.py --n-sim 2000 --workers 16 --out-dir gof_lookup_tables
"""
import argparse
import json
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import genextreme, skewnorm, powernorm
from scipy.optimize import minimize

# ══════════════════════════════════════════════════════════════════════
# Sample sizes to build the table for
# ══════════════════════════════════════════════════════════════════════

N_ERA5 = [46]
# Model sample sizes: k * 101 for k in this list. Includes both 9 and 19
# to cover a likely typo in the original list (1..8, 19, 10, 11, 16, 40,
# 50, 58, 60) -- 19 sits where 9 would complete the ascending run before
# jumping to 16, so both are included rather than guessing wrong.
MODEL_MULTIPLIERS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 16, 19, 40, 50, 58, 60]
N_VALUES = sorted(set(N_ERA5 + [k * 101 for k in MODEL_MULTIPLIERS]))

# Shape grids -- GEV bounded by the project's own GEV_CONSTRAIN=0.4 prior;
# skew-normal covers its full +-30 range including the boundary itself,
# since fits pin there so often
GEV_SHAPE_GRID = np.round(np.arange(-0.4, 0.41, 0.05), 3)
SN_SHAPE_GRID = np.array([-30, -25, -20, -15, -10, -5, -2, 0, 2, 5, 10, 15, 20, 25, 30])
# Fitted-shape bins (lo, hi, step) -> bin centres. Edge bins are open-ended
# (everything beyond the outermost centre goes into it). GEV: hard bounds
# +-0.49; skew-normal: with the SD-2 prior, fitted alpha rarely exceeds ~4.5.
FITTED_SHAPE_BINS = {"gev": (-0.45, 0.45, 0.05), "skewnorm": (-6.0, 6.0, 0.5)}
MIN_SIMS_PER_BIN = 200   # bins with fewer pooled simulations are filled by interpolation from valid bins
PN_TRUE_C_FOR_CALIBRATION = 3.0  # single representative value; Bcrit verified
                                 # insensitive to this choice for power-normal


# ══════════════════════════════════════════════════════════════════════
# Fit functions (matching multi_distribution_gof_check_v2.py's own
# fitting logic, so the calibration reflects the ACTUAL fitting
# procedure that will use these tables)
# ══════════════════════════════════════════════════════════════════════

GEV_CONSTRAIN = 0.4
_PRIOR_SD = GEV_CONSTRAIN / 2.0
from shape_priors import sn_penalty, pn_penalty   # soft priors on skew-normal alpha / power-normal log c


def _gev_nll(params, x, Gs):
    a0, a1, ls, sd = params
    sigma = np.exp(ls); loc = a0 + a1 * Gs
    lp = genextreme.logpdf(x, -sd, loc=loc, scale=sigma)
    if not np.all(np.isfinite(lp)):
        return 1e12
    return -np.sum(lp) + 0.5 * (sd / _PRIOR_SD) ** 2


def fit_gev(x, G):
    Gm, Gsd = G.mean(), G.std() or 1.0
    Gs = (G - Gm) / Gsd
    try:
        c0, l0, s0 = genextreme.fit(x)
    except Exception:
        c0, l0, s0 = 0.0, np.mean(x), np.std(x) or 1.0
    a1_0 = np.polyfit(Gs, x, 1)[0] if np.ptp(Gs) > 0 else 0.0
    a0_0 = l0 - a1_0 * Gs.mean()
    ls0 = np.log(max(s0, 1e-6))
    best_x, best_f = None, np.inf
    for sd0 in [-0.15, 0, 0.15, -np.clip(c0, -0.4, 0.4)]:
        r = minimize(_gev_nll, [a0_0, a1_0, ls0, sd0], args=(x, Gs), method="Nelder-Mead",
                    options=dict(maxiter=2000, xatol=1e-6, fatol=1e-6))
        if np.isfinite(r.fun) and r.fun < best_f:
            best_x, best_f = r.x, r.fun
    a0, a1, ls, sd = best_x
    return dict(mu0=a0 - a1 * Gm / Gsd, mu1=a1 / Gsd, scale=np.exp(ls), shape=sd)  # GEV shape stored as xi = sd (= -scipy c); cdf/ppf/logsf below use c = -shape


def _sn_nll(params, x, G):
    mu0, mu1, ls, alpha = params
    sigma = np.exp(ls); loc = mu0 + mu1 * G
    lp = skewnorm.logpdf(x, alpha, loc=loc, scale=sigma)
    if not np.all(np.isfinite(lp)):
        return 1e12
    return -np.sum(lp) + sn_penalty(alpha)      # soft Gaussian prior on alpha (see shape_priors.py)


def fit_skewnorm(x, G):
    a1_0 = np.polyfit(G, x, 1)[0] if np.ptp(G) > 0 else 0.0
    a0_0 = np.mean(x) - a1_0 * np.mean(G)
    ls0 = np.log(max(np.std(x - (a0_0 + a1_0 * G)), 1e-6))
    bounds = [(None, None), (None, None), (-10, 5), (-30, 30)]
    best_x, best_f = None, np.inf
    for a0g in [0, 5, -5, 15, -15]:
        r = minimize(_sn_nll, [a0_0, a1_0, ls0, a0g], args=(x, G), method="L-BFGS-B",
                    bounds=bounds, options=dict(maxiter=500))
        if np.isfinite(r.fun) and r.fun < best_f:
            best_x, best_f = r.x, r.fun
    mu0, mu1, ls, alpha = best_x
    return dict(mu0=mu0, mu1=mu1, scale=np.exp(ls), shape=np.clip(alpha, -30, 30))


def _pn_nll(params, x, G):
    mu0, mu1, ls, lc = params
    scale, c = np.exp(ls), np.exp(lc)
    loc = mu0 + mu1 * G
    lp = powernorm.logpdf(x, c, loc=loc, scale=scale)
    if not np.all(np.isfinite(lp)):
        return 1e12
    return -np.sum(lp) + pn_penalty(lc)         # soft Gaussian prior on log c (see shape_priors.py)


def fit_powernorm(x, G):
    """FIXED bound: log-scale lower bound tightened to -2 (scale >=
    ~0.135), matching the paired fix in multi_distribution_gof_check_v2.py.
    Prevents the degenerate near-zero-scale collapse verified to produce
    garbage PIT values and corrupt calibration entirely."""
    a1_0 = np.polyfit(G, x, 1)[0] if np.ptp(G) > 0 else 0.0
    a0_0 = np.mean(x) - a1_0 * np.mean(G)
    ls0 = max(np.log(max(np.std(x - (a0_0 + a1_0 * G)), 1e-6)), -1.9)
    bounds = [(None, None), (None, None), (-2, 5), (-4, 4)]
    best_x, best_f = None, np.inf
    for cv in [0.3, 1.0, 5.0, 20.0]:
        r = minimize(_pn_nll, [a0_0, a1_0, ls0, np.log(cv)], args=(x, G), method="L-BFGS-B",
                    bounds=bounds, options=dict(maxiter=500))
        if np.isfinite(r.fun) and r.fun < best_f:
            best_x, best_f = r.x, r.fun
    mu0, mu1, ls, lc = best_x
    return dict(mu0=mu0, mu1=mu1, scale=np.exp(ls), shape=np.clip(np.exp(lc), 0.018, 55))


def pit_mae(u):
    n = len(u)
    u_sorted = np.sort(u)
    p_ranks = (np.arange(1, n + 1) - 0.5) / n
    return float(np.mean(np.abs(u_sorted - p_ranks)))


# ══════════════════════════════════════════════════════════════════════
# Per-grid-point calibration worker
# ══════════════════════════════════════════════════════════════════════

def _calibrate_gev(args):
    n, shape_true, n_sim, seed = args
    G = np.linspace(-0.3, 0.9, n)
    rng_seeds = np.random.default_rng(seed).integers(0, 10**7, n_sim)
    maes, shats = [], []
    for s in rng_seeds:
        x = genextreme.rvs(-shape_true, loc=50 + 5 * G, scale=3, size=n, random_state=int(s))
        fit0 = fit_gev(x, G)
        z0 = np.sort((x - (fit0["mu0"] + fit0["mu1"] * G)) / fit0["scale"])
        try:
            u0 = genextreme.cdf(z0, -fit0["shape"])
            if np.all(np.isfinite(u0)):
                maes.append(pit_mae(u0)); shats.append(float(fit0["shape"]))
        except Exception:
            continue
    if len(maes) < n_sim * 0.5:
        return dict(distribution="gev", n=n, shape=shape_true, bcrit=np.nan, n_valid=len(maes),
                    mae=np.array(maes), shape_hat=np.array(shats))
    return dict(distribution="gev", n=n, shape=shape_true, bcrit=float(np.percentile(maes, 95)), n_valid=len(maes),
                mae=np.array(maes), shape_hat=np.array(shats))


def _calibrate_skewnorm(args):
    n, alpha_true, n_sim, seed = args
    G = np.linspace(-0.3, 0.9, n)
    rng_seeds = np.random.default_rng(seed).integers(0, 10**7, n_sim)
    maes, shats = [], []
    for s in rng_seeds:
        x = skewnorm.rvs(alpha_true, loc=50 + 5 * G, scale=3, size=n, random_state=int(s))
        fit0 = fit_skewnorm(x, G)
        z0 = np.sort((x - (fit0["mu0"] + fit0["mu1"] * G)) / fit0["scale"])
        try:
            u0 = skewnorm.cdf(z0, fit0["shape"])
            if np.all(np.isfinite(u0)):
                maes.append(pit_mae(u0)); shats.append(float(fit0["shape"]))
        except Exception:
            continue
    if len(maes) < n_sim * 0.5:
        return dict(distribution="skewnorm", n=n, shape=alpha_true, bcrit=np.nan, n_valid=len(maes),
                    mae=np.array(maes), shape_hat=np.array(shats))
    return dict(distribution="skewnorm", n=n, shape=alpha_true, bcrit=float(np.percentile(maes, 95)), n_valid=len(maes),
                mae=np.array(maes), shape_hat=np.array(shats))


def _calibrate_powernorm(args):
    n, n_sim, seed = args
    G = np.linspace(-0.3, 0.9, n)
    rng_seeds = np.random.default_rng(seed).integers(0, 10**7, n_sim)
    maes, shats = [], []
    for s in rng_seeds:
        x = powernorm.rvs(PN_TRUE_C_FOR_CALIBRATION, loc=50 + 5 * G, scale=3, size=n, random_state=int(s))
        fit0 = fit_powernorm(x, G)
        z0 = np.sort((x - (fit0["mu0"] + fit0["mu1"] * G)) / fit0["scale"])
        try:
            u0 = powernorm.cdf(z0, fit0["shape"])
            if np.all(np.isfinite(u0)):
                maes.append(pit_mae(u0)); shats.append(float(fit0["shape"]))
        except Exception:
            continue
    if len(maes) < n_sim * 0.5:
        return dict(distribution="powernorm", n=n, shape=np.nan, bcrit=np.nan, n_valid=len(maes),
                    mae=np.array(maes), shape_hat=np.array(shats))
    return dict(distribution="powernorm", n=n, shape=np.nan, bcrit=float(np.percentile(maes, 95)), n_valid=len(maes),
                mae=np.array(maes), shape_hat=np.array(shats))


def fitted_shape_centres(dist):
    lo, hi, step = FITTED_SHAPE_BINS[dist]
    return np.round(np.arange(lo, hi + step / 2, step), 6)


def build_fitted_shape_table(raw, dist, n_values):
    """Pools all true-shape simulations of `dist` for each n, bins them by FITTED shape and returns
    rows (distribution, n, shape=bin centre, bcrit=95th pct of pit_mae in the bin, n_valid=#sims in bin).
    Bins with < MIN_SIMS_PER_BIN simulations are filled by linear interpolation from the valid bins
    (np.interp: constant extrapolation beyond the outermost valid bin)."""
    centres = fitted_shape_centres(dist)
    step = FITTED_SHAPE_BINS[dist][2]
    rows = []
    for n in n_values:
        sub = raw[(raw["distribution"] == dist) & (raw["n"] == n)]
        if sub.empty:
            continue
        sh = np.concatenate([np.asarray(a, dtype=float) for a in sub["shape_hat"]])
        mae = np.concatenate([np.asarray(a, dtype=float) for a in sub["mae"]])
        idx = np.clip(np.rint((sh - centres[0]) / step).astype(int), 0, len(centres) - 1)
        bcrit = np.full(len(centres), np.nan)
        cnt = np.zeros(len(centres), dtype=int)
        for k in range(len(centres)):
            m = mae[idx == k]
            cnt[k] = len(m)
            if len(m) >= MIN_SIMS_PER_BIN:
                bcrit[k] = np.percentile(m, 95)
        ok = np.isfinite(bcrit)
        if ok.sum() < 2:
            continue
        bcrit_f = np.interp(centres, centres[ok], bcrit[ok])
        for c, b, k in zip(centres, bcrit_f, cnt):
            rows.append(dict(distribution=dist, n=int(n), shape=float(c), bcrit=float(b), n_valid=int(k)))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--n-sim", type=int, default=2000, help="Simulations per (n, shape) grid point.")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--n-values", type=int, nargs="+", default=None,
                   help="Override the default n grid (for quick testing).")
    p.add_argument("--gev-shape-grid", type=float, nargs="+", default=None)
    p.add_argument("--sn-shape-grid", type=float, nargs="+", default=None)
    args = p.parse_args()

    n_values = args.n_values if args.n_values is not None else N_VALUES
    gev_shapes = args.gev_shape_grid if args.gev_shape_grid is not None else GEV_SHAPE_GRID
    sn_shapes = args.sn_shape_grid if args.sn_shape_grid is not None else SN_SHAPE_GRID

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = out_dir / "_checkpoint.parquet"

    tasks = []
    for n in n_values:
        for shape in gev_shapes:
            tasks.append(("gev", (n, float(shape), args.n_sim, hash((n, shape)) % (2**31))))
    for n in n_values:
        for alpha in sn_shapes:
            tasks.append(("skewnorm", (n, float(alpha), args.n_sim, hash((n, alpha)) % (2**31))))
    for n in n_values:
        tasks.append(("powernorm", (n, args.n_sim, hash(n) % (2**31))))

    print(f"n values: {n_values}")
    print(f"GEV shape grid: {list(gev_shapes)} ({len(gev_shapes)} points)")
    print(f"Skew-normal shape grid: {list(sn_shapes)} ({len(sn_shapes)} points)")
    print(f"Total tasks: {len(tasks):,} (n_sim={args.n_sim} each)")

    done_keys = set()
    if checkpoint_path.exists():
        done_df = pd.read_parquet(checkpoint_path)
        if "mae" not in done_df.columns or "shape_hat" not in done_df.columns:
            raise SystemExit(f"{checkpoint_path} is from the OLD (true-shape-indexed) builder -- delete it or use a fresh --out-dir.")
        done_keys = set(zip(done_df["distribution"], done_df["n"], done_df["shape"].fillna(-999)))
        print(f"Resuming: {len(done_keys):,} grid point(s) already done.")

    def task_key(dist, argtuple):
        if dist == "powernorm":
            return (dist, argtuple[0], -999)
        return (dist, argtuple[0], argtuple[1])

    todo = [(dist, a) for dist, a in tasks if task_key(dist, a) not in done_keys]
    print(f"{len(todo):,} task(s) remaining.\n")

    dispatch = {"gev": _calibrate_gev, "skewnorm": _calibrate_skewnorm, "powernorm": _calibrate_powernorm}

    results = []
    if checkpoint_path.exists():
        results = pd.read_parquet(checkpoint_path).to_dict("records")

    batch_size = 20
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for batch_start in range(0, len(todo), batch_size):
            batch = todo[batch_start:batch_start + batch_size]
            futures = [pool.submit(dispatch[dist], a) for dist, a in batch]
            batch_results = [f.result() for f in futures]
            results.extend(batch_results)
            pd.DataFrame(results).to_parquet(checkpoint_path, index=False)
            elapsed = time.time() - t0
            n_done = batch_start + len(batch)
            rate = n_done / elapsed if elapsed > 0 else 0
            eta_min = (len(todo) - n_done) / rate / 60 if rate > 0 else float("nan")
            print(f"  {n_done}/{len(todo)} done, {rate:.2f} tasks/s, ETA {eta_min:.1f} min")

    raw = pd.DataFrame(results)
    raw.to_parquet(out_dir / "gof_lookup_raw.parquet", index=False)
    rows = build_fitted_shape_table(raw, "gev", n_values) + build_fitted_shape_table(raw, "skewnorm", n_values)
    pn = raw[raw["distribution"] == "powernorm"]
    rows += [dict(distribution="powernorm", n=int(r.n), shape=np.nan, bcrit=r.bcrit, n_valid=int(r.n_valid)) for r in pn.itertuples()]
    df = pd.DataFrame(rows)
    out_path = out_dir / "gof_lookup_tables.parquet"
    df.to_parquet(out_path, index=False)
    print(f"\nSaved -> {out_path} ({len(df):,} rows)")

    meta = dict(n_sim=args.n_sim, n_values=n_values, gev_shape_grid=list(map(float, gev_shapes)),
               sn_shape_grid=list(map(float, sn_shapes)), pn_true_c=PN_TRUE_C_FOR_CALIBRATION,
               indexing="fitted_shape_bins (gev, skewnorm); powernorm: 1-D in n",
               fitted_shape_bins={k: list(v) for k, v in FITTED_SHAPE_BINS.items()},
               min_sims_per_bin=MIN_SIMS_PER_BIN)
    with open(out_dir / "gof_lookup_tables_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved metadata -> {out_dir / 'gof_lookup_tables_meta.json'}")


if __name__ == "__main__":
    main()
