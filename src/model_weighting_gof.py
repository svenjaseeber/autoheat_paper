#!/usr/bin/env python
"""
model_weighting_gof.py
────────────────────────
Computes ClimWIP (Brunner et al., 2020) performance-independence model
weights per AR6 region. This is now a STANDALONE weight-computation
script -- the QQ-filtering, WWA-style sigma/xi CI-overlap check, and
weighted-average-per-event logic that used to live here have been
REMOVED entirely, not just left unused:

  - qq_filtered_labels() operated on `frac_qq_upper`, and
    compute_wwa_gof_flags() operated on `sig_p2.5`/`xi_p2.5` -- neither
    column exists in bootstrap_permodel_ci.py's current output (which
    uses `fout_frac`/`fout_pvalue` and generic `scale`/`shape`, not GEV-
    specific `sig`/`xi`). Running the old versions of these functions
    against the current pipeline's output would fail immediately with a
    KeyError, not silently produce wrong results.
  - The discard rule, goodness-of-fit diagnostic, and cross-model
    combination are now compute_final_attribution_estimates.py's job,
    using a materially different method (weighted MIXTURE POOLING across
    full bootstrap chains, not a simple weighted average of point
    estimates and percentile bounds; fout_pvalue-based discard, not the
    raw frac_qq_upper threshold; a family-agnostic realism diagnostic,
    not a GEV-specific sigma/xi check).

What remains here -- combine_members_to_models(), compute_model_weights(),
calculate_weights_data() -- is untouched, verified-independently ClimWIP
weight computation, unrelated to any of the above: it reads
perf_ind_metric_<region>.nc (member-level performance/independence data)
and has never depended on the bootstrap/GOF output at all. Its only job
is to produce the weights file compute_final_attribution_estimates.py
consumes via --weights-parquet.

Usage:
    python model_weighting_gof.py \\
        --regions ARP WCE NEU ... \\
        --perf-ind-dir /path/to/perf_ind_dir \\
        --out-weights weights_all_regions.parquet
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import regionmask

# ══════════════════════════════════════════════════════════════════════════
# calculate_weights_data -- verified separately (normalization, both None
# options, NaN handling) before this script was built on top of it.
# UNCHANGED from the original.
# ══════════════════════════════════════════════════════════════════════════

def calculate_weights_data(performance, independence, performance_sigma,
                           independence_sigma):
    """Sourced directly from ESMValTool's core_functions.py -- see that
    module's own docstring for the full parameter description. Requires
    independence's diagonal to be 0, NOT NaN."""
    numerator = 1
    not_nan = None
    denominator = 1

    if performance is not None:
        numerator = np.exp(-((performance / performance_sigma) ** 2))
        not_nan = np.isfinite(performance)

    if independence is not None:
        if not_nan is None:
            not_nan = np.isfinite(independence[0])
        exp = np.exp(-((independence[:, not_nan] / independence_sigma) ** 2))
        denominator = exp.sum(axis=1)

    weights = numerator / denominator
    weights /= weights.sum(where=not_nan)
    return weights


# ══════════════════════════════════════════════════════════════════════════
# Member label parsing -- verified against all 33 real model names,
# including every heavily-hyphenated one, before relying on this.
# UNCHANGED from the original.
# ══════════════════════════════════════════════════════════════════════════

_MEMBER_ID_RE = re.compile(r"-r\d+i\d+p\d+f\d+$")


def parse_model_from_member_label(label):
    """'ACCESS-CM2-r10i1p1f1' -> 'ACCESS-CM2'. Anchors on the known
    r#i#p#f# member-id pattern rather than splitting on a hyphen
    position, since many model names (e.g. MPI-ESM1-2-HR, CNRM-CM6-1-HR)
    contain internal hyphens that would break a naive split."""
    return _MEMBER_ID_RE.sub("", label)


# ══════════════════════════════════════════════════════════════════════════
# Step 1+2: combine members into models -- matches ClimWIP's own
# combine_ensemble_members() exactly (sequential per-dimension groupby,
# not a flat average of all cross-model member pairs), verified directly
# against that function's own logic before use here. UNCHANGED.
# ══════════════════════════════════════════════════════════════════════════

def combine_members_to_models(ds):
    """ds must have delta_q(member) and delta_i(member, member_model),
    with member labels '{model}-{member_id}'. Returns
    (combined_q: pd.Series indexed by model, combined_i: pd.DataFrame
    indexed/columned by model, diagonal already reset to 0)."""
    member_labels = ds["member"].values.astype(str)
    models = np.array([parse_model_from_member_label(m) for m in member_labels])
    unique_models = sorted(set(models))

    delta_q = ds["delta_q"].values
    combined_q = pd.Series(delta_q, index=models).groupby(level=0).mean()
    combined_q = combined_q.reindex(unique_models)

    delta_i = ds["delta_i"].values
    df_i = pd.DataFrame(delta_i, index=models, columns=models)
    combined_i = df_i.groupby(level=0).mean().T.groupby(level=0).mean().T
    combined_i = combined_i.reindex(index=unique_models, columns=unique_models)
    combined_i_vals = combined_i.values.copy()
    np.fill_diagonal(combined_i_vals, 0.0)
    combined_i = pd.DataFrame(combined_i_vals, index=unique_models, columns=unique_models)

    return combined_q, combined_i


def compute_model_weights(combined_q, combined_i, performance_sigma, independence_sigma):
    """Returns a pd.Series of NORMALIZED weights, indexed by model."""
    w = calculate_weights_data(
        combined_q.values, combined_i.values,
        performance_sigma=performance_sigma, independence_sigma=independence_sigma,
    )
    return pd.Series(w, index=combined_q.index)


# ══════════════════════════════════════════════════════════════════════════
# AR6 abbreviation <-> numeric ID bridge, via regionmask. UNCHANGED.
# ══════════════════════════════════════════════════════════════════════════

def ar6_abbrev_to_number(abbrev):
    ar6 = regionmask.defined_regions.ar6.all
    if abbrev not in ar6.abbrevs:
        raise ValueError(f"'{abbrev}' is not a valid AR6 abbreviation.")
    idx = ar6.abbrevs.index(abbrev)
    return int(ar6.numbers[idx])


# ══════════════════════════════════════════════════════════════════════════
# MAIN -- weight computation only. No QQ filtering, no WWA GoF check, no
# weighted-average-per-event: all removed (see module docstring).
# ══════════════════════════════════════════════════════════════════════════

def process_one_region(region_abbrev, perf_ind_nc_path, weights_records,
                       performance_sigma, independence_sigma):
    region_number = ar6_abbrev_to_number(region_abbrev)

    ds = xr.open_dataset(perf_ind_nc_path)
    combined_q, combined_i = combine_members_to_models(ds)
    weights = compute_model_weights(combined_q, combined_i,
                                    performance_sigma, independence_sigma)
    ds.close()

    for model, w in weights.items():
        weights_records.append(dict(region=region_abbrev, region_number=region_number,
                                    model=model, weight=w))
    return weights


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--regions", nargs="+", required=True,
                   help="AR6 abbreviations to process, e.g. ARP WCE NEU ...")
    p.add_argument("--perf-ind-dir", required=True,
                   help="Directory containing perf_ind_metric_<region>.nc for "
                        "every region listed in --regions.")
    p.add_argument("--performance-sigma", type=float, default=0.43,
                   help="Brunner et al. (2020)'s calibrated CMIP6 value (default).")
    p.add_argument("--independence-sigma", type=float, default=0.54,
                   help="Brunner et al. (2020)'s calibrated CMIP6 value (default).")
    p.add_argument("--out-weights", required=True,
                   help="Output: one row per (region, model) weight.")
    args = p.parse_args()

    perf_ind_dir = Path(args.perf_ind_dir)
    weights_records = []

    for region_abbrev in args.regions:
        perf_ind_nc_path = perf_ind_dir / f"perf_ind_metric_{region_abbrev}.nc"
        if not perf_ind_nc_path.exists():
            print(f"{region_abbrev}: {perf_ind_nc_path} not found -- skipping.")
            continue

        weights = process_one_region(region_abbrev, perf_ind_nc_path, weights_records,
                                     args.performance_sigma, args.independence_sigma)
        print(f"{region_abbrev}: {len(weights)} model(s) weighted.")

    if not weights_records:
        raise SystemExit("No regions produced any weights -- check --perf-ind-dir and --regions.")

    combined_weights = pd.DataFrame(weights_records)
    combined_weights.to_parquet(args.out_weights, index=False)
    print(f"\nSaved combined weights ({len(combined_weights):,} rows) -> {args.out_weights}")


if __name__ == "__main__":
    main()
