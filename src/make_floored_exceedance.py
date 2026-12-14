#!/usr/bin/env python
"""
make_floored_exceedance.py
──────────────────────────
Adds an ABSOLUTE, location-specific temperature floor to an existing
calendar-day-percentile exceedance file, replacing the "3 warmest months"
rule as the way of separating dangerous heat from harmless winter warm spells.

A cell-day counts as a heatwave day only if BOTH hold:
    (1) it exceeds its calendar-day percentile threshold (existing file,
        e.g. heat_p95_1980_2025_land_150km_1deg.nc), AND
    (2) its daily-mean temperature exceeds T_floor(cell) = the Pth percentile
        (default 90) of daily-mean temperature over ALL days of the reference
        period at that cell.

Everything downstream (majority filter, labelling, flood-fill, characteristics)
then runs UNCHANGED on the floored exceedance file; the month-based split and
warm-season filter in label_events.py are no longer needed (see its
"abs_floor" season mode).

Daily-mean temperature source (pick one):
  --t2m-file   daily-mean T on the SAME grid/time axis as the exceedance file
               (preferred: exact).
  (default)    reconstruct T = absolute anomaly + daily climatology, i.e. the
               two files label_events.py already uses (anomaly_file_abs +
               clim_path). The climatology is matched by (month, day); Feb 29
               uses Feb 28 if the climatology has no Feb 29. This can differ
               from the true T by at most one day's climatological step on
               leap-year days after Feb 28 (a few tenths of a K), which is
               negligible for a p90 floor but is why --t2m-file is preferred.

Outputs:
  --out-file      floored exceedance (uint8 0/1, same dims/coords as input)
  --out-floor-map T_floor(lat, lon) in the units of the temperature source,
                  for maps/figures and the Methods section.

Usage (reconstruction path):
  python make_floored_exceedance.py \
      --exceedance-file .../heat_p95_1980_2025_land_150km_1deg.nc \
      --anom-abs-file   .../t2m_daily_ano_1deg_1980_2025_ref_1980_2025.nc \
      --clim-file       .../t2m_daily_clim_1deg_1980_2025.nc \
      --var t2m --floor-pct 90 \
      --out-file        .../heat_p95_floor90_1980_2025_land_150km_1deg.nc \
      --out-floor-map   .../t2m_floor_p90_1deg_1980_2025.nc
"""

import argparse
import sys
import time

import numpy as np
import xarray as xr


def _first_var(ds):
    return next(v for v in ds.data_vars if v != "time_bnds")


def _md_key(times):
    """Month*100 + day for a time coordinate (works for cftime and numpy)."""
    return (times.dt.month.values * 100 + times.dt.day.values).astype(int)


def build_clim_lookup(clim_da, target_times):
    """
    Returns clim values aligned to target_times as an index array into a
    (n_md, nlat, nlon) climatology: (clim_arr, row_index_per_time).
    Feb 29 falls back to Feb 28 when the climatology has no Feb 29.
    """
    clim_md = _md_key(clim_da.time)
    uniq, first_pos = np.unique(clim_md, return_index=True)
    clim_arr = clim_da.isel(time=first_pos).transpose("time", "lat", "lon").values
    row_of = {int(k): i for i, k in enumerate(uniq)}

    tgt = _md_key(target_times)
    rows = np.empty(len(tgt), dtype=np.int64)
    n_fallback = 0
    for i, k in enumerate(tgt):
        k = int(k)
        if k not in row_of:
            if k == 229 and 228 in row_of:
                k = 228
                n_fallback += 1
            else:
                raise ValueError(
                    f"Climatology has no entry for month-day {k} "
                    f"(has {len(row_of)} distinct month-days).")
        rows[i] = row_of[k]
    return clim_arr, rows, n_fallback


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--exceedance-file", required=True)
    ap.add_argument("--t2m-file", default=None,
                    help="daily-mean T on the same grid/time as the exceedance file")
    ap.add_argument("--anom-abs-file", default=None,
                    help="absolute (unstandardised) daily anomaly; needed if no --t2m-file")
    ap.add_argument("--clim-file", default=None,
                    help="daily climatology; needed if no --t2m-file")
    ap.add_argument("--var", default="t2m", help="variable name in T/anom/clim files")
    ap.add_argument("--floor-pct", type=float, default=90.0,
                    help="percentile of all-days daily-mean T used as floor (default 90)")
    ap.add_argument("--ref-start", type=int, default=None,
                    help="first year of floor reference period (default: whole record)")
    ap.add_argument("--ref-end", type=int, default=None,
                    help="last year of floor reference period (default: whole record)")
    ap.add_argument("--lat-chunk", type=int, default=30,
                    help="latitude rows processed at once (memory control)")
    ap.add_argument("--overwrite", action="store_true",
                    help="allow replacing existing output files (inputs are never overwritten)")
    ap.add_argument("--out-file", required=True)
    ap.add_argument("--out-floor-map", required=True)
    args = ap.parse_args()

    if args.t2m_file is None and not (args.anom_abs_file and args.clim_file):
        ap.error("give either --t2m-file, or both --anom-abs-file and --clim-file")

    # Never overwrite anything: not the inputs, and not an existing output.
    import os
    inputs = {os.path.abspath(p) for p in
              (args.exceedance_file, args.t2m_file, args.anom_abs_file,
               args.clim_file) if p}
    for out in (args.out_file, args.out_floor_map):
        if os.path.abspath(out) in inputs:
            ap.error(f"output would overwrite an input file: {out}")
        if os.path.exists(out) and not args.overwrite:
            ap.error(f"output already exists (use --overwrite to replace): {out}")
    if "floor" not in os.path.basename(args.out_file):
        ap.error("--out-file name must contain 'floor' (label_events_floor.py "
                 "expects heat_<pct>_floor<P>_1980_2025_... names)")

    t0 = time.time()
    ds_exc = xr.open_dataset(args.exceedance_file, use_cftime=True)
    exc = ds_exc[_first_var(ds_exc)].transpose("time", "lat", "lon")
    ntime, nlat, nlon = exc.shape
    print(f"[floor] exceedance {args.exceedance_file}  shape={exc.shape}")

    # ── temperature source ────────────────────────────────────────────────
    if args.t2m_file:
        ds_t = xr.open_dataset(args.t2m_file, use_cftime=True)
        T_da = ds_t[args.var].transpose("time", "lat", "lon").sel(time=exc.time)
        assert np.array_equal(T_da.lat.values, exc.lat.values) and \
               np.array_equal(T_da.lon.values, exc.lon.values), \
               "t2m-file grid differs from exceedance-file grid"
        clim_arr = rows = None
        print(f"[floor] T source: raw daily mean from {args.t2m_file}")
    else:
        ds_a = xr.open_dataset(args.anom_abs_file, use_cftime=True)
        A_da = ds_a[args.var].transpose("time", "lat", "lon").sel(time=exc.time)
        ds_c = xr.open_dataset(args.clim_file, use_cftime=True)
        C_da = ds_c[args.var]
        for nm, d in (("anom", A_da), ("clim", C_da)):
            assert np.array_equal(d.lat.values, exc.lat.values) and \
                   np.array_equal(d.lon.values, exc.lon.values), \
                   f"{nm} grid differs from exceedance-file grid"
        clim_arr, rows, n_fb = build_clim_lookup(C_da, exc.time)
        print(f"[floor] T source: reconstructed = anomaly + climatology "
              f"({n_fb} Feb-29 days used Feb-28 climatology)")
        mean_anom = float(A_da.isel(time=slice(0, None, 50)).mean())
        print(f"[floor] sanity: mean absolute anomaly (subsampled) = {mean_anom:+.3f} "
              f"(should be ~0 if anomalies are relative to this climatology)")

    # reference-period mask for the percentile
    years = exc.time.dt.year.values
    ref = np.ones(ntime, bool)
    if args.ref_start is not None:
        ref &= years >= args.ref_start
    if args.ref_end is not None:
        ref &= years <= args.ref_end
    print(f"[floor] reference period: {int(years[ref].min())}-{int(years[ref].max())} "
          f"({ref.sum()} days), percentile = {args.floor_pct}")

    # ── per latitude band: T → floor → floored exceedance ──────────────────
    t_floor = np.full((nlat, nlon), np.nan, dtype=np.float32)
    out = np.zeros((ntime, nlat, nlon), dtype=np.uint8)
    n_nan_exc = 0
    n_exc_total = 0
    n_exc_kept = 0

    for y0 in range(0, nlat, args.lat_chunk):
        y1 = min(y0 + args.lat_chunk, nlat)
        if args.t2m_file:
            T = T_da.isel(lat=slice(y0, y1)).values.astype(np.float32)
        else:
            T = (A_da.isel(lat=slice(y0, y1)).values.astype(np.float32)
                 + clim_arr[rows, y0:y1, :].astype(np.float32))
        floor_band = np.nanpercentile(T[ref], args.floor_pct, axis=0)   # (band, nlon)
        t_floor[y0:y1] = floor_band

        e = exc.isel(lat=slice(y0, y1)).values.astype(np.float32)
        n_nan_exc += int(np.isnan(e).sum())
        e_bool = np.nan_to_num(e, nan=0.0) > 0
        keep = e_bool & (T > floor_band[None])          # NaN T → False
        out[:, y0:y1, :] = keep.astype(np.uint8)
        n_exc_total += int(e_bool.sum())
        n_exc_kept += int(keep.sum())
        print(f"[floor]   lat rows {y0}:{y1} done ({time.time()-t0:.0f}s)")

    if n_nan_exc:
        print(f"[floor] NOTE: {n_nan_exc:,} NaN voxels in the input exceedance "
              f"file were written as 0.")

    # ── write ──────────────────────────────────────────────────────────────
    desc = (f"calendar-day-percentile exceedance AND daily-mean T > "
            f"P{args.floor_pct:g} of all days ({int(years[ref].min())}-"
            f"{int(years[ref].max())}) at that cell")
    out_da = xr.DataArray(out, dims=exc.dims, coords=exc.coords,
                          name=_first_var(ds_exc),
                          attrs={"long_name": "floored heatwave exceedance",
                                 "rule": desc,
                                 "source_exceedance_file": args.exceedance_file})
    out_da.to_netcdf(args.out_file,
                     encoding={out_da.name: {"zlib": True, "complevel": 4,
                                             "dtype": "uint8"}})
    fl = xr.DataArray(t_floor, dims=("lat", "lon"),
                      coords={"lat": exc.lat, "lon": exc.lon},
                      name="t_floor",
                      attrs={"long_name": f"absolute heat floor "
                                          f"(P{args.floor_pct:g} of all-days daily-mean T)",
                             "units_note": "same units as the temperature source"})
    fl.to_netcdf(args.out_floor_map)

    # ── diagnostics ────────────────────────────────────────────────────────
    print(f"\n[floor] kept {n_exc_kept:,} of {n_exc_total:,} exceedance voxels "
          f"({100*n_exc_kept/max(n_exc_total,1):.1f}%)")
    lat = exc.lat.values
    ex_per_cell_total = np.zeros(nlat)
    ex_per_cell_kept = np.zeros(nlat)
    for y0 in range(0, nlat, args.lat_chunk):
        y1 = min(y0 + args.lat_chunk, nlat)
        e = np.nan_to_num(exc.isel(lat=slice(y0, y1)).values.astype(np.float32)) > 0
        ex_per_cell_total[y0:y1] = e.sum(axis=(0, 2))
        ex_per_cell_kept[y0:y1] = out[:, y0:y1, :].sum(axis=(0, 2))
    print("[floor] share of exceedance voxels kept, by latitude band:")
    for name, lo, hi in (("high  (|lat|>=50)", 50, 91),
                         ("mid   (23.5-50)", 23.5, 50),
                         ("tropics (|lat|<23.5)", 0, 23.5)):
        sel = (np.abs(lat) >= lo) & (np.abs(lat) < hi)
        tot = ex_per_cell_total[sel].sum()
        print(f"          {name:<22} {100*ex_per_cell_kept[sel].sum()/max(tot,1):5.1f}%")
    print(f"[floor] done in {time.time()-t0:.0f}s\n  -> {args.out_file}\n"
          f"  -> {args.out_floor_map}")


if __name__ == "__main__":
    main()
