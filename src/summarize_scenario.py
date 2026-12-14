#!/usr/bin/env python
"""
summarize_scenario.py
────────────────────────
Reduces one detection scenario (labelled NetCDF + UNFILTERED event catalogues) to a small
NetCDF + an event table that the notebook can compare across scenarios and across
minimum-duration choices WITHOUT re-reading the big files.

Minimum duration (none / 3 d / 5 d) is applied afterwards in the notebook. To make that
exact for the maps, every cell-day is assigned to a duration CLASS of its event:
    class 0:  duration_days < 3      (dropped by a 3-d and a 5-d minimum)
    class 1:  3 <= duration_days < 5 (kept by none and 3 d)
    class 2:  duration_days >= 5     (kept by all)
duration_days is the one of the MAJORITY catalogue (as in the pipeline: the minimum is
decided on the majority catalogue and the same events are kept in the flood-fill catalogue).
A minimum of D days keeps all classes whose lower edge is >= D, i.e. the maps for
none / 3 d / 5 d are the sum over classes 0-2 / 1-2 / 2. (Only these three minima are
exact; change DUR_EDGES to get others.)

Antarctica is excluded as in the paper figures: events whose dominant continent is
Antarctica or whose centroid lies south of 60 S are dropped (labelled -1 in the lookup).

Output  <SENS_DIR>/detection_summaries/<scenario>__<footprint>.nc
    hwdays  (cls, year, lat, lon) int16   event days per cell
    onsets  (cls, year, lat, lon) int16   event onsets per cell (a cell-day starts a new event
                                          when its label differs from the previous day's)
  <scenario>__<footprint>_events.parquet  catalogue of the footprint (UNFILTERED, all columns)
    + duration_days_maj, dur_class, excluded_antarctica, continent_name, event_year
Existing output is never overwritten (delete it by hand to redo).

Usage
  python summarize_scenario.py --scenario f90_p95_333
  python summarize_scenario.py --labeled-file X_floodfill_labeled.nc \
         --catalogue-file X_floodfill_hw_characteristics.parquet \
         --majority-catalogue-file X_hw_characteristics.parquet --out Y.nc --name custom
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import xarray as xr

DUR_EDGES = (3, 5)                       # -> classes 0: <3, 1: 3-4, 2: >=5
N_CLASSES = len(DUR_EDGES) + 1
ANT_LAT_LIMIT = -60.0
CONTINENTS_URL = "https://pubs.usgs.gov/of/2006/1187/basemaps/continents/continents.zip"


def classify(duration_days):
    return np.digitize(np.asarray(duration_days), DUR_EDGES).astype(np.int8)


def time_info(ds):
    t = ds["time"]
    try:
        return t.dt.year.values.astype(int), t.dt.dayofyear.values.astype(int)
    except Exception:                                    # noqa: BLE001
        y = np.array([int(str(x)[:4]) for x in t.values])
        return y, np.zeros(len(y), int)


def load_continent_lookup(*folders):
    """{code(int): name}. First choice: continent_lookup.json written by label_scenario.py."""
    for f in folders:
        p = os.path.join(f, "continent_lookup.json") if f else None
        if p and os.path.exists(p):
            return {int(k): v for k, v in json.load(open(p)).items()}
    try:                                                 # needs network on first use (pooch caches it)
        import geopandas as gpd, pooch, regionmask       # noqa: E401
        gdf = gpd.read_file("zip://" + pooch.retrieve(CONTINENTS_URL, None))
        reg = regionmask.from_geopandas(gdf, names="CONTINENT", name="continent")
        return {int(n): str(nm) for n, nm in zip(reg.numbers, reg.names)}
    except Exception as e:                               # noqa: BLE001
        print(f"[summary] WARNING: no continent lookup ({e}); Antarctica can only be excluded by "
              f"latitude and continent names will be missing")
        return {}


def prepare_events(ff_catalogue_file, maj_catalogue_file, lookup):
    ff = pd.read_parquet(ff_catalogue_file)
    maj = pd.read_parquet(maj_catalogue_file)
    ff = ff.copy()
    if "orig_label" not in ff.columns:
        ff["orig_label"] = ff.index.values
    ff.index = ff.index.astype(np.int64)
    ff["orig_label"] = ff["orig_label"].astype(np.int64)
    mo = (maj["orig_label"].astype(np.int64).values if "orig_label" in maj.columns
          else maj.index.values.astype(np.int64))
    dm = pd.Series(maj["duration_days"].values, index=mo)
    dm = dm[~dm.index.duplicated()]
    ff["duration_days_maj"] = ff["orig_label"].map(dm)
    n_nan = int(ff["duration_days_maj"].isna().sum())
    if n_nan:
        print(f"[summary] WARNING: {n_nan} flood-fill events without a majority-catalogue duration "
              f"-> treated as class 0 (shortest)")
        ff["duration_days_maj"] = ff["duration_days_maj"].fillna(0)
    ff["dur_class"] = classify(ff["duration_days_maj"])

    ant_codes = [c for c, nm in lookup.items() if "antarc" in nm.lower()]
    is_ant = ff["continent"].isin(ant_codes) if ant_codes else pd.Series(False, index=ff.index)
    south = ff["centroid_lat"] < ANT_LAT_LIMIT
    ff["excluded_antarctica"] = (is_ant | south).values
    ff["continent_name"] = ff["continent"].map(lambda c: lookup.get(int(c)) if pd.notna(c) else None)
    ff["start_date"] = pd.to_datetime(ff["start_date"], errors="coerce")
    ff["end_date"] = pd.to_datetime(ff["end_date"], errors="coerce")
    ff["event_year"] = ff["start_date"].dt.year
    print(f"[summary] {len(ff):,} events | classes (<3, 3-4, >=5 d): "
          f"{[int((ff['dur_class'] == c).sum()) for c in range(N_CLASSES)]} | "
          f"Antarctica-excluded: {int(ff['excluded_antarctica'].sum())}")
    return ff


def summarize(labeled_file, ff_catalogue_file, maj_catalogue_file, out_file, name, footprint,
              params=None, lookup_folder=None):
    if os.path.exists(out_file):
        print(f"[summary] exists, skipping (never overwritten): {out_file}")
        return out_file
    t0 = time.time()
    lookup = load_continent_lookup(lookup_folder)
    ev = prepare_events(ff_catalogue_file, maj_catalogue_file, lookup)

    # label -> class lookup (-1 = not counted: unknown label, Antarctica)
    maxlab = int(ev.index.max()) if len(ev) else 0
    lut_n = maxlab + 2
    lut = np.full(lut_n, -1, np.int8)
    keep = ~ev["excluded_antarctica"].values
    lut[ev.index.values[keep]] = ev["dur_class"].values[keep]

    # raw integer labels (0 = background): do not let xarray turn the 0 fill value into NaN
    ds = xr.open_dataset(labeled_file, mask_and_scale=False)
    lab = ds["hw_regions"].transpose("time", "lat", "lon")
    ntime, nlat, nlon = lab.shape
    years_t, _ = time_info(ds)
    years = np.unique(years_t)
    ny = len(years)
    lat = ds["lat"].values
    south_cells = lat < ANT_LAT_LIMIT               # events are excluded by the lookup; cells kept as is

    hwdays = np.zeros((N_CLASSES, ny, nlat, nlon), np.int16)
    onsets = np.zeros((N_CLASSES, ny, nlat, nlon), np.int16)
    print(f"[summary] {name}/{footprint}: {ntime} days, {ny} years, grid {nlat}x{nlon}")

    for iy, y in enumerate(years):
        idx = np.nonzero(years_t == y)[0]
        a, b = idx[0], idx[-1] + 1
        a0 = max(a - 1, 0)                           # one day look-back for onsets
        blk = lab.isel(time=slice(a0, b)).values
        if blk.dtype.kind == "f":
            blk = np.nan_to_num(blk, nan=0.0)
        blk = blk.astype(np.int64, copy=False)
        lbl = np.where((blk > 0) & (blk < lut_n), blk, 0)
        cls = lut[lbl]                               # -1 where background / excluded
        cur_lab = lbl[a - a0:]
        cur_cls = cls[a - a0:]
        if a > 0:
            prev_lab = lbl[a - a0 - 1:-1]
        else:
            prev_lab = np.concatenate([np.zeros((1, nlat, nlon), lbl.dtype), lbl[:-1]], axis=0)
        onset = (cur_cls >= 0) & (cur_lab != prev_lab)
        for c in range(N_CLASSES):
            m = cur_cls == c
            hwdays[c, iy] = m.sum(0)
            onsets[c, iy] = (onset & m).sum(0)
        if (iy + 1) % 5 == 0 or iy == ny - 1:
            print(f"  {y}: {int(hwdays[:, iy].sum()):>10,} cell-days  ({time.time() - t0:.0f}s)")

    attrs = dict(scenario=name, footprint=footprint, labeled_file=labeled_file,
                 catalogue_file=ff_catalogue_file, majority_catalogue_file=maj_catalogue_file,
                 dur_edges=",".join(map(str, DUR_EDGES)),
                 n_events=int(len(ev)), n_events_excl_antarctica=int((~ev["excluded_antarctica"]).sum()),
                 created=dt.datetime.now(dt.timezone.utc).isoformat())
    attrs.update({k: (v if isinstance(v, (int, float, str)) else str(v)) for k, v in (params or {}).items()})
    out = xr.Dataset(
        {"hwdays": (("cls", "year", "lat", "lon"), hwdays),
         "onsets": (("cls", "year", "lat", "lon"), onsets)},
        coords={"cls": np.arange(N_CLASSES), "year": years, "lat": lat, "lon": ds["lon"].values},
        attrs=attrs)
    os.makedirs(os.path.dirname(out_file) or ".", exist_ok=True)

    ev_file = out_file[:-3] + "_events.parquet"
    if not os.path.exists(ev_file):
        e = ev.copy()
        e.index.name = "label"
        e.to_parquet(ev_file + ".tmp")
        os.replace(ev_file + ".tmp", ev_file)

    tmp = out_file + ".tmp"
    out.to_netcdf(tmp, encoding={v: {"zlib": True, "complevel": 4} for v in out.data_vars})
    os.replace(tmp, out_file)                        # written last: existence = summary complete
    ds.close()
    print(f"[summary] done in {time.time() - t0:.0f}s -> {out_file}")
    return out_file


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--scenario", help="name from sensitivity_scenarios.py")
    ap.add_argument("--footprint", choices=("floodfill", "majority"), default="floodfill")
    ap.add_argument("--labeled-file")
    ap.add_argument("--catalogue-file")
    ap.add_argument("--majority-catalogue-file")
    ap.add_argument("--out")
    ap.add_argument("--name", default=None)
    a = ap.parse_args()

    if a.scenario:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import sensitivity_scenarios as S
        sc = S.get(a.scenario)
        out = a.out or sc.summary_file(a.footprint)
        summarize(a.labeled_file or sc.labeled(a.footprint),
                  a.catalogue_file or sc.catalogue(a.footprint),
                  a.majority_catalogue_file or sc.catalogue("majority"),
                  out, a.name or sc.name, a.footprint,
                  params=dict(floor_pct=sc.floor_pct, doy=sc.doy, kernel=sc.kernel_arg,
                              majority=sc.majority, dilation=sc.dilation, group=sc.group),
                  lookup_folder=sc.label_dir)
    else:
        if not (a.labeled_file and a.catalogue_file and a.majority_catalogue_file and a.out):
            ap.error("give --scenario, or all of --labeled-file --catalogue-file "
                     "--majority-catalogue-file --out")
        summarize(a.labeled_file, a.catalogue_file, a.majority_catalogue_file, a.out,
                  a.name or "custom", a.footprint,
                  lookup_folder=os.path.dirname(a.catalogue_file))


if __name__ == "__main__":
    main()
