#!/usr/bin/env python
"""
emdat_event_properties.py
-------------------------
Per EM-DAT event in an EM-DAT validation CSV, the properties needed to compare with Quilcaille et al.:
  area_km2        area of the EM-DAT event geometry (equal-area projection EPSG:6933; overlapping parts counted once)
  anom_mean_degC  mean daily-mean 2 m temperature ANOMALY (deg C, ERA5, relative to the 1980-2025 climatology of
                  --anom-abs-nc) over the grid cells inside the geometry (cos(lat)-weighted) and the event window
                  [start, end] stored in the validation CSV (= the window from treat_emdat_event.select_time)
  n_cells, n_days how many grid cells / days went into anom_mean_degC
Quilcaille et al. define the event intensity as the daily-mean temperature averaged over the EM-DAT region and the event
period, so  100 * (change in intensity) / anom_mean_degC  is the share of the event anomaly attributable to climate change,
the counterpart of our  100 * (change in heat volume) / (event heat volume).
The geometry is loaded exactly as in validate_emdat_floor.py (functions_Yann.func_load_event + normalize_geo).

    python emdat_event_properties.py --validation-csv <...>_floodfill_warm_season.csv --out emdat_event_properties.csv
"""
import argparse, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, xarray as xr, geopandas as gpd
from shapely.geometry import MultiPolygon, Point
warnings.filterwarnings("ignore")

from config import EMDAT_GEOMETRY_DIR, ERA5_EXC_DIR

DEFAULT_PATH_SAVE = str(EMDAT_GEOMETRY_DIR)
DEFAULT_ANOM_ABS = f'{ERA5_EXC_DIR}/t2m_daily_ano_1deg_1980_2025_ref_1980_2025.nc'


def normalize_geo(geo):            # identical to validate_emdat_floor.py
    if isinstance(geo, gpd.GeoDataFrame):
        geo = geo.geometry
    if len(geo) > 1:
        geo = gpd.GeoSeries([MultiPolygon([g for g in geo if g is not None])], crs=geo.crs)
    if geo.crs is None:
        geo = geo.set_crs('EPSG:4326')
    return geo


def geometry_area_km2(geo):
    geo = normalize_geo(geo)
    g = geo.to_crs("EPSG:6933")
    return float((g.union_all() if hasattr(g, "union_all") else g.unary_union).area) / 1e6


def build_grid_gdf(lat, lon):      # identical to validate_emdat_floor.py
    lon2, lat2 = np.meshgrid(lon, lat)
    lon2_plot = np.where(lon2 > 180, lon2 - 360, lon2)
    return gpd.GeoDataFrame({'lat': lat2.ravel(), 'lon': lon2_plot.ravel(), 'lon_orig': lon2.ravel()},
                            geometry=[Point(x, y) for x, y in zip(lon2_plot.ravel(), lat2.ravel())], crs='EPSG:4326')


def event_anomaly(geo, anom_da, grid_gdf, start, end):
    """cos(lat)-weighted mean anomaly over grid points inside the geometry, averaged over days start..end (inclusive)."""
    geo = normalize_geo(geo)
    mask = None
    for g in geo.geometry:
        hit = grid_gdf.geometry.intersects(g)
        mask = hit if mask is None else (mask | hit)
    inside = grid_gdf[mask]
    if inside.empty:
        return np.nan, 0, 0
    sub = anom_da.sel(time=slice(str(start)[:10], str(end)[:10]))
    if sub.sizes.get("time", 0) == 0:
        return np.nan, len(inside), 0
    pts = sub.sel(lat=xr.DataArray(inside['lat'].values, dims='pts'),
                  lon=xr.DataArray(inside['lon_orig'].values, dims='pts'), method='nearest')
    w = np.cos(np.deg2rad(inside['lat'].values))
    daily = (pts.values * w[None, :]).sum(axis=1) / w.sum()          # area-weighted regional mean per day
    return float(np.nanmean(daily)), len(inside), int(sub.sizes["time"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--validation-csv", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--path-save", default=DEFAULT_PATH_SAVE)
    ap.add_argument("--anom-abs-nc", default=DEFAULT_ANOM_ABS, help="daily-mean t2m anomaly in deg C (NOT the standardized file)")
    args = ap.parse_args()
    from functions_Yann import func_load_event

    ds = xr.open_dataset(args.anom_abs_nc)
    var = next(v for v in ds.data_vars if v != 'time_bnds')
    anom_da = ds[var].transpose('time', 'lat', 'lon')
    grid_gdf = build_grid_gdf(anom_da.lat.values, anom_da.lon.values)

    val = pd.read_csv(args.validation_csv).drop_duplicates("DisNo.")
    rows = []
    for i, (_, r) in enumerate(val.iterrows(), 1):
        d = r["DisNo."]
        rec = {"DisNo.": d, "area_km2": np.nan, "anom_mean_degC": np.nan, "n_cells": 0, "n_days": 0, "error": ""}
        try:
            _nc, geo = func_load_event(d, args.path_save)
            rec["area_km2"] = geometry_area_km2(geo)
            s, e = r.get("start"), r.get("end")
            if pd.notna(s) and pd.notna(e):
                rec["anom_mean_degC"], rec["n_cells"], rec["n_days"] = event_anomaly(geo, anom_da, grid_gdf, s, e)
        except Exception as ex:
            rec["error"] = str(ex)[:200]
        rows.append(rec)
        if i % 25 == 0: print(f"  {i}/{len(val)}", flush=True)
    out = pd.DataFrame(rows); out.to_csv(args.out, index=False)
    print(f"{out['area_km2'].notna().sum():,} areas, {out['anom_mean_degC'].notna().sum():,} anomalies of {len(out):,} events -> {args.out}")


if __name__ == "__main__":
    main()
