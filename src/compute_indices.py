#!/usr/bin/env python
"""
compute_indices.py
==================
Annual Tmax-based heat indices per grid cell, for the land cells of the IPCC AR6
land regions.  Run once per data source; the notebook then works on the small cached
NetCDF files this script writes.

Indices (one value per year and grid cell)
------------------------------------------
txx         hottest day of the year                                         [degC]
tx90        90th percentile of ALL daily Tmax values of that year           [degC]
n_gt_tx90   number of days with Tmax strictly above a calendar-day 90th-percentile
            threshold.  Threshold = 90th percentile of the Tmax values found in a
            15-day window centred on that day of year (+-7 days), pooled over all
            baseline years (default: all years processed).  One threshold per cell
            and day of year, no detrending.                                  [days]
n_valid     number of valid (non-NaN) days in the year (QC)                  [days]

Sources
-------
era5       ERA5 daily Tmax, 0.25 deg (main data set)
era5_1deg  ERA5 daily Tmax block-averaged 4x4 to 1 deg BEFORE any index is computed
           (like-for-like comparison with Berkeley Earth)
best       Berkeley Earth gridded daily TMAX, 1 deg (anomaly + 1951-1980 climatology),
           only used up to 2022 because the data end in Nov 2023

Land mask
---------
An ERA5 land-sea mask (fraction 0..1 on the 0.25 deg grid) can be applied (--landmask, on by
default, threshold --land-threshold 0.5): ocean cells are excluded BEFORE anything is computed.
For era5_1deg the daily Tmax is block-averaged over the LAND sub-cells only, and a 1 deg cell
is kept if its mean land fraction >= threshold.  Berkeley Earth only has land cells, so no
mask is applied there.

Calendar handling
-----------------
Thresholds live on a 365-day calendar.  29 Feb is NOT used to build thresholds and is
compared against the 28 Feb threshold.  Percentiles use numpy's default (linear
interpolation).

Example
-------
python compute_indices.py --source era5      --start 1980 --end 2025 --workers 4
python compute_indices.py --source era5_1deg --start 1980 --end 2022 --workers 4
python compute_indices.py --source best      --start 1980 --end 2022 --workers 4

Memory per worker is roughly  n_days * n_land_cells_in_band * 4 bytes * ~2.
Lower --lat-chunk or --workers if you run out of memory.
"""
import argparse
import multiprocessing as mp
import shutil
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import xarray as xr

warnings.filterwarnings("ignore", message="All-NaN slice encountered")
warnings.filterwarnings("ignore", message="Mean of empty slice")
warnings.filterwarnings("ignore", category=RuntimeWarning)

import config
ERA5_DIR = config.ERA5_TMAX_DIR
ERA5_PATTERN = "era5_deterministic_recent.t2m.025deg.1h.{year}.tmax1d.nc"
BEST_DIR = config.BEST_TMAX_DIR
BEST_PATTERN = "Complete_TMAX_Daily_LatLong1_{decade}.nc"
BEST_LAST_YEAR = 2022      # data end Nov 2023 -> last complete year is 2022
LANDMASK = config.ERA5_LANDMASK


# --------------------------------------------------------------------------- regions
def load_regions(spec="ar6.land"):
    """AR6 land regions.  'ar6.land' uses regionmask (which downloads the shapefile on
    first use and caches it).  Alternatively pass the path to a local copy of the
    IPCC-WGI-reference-regions shapefile / geojson (columns Name, Acronym, Type)."""
    import regionmask
    if spec == "ar6.land":
        return regionmask.defined_regions.ar6.land
    import geopandas as gpd
    gdf = gpd.read_file(spec)
    if "Type" in gdf.columns:
        gdf = gdf[gdf["Type"].astype(str).str.contains("Land")].reset_index(drop=True)
    return regionmask.from_geopandas(gdf, names="Name", abbrevs="Acronym", name="custom")


# --------------------------------------------------------------------------- helpers
def doy365_index(t):
    """0..364 index on a non-leap calendar; 29 Feb shares the index of 28 Feb."""
    doy = np.asarray(t.dayofyear)
    leap = np.asarray(t.is_leap_year)
    d = np.where(leap & (doy >= 60), doy - 1, doy)
    return d - 1


def block_mean(a, f):
    T, ny, nx = a.shape
    a = a.reshape(T, ny // f, f, nx // f, f)
    if np.isnan(a).any():
        return np.nanmean(a, axis=(2, 4))
    return a.mean(axis=(2, 4))


def native_grid(cfg):
    """Lat/lon of the grid the indices are computed on; lon wrapped to -180..180 and
    sorted.  Returns lat, lon_sorted, order (index that sorts the file's lon axis)."""
    if cfg["source"] in ("era5", "era5_1deg"):
        fn = Path(cfg["era5_dir"]) / cfg["era5_pattern"].format(year=cfg["start"])
        with xr.open_dataset(fn) as ds:
            lat, lon = ds["lat"].values, ds["lon"].values
        if cfg["source"] == "era5_1deg":
            f = cfg["coarsen"]
            lat = lat.reshape(-1, f).mean(1)
            lon = lon.reshape(-1, f).mean(1)
    else:
        fn = Path(cfg["best_dir"]) / cfg["best_pattern"].format(decade=cfg["start"] // 10 * 10)
        with xr.open_dataset(fn) as ds:
            lat, lon = ds["latitude"].values, ds["longitude"].values
    lon_w = ((lon + 180.0) % 360.0) - 180.0
    order = np.argsort(lon_w)
    return lat.astype(float), lon_w[order].astype(float), order


def era5_file_grid(cfg):
    """lat/lon of the ERA5 0.25 deg files in file order."""
    fn = Path(cfg["era5_dir"]) / cfg["era5_pattern"].format(year=cfg["start"])
    with xr.open_dataset(fn) as ds:
        return ds["lat"].values.astype(float), ds["lon"].values.astype(float)


def load_land_fraction(path, lat_f, lon_f):
    """Land fraction (0..1) of the land-sea mask on the ERA5 file grid (file order).
    Picks variable lsm / landmask / land_mask / mask (else the first variable); NaN = ocean."""
    with xr.open_dataset(path) as o:
        name = next((v for v in ("lsm", "landmask", "land_mask", "mask", "LSM") if v in o.data_vars),
                    next(iter(o.data_vars)))
        da = o[name]
        for d in list(da.dims):
            if d not in ("lat", "lon", "latitude", "longitude"):
                da = da.isel({d: 0}, drop=True)
        da = da.rename({k: v for k, v in {"latitude": "lat", "longitude": "lon"}.items() if k in da.dims}).load()
    da = da.fillna(0.0)
    if float(da.max()) > 1.5:                                   # e.g. percent
        da = da / float(da.max())
    da = da.assign_coords(lon=((da.lon + 180.0) % 360.0) - 180.0).sortby("lon").sortby("lat")
    tol = 0.51 * max(np.abs(np.diff(lat_f)).max(), np.abs(np.diff(lon_f)).max())
    lon_w = ((lon_f + 180.0) % 360.0) - 180.0
    out = da.reindex(lat=lat_f, lon=lon_w, method="nearest", tolerance=tol).values.astype(float)
    if np.isnan(out).any():
        raise ValueError(f"land mask {path} does not cover the ERA5 grid (variable '{name}')")
    return out


# --------------------------------------------------------------------------- readers
def read_era5_band(cfg, j0, j1, order, land_native=None):
    f = cfg["coarsen"] if cfg["source"] == "era5_1deg" else 1
    arrs, times = [], []
    for y in range(cfg["start"], cfg["end"] + 1):
        fn = Path(cfg["era5_dir"]) / cfg["era5_pattern"].format(year=y)
        if not fn.exists():
            raise FileNotFoundError(fn)
        with xr.open_dataset(fn) as ds:
            da = ds["t2m"].isel(lat=slice(j0 * f, j1 * f))
            a = da.values.astype(np.float32)
            units = str(ds["t2m"].attrs.get("units", "K"))
            t = ds["time"].to_index()
        if units.strip().upper() in ("K", "KELVIN"):
            a -= np.float32(273.15)
        if land_native is not None:                      # ocean -> NaN before any averaging
            a = np.where(land_native[j0 * f:j1 * f][None, :, :], a, np.float32(np.nan))
        if f > 1:
            a = block_mean(a, f)
        if not (np.asarray(t.year) == y).all():
            raise ValueError(f"{fn}: time axis does not only contain year {y}")
        arrs.append(a[..., order])
        times.append(t)
    return np.concatenate(arrs, axis=0), times[0].append(times[1:]) if len(times) > 1 else times[0]


def read_best_band(cfg, j0, j1, order, land_native=None):
    arrs, times = [], []
    for dec in sorted({y // 10 * 10 for y in range(cfg["start"], cfg["end"] + 1)}):
        fn = Path(cfg["best_dir"]) / cfg["best_pattern"].format(decade=dec)
        if not fn.exists():
            raise FileNotFoundError(fn)
        with xr.open_dataset(fn) as ds:
            anom = ds["temperature"].isel(latitude=slice(j0, j1)).values.astype(np.float32)
            clim = ds["climatology"].isel(latitude=slice(j0, j1)).values.astype(np.float32)
            t = ds["time"].to_index()
        a = anom + clim[doy365_index(t)]          # anomaly + 1951-1980 daily climatology
        keep = (np.asarray(t.year) >= cfg["start"]) & (np.asarray(t.year) <= cfg["end"])
        arrs.append(a[keep][..., order])
        times.append(t[keep])
    return np.concatenate(arrs, axis=0), times[0].append(times[1:]) if len(times) > 1 else times[0]


def read_band(cfg, j0, j1, order, land_native=None):
    if cfg["source"] == "best":
        return read_best_band(cfg, j0, j1, order)
    return read_era5_band(cfg, j0, j1, order, land_native)


# --------------------------------------------------------------------------- core
def compute_cells(X, years, didx, feb29, cfg):
    """X: (T, ncell) daily Tmax [degC].  Returns arrays of shape (nyear, ncell)."""
    q, window = cfg["percentile"], cfg["window"]
    all_years = np.arange(cfg["start"], cfg["end"] + 1)
    base_years = [y for y in all_years if cfg["baseline"][0] <= y <= cfg["baseline"][1]]
    nc = X.shape[1]

    # ---- calendar-day threshold: 15-day window, pooled over baseline years
    clim = np.full((len(base_years), 365, nc), np.nan, np.float32)
    for k, y in enumerate(base_years):
        sel = np.flatnonzero((years == y) & ~feb29)
        clim[k, didx[sel]] = X[sel]
    offs = np.arange(-(window // 2), window // 2 + 1)
    thr = np.empty((365, nc), np.float32)
    for d in range(365):
        pool = clim[:, (d + offs) % 365, :].reshape(-1, nc)
        if np.isnan(pool).any():
            thr[d] = np.nanpercentile(pool, q, axis=0)
        else:
            thr[d] = np.percentile(pool, q, axis=0)
    del clim

    # ---- annual indices
    ny = len(all_years)
    txx = np.full((ny, nc), np.nan, np.float32)
    tx90 = np.full((ny, nc), np.nan, np.float32)
    ngt = np.full((ny, nc), np.nan, np.float32)
    nvalid = np.zeros((ny, nc), np.int16)
    for k, y in enumerate(all_years):
        sel = np.flatnonzero(years == y)
        xs = X[sel]
        nv = (~np.isnan(xs)).sum(0)
        nvalid[k] = nv
        ok = nv >= cfg["min_valid_frac"] * len(sel)
        txx[k] = np.where(ok, np.nanmax(xs, axis=0), np.nan)
        tx90[k] = np.where(ok, np.nanpercentile(xs, q, axis=0), np.nan)
        ngt[k] = np.where(ok, (xs > thr[didx[sel]]).sum(0), np.nan)
    return txx, tx90, ngt, nvalid


def process_band(cfg, j0, j1, reg_band, order, land_native=None):
    out = Path(cfg["tmpdir"]) / f"band_{j0:05d}_{j1:05d}.npz"
    if out.exists():
        return j0, j1, "cached"
    land = np.flatnonzero(reg_band.ravel() >= 0)
    if land.size == 0:
        return j0, j1, "no land"
    X, times = read_band(cfg, j0, j1, order, land_native)
    T = X.shape[0]
    Xf = X.reshape(T, -1)[:, land]
    del X
    years = np.asarray(times.year)
    feb29 = np.asarray((times.month == 2) & (times.day == 29))
    didx = doy365_index(times)

    n_years = cfg["end"] - cfg["start"] + 1
    res = [np.empty((n_years, land.size), np.float32) for _ in range(3)]
    nv = np.empty((n_years, land.size), np.int16)
    for c0 in range(0, land.size, cfg["cell_chunk"]):
        c1 = min(c0 + cfg["cell_chunk"], land.size)
        a, b, c, d = compute_cells(Xf[:, c0:c1], years, didx, feb29, cfg)
        res[0][:, c0:c1], res[1][:, c0:c1], res[2][:, c0:c1], nv[:, c0:c1] = a, b, c, d
    np.savez_compressed(out, land=land, txx=res[0], tx90=res[1], ngt=res[2], nvalid=nv)
    return j0, j1, "done"


# --------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", required=True, choices=["era5", "era5_1deg", "best"])
    p.add_argument("--start", type=int, default=1980)
    p.add_argument("--end", type=int, default=None, help="default: 2025 (ERA5), 2022 (BEST)")
    p.add_argument("--baseline", type=int, nargs=2, default=None,
                   help="baseline years for the percentile threshold (default: start end)")
    p.add_argument("--outdir", default=config.HEAT_INDICATOR_DIR)
    p.add_argument("--regions", default="ar6.land",
                   help="'ar6.land' (regionmask) or path to a local AR6 shapefile/geojson")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--lat-chunk", type=int, default=None,
                   help="grid rows per band (default 60 for 0.25deg, 15 for 1deg)")
    p.add_argument("--cell-chunk", type=int, default=4000)
    p.add_argument("--percentile", type=float, default=90.0)
    p.add_argument("--window", type=int, default=15, help="odd number of days")
    p.add_argument("--min-valid-frac", type=float, default=0.9)
    p.add_argument("--coarsen", type=int, default=4, help="block factor for era5_1deg")
    p.add_argument("--era5-dir", default=ERA5_DIR)
    p.add_argument("--era5-pattern", default=ERA5_PATTERN)
    p.add_argument("--best-dir", default=BEST_DIR)
    p.add_argument("--best-pattern", default=BEST_PATTERN)
    p.add_argument("--landmask", default=LANDMASK, help="ERA5 land-sea mask NetCDF (0.25 deg)")
    p.add_argument("--land-threshold", type=float, default=0.5, help="land fraction >= this counts as land")
    p.add_argument("--no-landmask", action="store_true", help="do not apply a land mask")
    p.add_argument("--keep-tmp", action="store_true")
    a = p.parse_args()

    if a.window % 2 == 0:
        sys.exit("--window must be odd")
    end = a.end if a.end is not None else (BEST_LAST_YEAR if a.source == "best" else 2025)
    if a.source == "best" and end > BEST_LAST_YEAR:
        sys.exit(f"Berkeley Earth data end in Nov 2023: use --end <= {BEST_LAST_YEAR}")
    baseline = tuple(a.baseline) if a.baseline else (a.start, end)
    lat_chunk = a.lat_chunk or (60 if a.source == "era5" else 15)

    outdir = Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    tag = f"{a.source}_{a.start}-{end}"
    tmpdir = outdir / f"tmp_{tag}"
    tmpdir.mkdir(exist_ok=True)

    cfg = dict(source=a.source, start=a.start, end=end, baseline=baseline,
               percentile=a.percentile, window=a.window, min_valid_frac=a.min_valid_frac,
               coarsen=a.coarsen, era5_dir=a.era5_dir, era5_pattern=a.era5_pattern,
               best_dir=a.best_dir, best_pattern=a.best_pattern, tmpdir=str(tmpdir),
               cell_chunk=a.cell_chunk)

    t0 = time.time()
    regions = load_regions(a.regions)
    lat, lon, order = native_grid(cfg)
    mask = regions.mask(lon, lat).values
    pos = np.full(mask.shape, -1, np.int16)
    for i, n in enumerate(regions.numbers):
        pos[mask == n] = i
    land_native, land_frac = None, np.ones(pos.shape, np.float32)
    if a.source != "best" and not a.no_landmask:
        lat_f, lon_f = era5_file_grid(cfg)
        frac = load_land_fraction(a.landmask, lat_f, lon_f)               # file order, 0.25 deg
        land_native = frac >= a.land_threshold
        f = cfg["coarsen"] if a.source == "era5_1deg" else 1
        frac_pipe = frac.reshape(frac.shape[0] // f, f, frac.shape[1] // f, f).mean(axis=(1, 3))[:, order]
        land_frac = frac_pipe.astype(np.float32)
        n_before = int((pos >= 0).sum())
        pos[land_frac < a.land_threshold] = -1
        print(f"[{tag}] land mask applied (threshold {a.land_threshold}): region cells {n_before} -> {int((pos >= 0).sum())}", flush=True)
    nlat, nlon = pos.shape
    print(f"[{tag}] grid {nlat}x{nlon}, {int((pos >= 0).sum())} land-region cells, "
          f"{len(regions)} regions, baseline {baseline}, window {a.window} d, "
          f"p{a.percentile:g}", flush=True)

    bands = [(j, min(j + lat_chunk, nlat)) for j in range(0, nlat, lat_chunk)]
    if a.workers <= 1:
        for j0, j1 in bands:
            print(f"  band {j0}-{j1}: {process_band(cfg, j0, j1, pos[j0:j1], order, land_native)[2]}",
                  flush=True)
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=a.workers, mp_context=ctx) as ex:
            futs = [ex.submit(process_band, cfg, j0, j1, pos[j0:j1], order, land_native) for j0, j1 in bands]
            for f in as_completed(futs):
                j0, j1, status = f.result()
                print(f"  band {j0}-{j1}: {status}  ({time.time() - t0:.0f} s)", flush=True)

    # ---- merge
    years = np.arange(a.start, end + 1)
    shape = (len(years), nlat, nlon)
    data = {k: np.full(shape, np.nan, np.float32) for k in ("txx", "tx90", "ngt")}
    nvalid = np.zeros(shape, np.int16)
    for j0, j1 in bands:
        fn = tmpdir / f"band_{j0:05d}_{j1:05d}.npz"
        if not fn.exists():
            continue
        z = np.load(fn)
        r, c = np.unravel_index(z["land"], (j1 - j0, nlon))
        for k in data:
            data[k][:, j0 + r, c] = z[k]
        nvalid[:, j0 + r, c] = z["nvalid"]

    ds = xr.Dataset(
        {"txx": (("year", "lat", "lon"), data["txx"], {"units": "degC", "long_name": "hottest day of the year"}),
         "tx90": (("year", "lat", "lon"), data["tx90"], {"units": "degC", "long_name": f"{a.percentile:g}th percentile of daily Tmax in that year"}),
         "n_gt_tx90": (("year", "lat", "lon"), data["ngt"], {"units": "days", "long_name": f"days above calendar-day p{a.percentile:g} threshold ({a.window}-day window, baseline {baseline[0]}-{baseline[1]})"}),
         "n_valid": (("year", "lat", "lon"), nvalid, {"units": "days", "long_name": "number of valid days"}),
         "region": (("lat", "lon"), pos, {"long_name": "index into region_abbrevs (-1 = outside AR6 land regions or not land)"}),
         "land_fraction": (("lat", "lon"), land_frac, {"long_name": "ERA5 land fraction on this grid (1 where no mask applied)"})},
        coords={"year": years, "lat": lat, "lon": lon})
    ds.attrs.update(source=a.source, baseline=f"{baseline[0]}-{baseline[1]}", window_days=a.window,
                    percentile=a.percentile, region_abbrevs=",".join(regions.abbrevs),
                    calendar_note="365-day calendar for thresholds; 29 Feb compared with 28 Feb threshold",
                    landmask=("none" if (a.source == "best" or a.no_landmask) else f"{a.landmask} (fraction >= {a.land_threshold})"),
                    created=time.strftime("%Y-%m-%d %H:%M"), script="compute_indices.py")
    enc = {k: {"zlib": True, "complevel": 4} for k in ds.data_vars}
    outfile = outdir / f"indices_{tag}.nc"
    ds.to_netcdf(outfile, encoding=enc)
    if not a.keep_tmp:
        shutil.rmtree(tmpdir)
    print(f"[{tag}] wrote {outfile}  ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
