"""
build_precomputed.py
────────────────────
Fill ``data/precomputed/`` (config.PRECOMPUTED_DIR) with the intermediate files
that ``notebooks/paper_figures.ipynb`` needs, so that the figures can be
reproduced without running the pipeline (and without the raw ERA5 / CMIP6 data).

This script is for the authors: run it once after ``run_pipeline.sh`` and
``run_final_estimates.sh`` have finished. Users of the repository do not need it.

Most files are copied unchanged. A few are reduced to what the notebook uses:

* ``bootstrap_ci_era5_hv.parquet``  the per-replicate arrays (``*_boot_full``)
  are dropped; summary columns and the PIT arrays are kept.
* ``bootstrap_ci_hv.parquet`` (per CMIP6 model, ~7 GB)  only label, model,
  metric, the PR percentiles and ``chain_ok`` (= the bootstrap chain of
  log10 PR has at least one finite value), which is all the notebook reads.
* ``indices_era5_1980-2025.nc`` (0.25 deg grids)  replaced by the cos(lat)-
  weighted means per AR6 land region (identical to what the notebook computes).
* ERA5 daily anomaly (1 deg, 4 GB)  replaced by the anomaly (minus the
  day-of-year climatology) on the days of the Figure 1 event.
* EM-DAT spreadsheet (may not be redistributed)  replaced by the number of
  EM-DAT heatwaves per country.

Usage (defaults for every source folder come from config.py):

    python src/build_precomputed.py
    python src/build_precomputed.py --event-dir /path/to/era5_lr_floor90_p95_333 \\
        --attr-dir /path/to/multi_dist_floor90_final ...

A MANIFEST.csv with size and SHA-256 of every file is written at the end.
"""
import argparse
import hashlib
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

TAG = config.TAG
YEAR_START, YEAR_END = 1980, 2025

# event-catalogue files read by the notebook
EVENT_FILES = [
    f"{TAG}_floodfill_labeled.nc",
    f"{TAG}_labeled.nc",
    f"{TAG}_hw_characteristics.parquet",
    f"{TAG}_hw_characteristics_warm_season.parquet",
    f"{TAG}_floodfill_hw_characteristics.parquet",
    f"{TAG}_floodfill_hw_characteristics_with_pop.parquet",
    f"{TAG}_floodfill_hw_characteristics_warm_season.parquet",
    f"{TAG}_floodfill_hw_characteristics_warm_season_with_pop.parquet",
    f"emdat_validation_{TAG}_floodfill_all_year.csv",
    f"emdat_validation_{TAG}_floodfill_warm_season.csv",
]
# attribution files copied unchanged
ATTR_FILES = [
    "temporal_pooling_era5_results.parquet",
    "temporal_pooling_era5_results_permodel.parquet",
    "final_attribution_estimates.parquet",
    "final_attribution_estimates_excl_failed.parquet",
    "weights_all_regions.parquet",
]
POP_YEARS = range(1980, 2030, 5)
EXCEEDANCE_NC = "heat_p95_floor90_1980_2025_land_150km_1deg.nc"
ANOMALY_NC = "t2m_daily_ano_1deg_1980_2025_ref_1980_2025.nc"
HI_INDEX_NC = "indices_era5_1980-2025.nc"


def log(msg):
    print(msg, flush=True)


def copy(src, dst, required=True):
    src, dst = Path(src), Path(dst)
    if not src.exists():
        if required:
            raise FileNotFoundError(src)
        log(f"  (skipped, not found) {src}")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    log(f"  {dst.relative_to(OUT)}  ({dst.stat().st_size / 1e6:.1f} MB)")


def write_parquet(df, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(dst, compression="zstd")
    log(f"  {dst.relative_to(OUT)}  ({dst.stat().st_size / 1e6:.1f} MB, reduced)")


# ─────────────────────────────────────────────────────────────────────────────
def build_events(event_dir):
    log("event catalogue")
    for f in EVENT_FILES:
        copy(Path(event_dir) / f, OUT / "label_events" / f)


def build_attribution(attr_dir, picontrol_csv):
    log("attribution")
    d = Path(attr_dir)
    for f in ATTR_FILES:
        copy(d / f, OUT / "attribution" / f, required=f != "final_attribution_estimates_excl_failed.parquet")
    copy(picontrol_csv, OUT / "attribution" / "picontrol_baselines.csv", required=False)

    # ERA5 bootstrap: drop the per-replicate arrays, keep summaries + PIT arrays
    src = d / "bootstrap_ci_era5_hv.parquet"
    cols = [c for c in pq.ParquetFile(src).schema_arrow.names if not c.endswith("_boot_full")]
    write_parquet(pd.read_parquet(src, columns=cols), OUT / "attribution" / "bootstrap_ci_era5_hv.parquet")

    # per-model bootstrap (~7 GB): read row group by row group
    src = d / "bootstrap_ci_hv.parquet"
    pf = pq.ParquetFile(src)
    keep = [c for c in ["label", "model", "metric", "distribution", "n_boot_valid",
                        "log10_pr_p2_5", "log10_pr_p50", "log10_pr_p97_5"] if c in pf.schema_arrow.names]
    parts = []
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i, columns=keep + ["log10_pr_boot_full"]).to_pandas()
        t["chain_ok"] = t.pop("log10_pr_boot_full").map(
            lambda a: a is not None and bool(np.any(~np.isnan(np.asarray(a, dtype=float)))))
        parts.append(t)
    write_parquet(pd.concat(parts, ignore_index=True), OUT / "attribution" / "bootstrap_ci_hv.parquet")


def build_sensitivity(sens_dir):
    log("sensitivity study")
    import sensitivity_scenarios as SENS
    sd = Path(sens_dir) / "detection_summaries"
    for n in SENS.GROUPS["analysis"]:
        for suffix in ("__floodfill.nc", "__floodfill_events.parquet", "__emdat.csv"):
            copy(sd / f"{n}{suffix}", OUT / "sensitivity" / "detection_summaries" / f"{n}{suffix}",
                 required=suffix != "__emdat.csv")


def build_heat_indicators(hi_dir):
    """Regional means of the cell-level indices, computed exactly as in the notebook."""
    log("heat indicators")
    import regionmask
    src = Path(hi_dir) / HI_INDEX_NC
    if not src.exists():
        log(f"  (skipped, not found) {src}")
        return
    ds = xr.load_dataset(src).sortby("lat")
    abbr = list(regionmask.defined_regions.ar6.land.abbrevs)
    assert ds.attrs["region_abbrevs"].split(",") == abbr
    reg = ds["region"].values
    w = np.cos(np.deg2rad(ds["lat"].values))[:, None] * np.ones(ds["lon"].size)[None, :]
    out = {}
    for v in ["txx", "tx90", "n_gt_tx90"]:
        a = ds[v].values
        if np.issubdtype(a.dtype, np.timedelta64):          # day counts decoded as timedelta
            a = a / np.timedelta64(1, "D")
        a = a.astype(float)
        res = np.full((len(abbr), a.shape[0]), np.nan)
        for r in range(len(abbr)):
            m = reg == r
            if m.any():
                x, ww = a[:, m], w[m]
                good = np.isfinite(x)
                with np.errstate(invalid="ignore", divide="ignore"):
                    res[r] = np.where(good, x * ww, 0).sum(1) / (good * ww).sum(1)
        out[v] = xr.DataArray(res, dims=("region", "year"), coords={"region": abbr, "year": ds["year"].values})
    rm = xr.Dataset(out, attrs={k: v for k, v in ds.attrs.items() if k != "landmask"})
    rm.attrs["note"] = f"cos(lat)-weighted means per AR6 land region of {HI_INDEX_NC} (build_precomputed.py)"
    dst = OUT / "heat_indicators" / HI_INDEX_NC.replace(".nc", "_regional_means.nc")
    dst.parent.mkdir(parents=True, exist_ok=True)
    rm.to_netcdf(dst)
    log(f"  {dst.relative_to(OUT)}  ({dst.stat().st_size / 1e6:.2f} MB, reduced)")


def build_era5(era5_exc_dir, gmst_file, event_dir):
    log("ERA5")
    copy(Path(era5_exc_dir) / EXCEEDANCE_NC, OUT / "era5" / EXCEEDANCE_NC)
    copy(gmst_file, OUT / "era5" / Path(gmst_file).name)

    # Figure 1: daily anomaly minus the day-of-year climatology, on the days of the event
    ev = pd.read_parquet(Path(event_dir) / f"{TAG}_floodfill_hw_characteristics.parquet")
    for c in ("start_date", "end_date"):
        ev[c] = pd.to_datetime(ev[c], errors="coerce")
    m = ((ev.start_date.dt.year == 2021) & ev.centroid_lat.between(44, 54) & ev.centroid_lon.between(230, 248)
         & ev.start_date.dt.month.isin([6, 7]) & (ev.duration_days >= 3))     # same selection as the notebook
    row = ev[m].sort_values("heat_volume", ascending=False).iloc[0]

    with xr.open_dataset(Path(era5_exc_dir) / ANOMALY_NC, use_cftime=True) as ds:
        da = ds["t2m"].transpose("time", "lat", "lon")
        times = pd.to_datetime([t.isoformat() for t in da.time.values])
        tidx = np.where((times >= row.start_date) & (times <= row.end_date))[0]
        doys, yrs = times.dayofyear.values, times.year.values
        ref = (yrs >= YEAR_START) & (yrs <= YEAR_END)
        block = da.isel(time=tidx).values.astype(np.float32)
        for k, d in enumerate(doys[tidx]):                       # = compute_doy_climatology in the notebook
            block[k] -= da.isel(time=np.where(ref & (doys == d))[0]).values.mean(axis=0)
        out = xr.Dataset({"t2m_anom": (("time", "lat", "lon"), block)},
                         coords={"time": times[tidx], "lat": da.lat.values, "lon": da.lon.values},
                         attrs={"note": f"{ANOMALY_NC} minus its day-of-year climatology ({YEAR_START}-{YEAR_END}), "
                                        f"days of event label {row.name} (Figure 1); build_precomputed.py"})
    dst = OUT / "era5" / "fig1_event_anomaly.nc"
    out.to_netcdf(dst, encoding={"t2m_anom": {"zlib": True, "complevel": 4}})
    log(f"  {dst.relative_to(OUT)}  ({dst.stat().st_size / 1e6:.2f} MB, reduced)")


def build_population(pop_dir):
    log("population")
    for y in POP_YEARS:
        copy(Path(pop_dir) / f"pop_{y}_1deg.nc", OUT / "population" / f"pop_{y}_1deg.nc")


def build_emdat(emdat_xlsx, emdat_props_csv):
    log("EM-DAT (aggregated)")
    p = Path(emdat_xlsx)
    if p.exists():
        hw = pd.read_excel(p)
        counts = (hw.groupby("ISO").agg(n_heatwaves=("DisNo.", "size"), Country=("Country", "first"),
                                        Subregion=("Subregion", "first")).reset_index())
        dst = OUT / "emdat" / "emdat_heatwave_counts_per_country.csv"
        dst.parent.mkdir(parents=True, exist_ok=True)
        counts.to_csv(dst, index=False)
        log(f"  {dst.relative_to(OUT)}  ({len(counts)} countries)")
    else:
        log(f"  (skipped, not found) {p}")
    copy(emdat_props_csv, OUT / "emdat" / "emdat_event_properties.csv", required=False)


def write_manifest():
    rows = []
    for f in sorted(OUT.rglob("*")):
        if f.is_file() and f.name not in ("MANIFEST.csv", "README.md"):
            rows.append(dict(file=str(f.relative_to(OUT)), bytes=f.stat().st_size,
                             sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
    pd.DataFrame(rows).to_csv(OUT / "MANIFEST.csv", index=False)
    log(f"MANIFEST.csv: {len(rows)} files, {sum(r['bytes'] for r in rows) / 1e6:.0f} MB in total")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=config.PRECOMPUTED_DIR)
    ap.add_argument("--event-dir", default=config.EVENT_DIR)
    ap.add_argument("--attr-dir", default=config.ATTR_DIR)
    ap.add_argument("--picontrol-csv", default=config.PICONTROL_CSV)
    ap.add_argument("--sens-dir", default=config.SENS_DIR)
    ap.add_argument("--heat-indicator-dir", default=config.HEAT_INDICATOR_DIR)
    ap.add_argument("--era5-exc-dir", default=config.ERA5_EXC_DIR)
    ap.add_argument("--gmst-file", default=config.ERA5_GMST_FILE)
    ap.add_argument("--pop-dir", default=config.POP_DIR_1DEG)
    ap.add_argument("--emdat-xlsx", default=config.EMDAT_XLSX)
    ap.add_argument("--emdat-props-csv", default=f"{config.OUTPUT_DIR}/emdat_event_properties.csv")
    ap.add_argument("--only", nargs="*", help="events attribution sensitivity heat_indicators era5 population emdat")
    a = ap.parse_args()

    OUT = Path(a.out)
    OUT.mkdir(parents=True, exist_ok=True)
    steps = {
        "events": lambda: build_events(a.event_dir),
        "attribution": lambda: build_attribution(a.attr_dir, a.picontrol_csv),
        "sensitivity": lambda: build_sensitivity(a.sens_dir),
        "heat_indicators": lambda: build_heat_indicators(a.heat_indicator_dir),
        "era5": lambda: build_era5(a.era5_exc_dir, a.gmst_file, a.event_dir),
        "population": lambda: build_population(a.pop_dir),
        "emdat": lambda: build_emdat(a.emdat_xlsx, a.emdat_props_csv),
    }
    for name in (a.only or steps):
        steps[name]()
    write_manifest()
