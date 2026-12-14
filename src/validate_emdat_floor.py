#!/usr/bin/env python
"""
validate_emdat_floor.py
───────────────────────
Cross-check the ERA5 heatwave detection (flood-fill footprints) against EM-DAT.

For every EM-DAT heatwave (2000-2025) the event geometry and time window (as prepared
by Y. Quilcaille, loaded with functions_Yann.func_load_event) are intersected with the
labelled flood-fill events; an EM-DAT event counts as detected if at least one of our
events overlaps it in space and time.

Input directory:
    <LABEL_BASE>/{dataset}_{percentile}_{kernel}        (LABEL_BASE: see config.py)
or an explicit --input-dir.

Usage (paper catalogue):
    python validate_emdat_floor.py --dataset era5_lr_floor90 --percentile p95 --kernel 333

Two catalogues are validated per dataset and one CSV is written for each:
  emdat_validation_<tag>_floodfill_all_year.csv     plain catalogue (no minimum duration)
  emdat_validation_<tag>_floodfill_warm_season.csv  *_warm_season.parquet = analysis catalogue
                                                    (floor + minimum duration of 3 days)
(The "warm_season" file name is historical; with the absolute floor the catalogue is not
restricted to a season.) The number and percentage of detected EM-DAT events are printed.
Several datasets can be given to --dataset; they are then also compared event by event.
"""

import argparse
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import geopandas as gpd
from shapely.geometry import Point

warnings.filterwarnings("ignore")

from config import LABEL_BASE, EMDAT_XLSX, EMDAT_GEOMETRY_DIR, ERA5_EXC_DIR

try:
    from functions_Yann import func_load_event, treat_emdat_event
    YANN_AVAILABLE = True
except ImportError:
    YANN_AVAILABLE = False
    print("WARNING: functions_Yann not found — geo loading will be skipped.")


# ══════════════════════════════════════════════════════════════════════════════
# STATIC CONFIG -- kept as defaults, all overridable via CLI now
# ══════════════════════════════════════════════════════════════════════════════

DEFAULT_DATASET = 'era5_lr_floor90'
DEFAULT_PERCENTILE = 'p95'
DEFAULT_KERNEL = '333'

DEFAULT_LABEL_BASE = str(LABEL_BASE)
DEFAULT_EMDAT_XLSX = str(EMDAT_XLSX)
DEFAULT_PATH_SAVE = str(EMDAT_GEOMETRY_DIR)
DEFAULT_ANOM_NC = f'{ERA5_EXC_DIR}/t2m_daily_ano_std_1deg_1980_2025_ref_1980_2025.nc'


# ══════════════════════════════════════════════════════════════════════════════
# PATH / INPUT HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def parse_input_dir(input_dir: Path):
    """
    Infer dataset, percentile and kernel from e.g.
        .../era5_lr_p95_333
    Kept for --input-dir override users; not used on the new --dataset/
    --percentile/--kernel path, which already has these directly.
    """
    tag = input_dir.name
    m = re.fullmatch(r'(era5_(?:lr|hr)(?:_floor\d+)?)_(p(?:90|95))_(\d+)', tag)
    if not m:
        raise ValueError(
            f"Could not infer dataset/percentile/kernel from directory name "
            f"'{tag}'. Expected e.g. era5_lr_p95_333, or pass --dataset/"
            f"--percentile/--kernel directly instead of --input-dir."
        )
    return m.group(1), m.group(2), m.group(3)


def build_paths(args):
    """
    Two ways in:
      1. --input-dir given directly -> parse dataset/percentile/kernel FROM it
         (old behavior, unchanged).
      2. --dataset/--percentile given -> BUILD input_dir directly from them
         (new behavior) -- this is the direction a calling pipeline script
         should prefer, since it already has these values and constructing
         a string for this script to re-parse was the fragile part.
    """
    if args.input_dir is not None:
        input_dir = Path(args.input_dir)
        dataset, percentile, kernel_tag = parse_input_dir(input_dir)
    else:
        dataset, percentile, kernel_tag = args.dataset, args.percentile, args.kernel
        input_dir = Path(args.label_base) / f'{dataset}_{percentile}_{kernel_tag}'

    tag = f'{dataset}_{percentile}'

    # Floor runs: dataset name like era5_lr_floor90. NOTE the label_events
    # output sits under era5/lr (not era5/lr_floor90) -- build_paths above
    # already hard-codes 'lr', which is right for era5_lr*; era5_hr* would
    # need 'hr' (unchanged limitation of the original script).
    is_floor = '_floor' in dataset

    return {
        'input_dir': input_dir,
        'tag': tag,
        'is_floor': is_floor,

        'ff_labeled_nc': input_dir / f'{tag}_floodfill_labeled.nc',
        'all_year_pq': input_dir / f'{tag}_floodfill_hw_characteristics.parquet',
        'warm_season_pq': (
            input_dir / f'{tag}_floodfill_hw_characteristics_warm_season.parquet'
        ),

        'anom_nc': Path(args.anom_nc),
        'emdat_xlsx': args.emdat_xlsx,
        'path_save': args.path_save,

        'all_year_csv': input_dir / f'emdat_validation_{tag}_floodfill_all_year.csv',
        'warm_season_csv': (
            input_dir / f'emdat_validation_{tag}_floodfill_warm_season.csv'
        ),

        'dataset': dataset,
        'percentile': percentile,
        'kernel': kernel_tag,
    }


# ══════════════════════════════════════════════════════════════════════════════
# DATA LOADING (unchanged from original)
# ══════════════════════════════════════════════════════════════════════════════

def load_labeled(path: str):
    ds = xr.open_dataset(path, use_cftime=True)
    var = next(v for v in ds.data_vars if v != 'time_bnds')
    da = ds[var].transpose('time', 'lat', 'lon')
    lat = da.lat.values
    lon = da.lon.values
    times = pd.to_datetime([t.isoformat() for t in da.time.values])
    return da, lat, lon, times


def load_anom(path: str):
    ds = xr.open_dataset(path, use_cftime=True)
    var = next(v for v in ds.data_vars if v != 'time_bnds')
    return ds[var]


def build_grid_gdf(lat: np.ndarray, lon: np.ndarray) -> gpd.GeoDataFrame:
    lon2, lat2 = np.meshgrid(lon, lat)
    lon2_plot = np.where(lon2 > 180, lon2 - 360, lon2)

    return gpd.GeoDataFrame(
        {
            'lat': lat2.ravel(),
            'lon': lon2_plot.ravel(),
            'lon_orig': lon2.ravel(),
        },
        geometry=[
            Point(x, y)
            for x, y in zip(lon2_plot.ravel(), lat2.ravel())
        ],
        crs='EPSG:4326'
    )


def load_catalogue(path: Path, kind: str) -> pd.DataFrame:
    """
    Load an all-year or warm-season flood-fill characteristics catalogue.

    For warm-season rows, label_events.py may have split a single original
    flood-fill label into several occurrence rows. In that case:
        index/label = new occurrence label
        orig_label  = original flood-fill label
        start_date/end_date = occurrence-specific dates
    """
    if not path.exists():
        raise FileNotFoundError(f'{kind} catalogue not found: {path}')

    df = pd.read_parquet(path).copy()

    if len(df) == 0:
        return df

    if 'orig_label' not in df.columns:
        # Defensive fallback for older catalogues.
        df['orig_label'] = df.index.astype(int)

    df['orig_label'] = pd.to_numeric(df['orig_label'], errors='coerce')
    df['start_date'] = pd.to_datetime(df['start_date'], errors='coerce')
    df['end_date'] = pd.to_datetime(df['end_date'], errors='coerce')

    return df


# ══════════════════════════════════════════════════════════════════════════════
# EM-DAT MATCHING (unchanged from original)
# ══════════════════════════════════════════════════════════════════════════════

def normalize_geo(geo):
    if isinstance(geo, gpd.GeoDataFrame):
        geo = geo.geometry

    if len(geo) > 1:
        from shapely.geometry import MultiPolygon
        geo = gpd.GeoSeries(
            [MultiPolygon([g for g in geo if g is not None])],
            crs=geo.crs
        )

    if geo.crs is None:
        geo = geo.set_crs('EPSG:4326')

    return geo


def check_overlap(
    identifier,
    labeled_da,
    labeled_times,
    anom_da,
    grid_gdf,
    path_save: str,
    catalogue: pd.DataFrame,
):
    """
    Check whether an EM-DAT event overlaps at least one detected flood-fill
    event in space and time.

    For ALL-YEAR:
        candidate flood-fill labels are matched directly against the catalogue.

    For WARM-SEASON:
        candidate flood-fill labels are matched against orig_label plus the
        occurrence-specific start/end dates in the warm-season catalogue.
        This is important because label_events.py splits multi-season events
        into occurrence rows while the flood-fill NetCDF retains the original
        label IDs.
    """
    if not YANN_AVAILABLE:
        return None, None

    try:
        nc, geo = func_load_event(identifier, path_save)
        geo = normalize_geo(geo)
        info = treat_emdat_event(nc, geo)
        start_date, end_date = info.select_time(anom_da, select=False)
    except Exception as e:
        print(f'  [{identifier}] load error: {e}')
        return None, None

    mask = None
    for g in geo.geometry:
        hit = grid_gdf.geometry.intersects(g)
        mask = hit if mask is None else (mask | hit)

    inside = grid_gdf[mask]

    if inside.empty:
        print(f'  [{identifier}] no grid cells inside event geometry')
        return False, None

    lats = inside['lat'].values
    lons_orig = inside['lon_orig'].values

    start_str = start_date.strftime('%Y-%m-%d')
    end_str = end_date.strftime('%Y-%m-%d')

    t_mask = (
        (labeled_times >= start_str) &
        (labeled_times <= end_str)
    )
    tidx = np.where(t_mask)[0]

    if len(tidx) == 0:
        print(f'  [{identifier}] outside labeled time range')
        return False, None

    li = np.array([
        np.argmin(np.abs(labeled_da.lat.values - la))
        for la in lats
    ])
    lj = np.array([
        np.argmin(np.abs(labeled_da.lon.values - lo))
        for lo in lons_orig
    ])

    lab_block = labeled_da.isel(time=tidx).values

    matched_orig_labels = set()

    for t in range(lab_block.shape[0]):
        vals = lab_block[t][li, lj]
        matched_orig_labels.update(int(v) for v in vals if v > 0)

    candidates = catalogue[
        catalogue['orig_label'].isin(matched_orig_labels)
    ].copy()

    if len(candidates):
        candidates = candidates[
            (candidates['start_date'] <= pd.Timestamp(end_str)) &
            (candidates['end_date'] >= pd.Timestamp(start_str))
        ]

    detected = len(candidates) > 0

    try:
        anom_sub = anom_da.sel(time=slice(start_str, end_str))
        anom_pts = anom_sub.sel(
            lat=xr.DataArray(lats, dims='pts'),
            lon=xr.DataArray(lons_orig, dims='pts'),
            method='nearest'
        )
        daily_mean = anom_pts.mean(dim='pts')
        peak_time = str(
            daily_mean.isel(
                time=int(daily_mean.argmax('time'))
            ).time.values
        )[:10]
    except Exception:
        peak_time = None

    return detected, {
        'start': start_str,
        'end': end_str,
        'peak_date': peak_time,
        'n_labels_matched': len(candidates),
        'matched_labels': ','.join(
            str(int(x)) for x in sorted(candidates.index)
        ),
        'matched_orig_labels': ','.join(
            str(int(x)) for x in sorted(candidates['orig_label'].dropna().unique())
        ),
    }


# ══════════════════════════════════════════════════════════════════════════════
# VALIDATION RUNNER (unchanged from original)
# ══════════════════════════════════════════════════════════════════════════════

def validate_catalogue(
    catalogue_name,
    catalogue_path,
    output_csv,
    emdat,
    labeled_da,
    labeled_times,
    anom_da,
    grid_gdf,
    paths,
    resume=False,
):
    print('\n' + '=' * 70)
    print(f'  Validating: {catalogue_name}')
    print(f'  Catalogue : {catalogue_path}')
    print(f'  Output    : {output_csv}')
    print('=' * 70)

    catalogue = load_catalogue(catalogue_path, catalogue_name)
    print(f'  Catalogue rows: {len(catalogue):,}')

    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done_ids = set()
    existing_rows = []

    if resume and out_path.exists():
        df_done = pd.read_csv(out_path)
        if 'DisNo.' in df_done.columns:
            done_ids = set(df_done['DisNo.'].dropna())
            existing_rows = df_done.to_dict('records')
            print(f'  Resuming: {len(done_ids):,} events already done')

    todo = emdat[~emdat['DisNo.'].isin(done_ids)]
    print(f'  Processing: {len(todo):,} events')

    results = list(existing_rows)
    n_ok = n_miss = n_skip = 0

    for i, (_, row) in enumerate(todo.iterrows()):
        identifier = row['DisNo.']
        country = row.get('Country', '')
        iso3 = row.get('ISO', '')

        print(f'  [{i + 1}/{len(todo)}] {identifier}  ({country})')

        detected, info = check_overlap(
            identifier,
            labeled_da,
            labeled_times,
            anom_da,
            grid_gdf,
            paths['path_save'],
            catalogue,
        )

        if detected is None:
            n_skip += 1
        elif detected:
            n_ok += 1
        else:
            n_miss += 1

        results.append({
            'DisNo.': identifier,
            'country': country,
            'iso3': iso3,
            'emdat_continent': row.get('Continent', None),
            'dataset': paths['dataset'],
            'percentile': paths['percentile'],
            'kernel': paths['kernel'],
            'catalogue': catalogue_name,
            'detected': detected,
            **(info if info else {
                'start': None,
                'end': None,
                'peak_date': None,
                'n_labels_matched': 0,
                'matched_labels': '',
                'matched_orig_labels': '',
            }),
        })

        if (i + 1) % 50 == 0:
            pd.DataFrame(results).to_csv(out_path, index=False)
            print(f'  Checkpoint saved ({i + 1} processed)')

    df_out = pd.DataFrame(results)
    df_out.to_csv(out_path, index=False)

    n_valid = int(df_out['detected'].notna().sum())
    n_det = int((df_out['detected'] == True).sum())
    pct = 100 * n_det / max(n_valid, 1)

    print('\n' + '-' * 70)
    print(f'  {catalogue_name}')
    print(f'  Total EM-DAT events : {len(df_out):,}')
    print(f'  Valid               : {n_valid:,}')
    print(f'  Detected            : {n_det:,} ({pct:.1f}%)')
    print(f'  Not detected        : {n_valid - n_det:,} ({100 - pct:.1f}%)')
    print(f'  Skipped             : {n_skip:,}')
    print(f'  Output              : {out_path}')
    print('-' * 70)

    return df_out, n_det, n_valid


# ══════════════════════════════════════════════════════════════════════════════
# COMPARISON WITH A REFERENCE RUN (e.g. the old 3-month warm-season rule)
# ══════════════════════════════════════════════════════════════════════════════

def compare_dfs(df_new, new_tag, df_ref, ref_tag, ref_label, out_csv):
    """
    Compare two validation tables (columns 'DisNo.', 'country', 'detected',
    optional 'emdat_continent') event by event. Only EM-DAT events that are
    valid (detected True/False, not NaN) in BOTH tables are compared.
    """
    cols = ['DisNo.', 'country', 'detected']
    if 'emdat_continent' in df_new.columns:
        cols.append('emdat_continent')
    m = (df_new[cols]
         .merge(df_ref[['DisNo.', 'detected']], on='DisNo.',
                how='inner', suffixes=('_new', '_ref')))
    m = m[m['detected_new'].notna() & m['detected_ref'].notna()].copy()
    new = m['detected_new'].astype(bool)
    ref = m['detected_ref'].astype(bool)
    m['status'] = np.select(
        [new & ref, new & ~ref, ~new & ref],
        ['both', 'new_only', 'ref_only'], default='neither')

    n = len(m)
    print('\n' + '=' * 70)
    print(f'  COMPARISON: {new_tag}  vs  {ref_tag} ({ref_label})')
    print('=' * 70)
    print(f'  EM-DAT events valid in both    : {n:,}')
    if n == 0:
        print('  (no overlap -- nothing to compare)')
        return m
    print(f'  Detected by new, {new.sum():,} ({100*new.mean():.1f}%)   '
          f'by reference, {ref.sum():,} ({100*ref.mean():.1f}%)')
    for st in ('both', 'new_only', 'ref_only', 'neither'):
        print(f'    {st:<9}: {int((m["status"] == st).sum()):,}')

    grp = 'emdat_continent' if 'emdat_continent' in m.columns and \
        m['emdat_continent'].notna().any() else 'country'
    tab = (m.assign(new=new, ref=ref).groupby(grp)
           .agg(n=('new', 'size'), detected_new=('new', 'sum'),
                detected_ref=('ref', 'sum')))
    tab['rate_new_%'] = (100 * tab['detected_new'] / tab['n']).round(1)
    tab['rate_ref_%'] = (100 * tab['detected_ref'] / tab['n']).round(1)
    tab = tab.sort_values('n', ascending=False)
    print(f'\n  Detection by {grp} (top 15 by number of EM-DAT events):')
    print(tab.head(15).to_string())

    m.to_csv(out_csv, index=False)
    print(f'\n  Per-event comparison -> {out_csv}')
    print('=' * 70)
    return m


def compare_with_reference(df_new, new_tag, ref_dir: Path, out_dir: Path):
    """Compare against a reference run's WARM-SEASON validation CSV on disk."""
    ref_dataset, ref_pct, _ = parse_input_dir(ref_dir)
    ref_tag = f'{ref_dataset}_{ref_pct}'
    ref_csv = ref_dir / f'emdat_validation_{ref_tag}_floodfill_warm_season.csv'
    if not ref_csv.exists():
        print(f'\n[compare] Reference CSV not found: {ref_csv}\n'
              f'          Run this script on the reference run first.')
        return None
    return compare_dfs(df_new, new_tag, pd.read_csv(ref_csv), ref_tag,
                       'warm-season rule',
                       out_dir / f'emdat_validation_{new_tag}_vs_{ref_tag}.csv')


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def run_one(args, dataset, emdat):
    """Validate one run (floored or not). Returns a dict of results."""
    args = argparse.Namespace(**vars(args))
    args.dataset = dataset
    paths = build_paths(args)

    print('\n' + '=' * 70)
    print(f"  EM-DAT validation: {paths['tag']}"
          f"  ({'FLOOR' if paths['is_floor'] else 'original season rule'})")
    print(f"  Input dir : {paths['input_dir']}")
    print(f"  Floodfill : {paths['ff_labeled_nc']}")
    print('=' * 70)

    required = ['ff_labeled_nc', 'all_year_pq', 'warm_season_pq']
    for key in required:
        if not paths[key].exists():
            raise FileNotFoundError(
                f"Required input file not found: {paths[key]}")

    print(f'\nLoading flood-fill labeled: {paths["ff_labeled_nc"]}')
    labeled_da, lat, lon, labeled_times = load_labeled(
        str(paths['ff_labeled_nc']))
    print(f'  Shape: {labeled_da.shape}')
    print(f'Loading anomaly: {paths["anom_nc"]}')
    anom_da = load_anom(str(paths['anom_nc']))
    print('Building grid GeoDataFrame...')
    grid_gdf = build_grid_gdf(lat, lon)
    print(f'  {len(grid_gdf):,} grid cells')

    out = {'paths': paths, 'is_floor': paths['is_floor']}
    # NOTE: for floor runs the *_warm_season.parquet is the ANALYSIS catalogue
    # (floor rule + min-duration filter; name kept for downstream paths), the
    # plain parquet has no min-duration filter.
    cats = [('all_year', 'all_year_pq', 'all_year_csv'),
            ('warm_season', 'warm_season_pq', 'warm_season_csv')]
    for name, pq_key, csv_key in cats:
        df, det, valid = validate_catalogue(
            name, paths[pq_key], paths[csv_key], emdat, labeled_da,
            labeled_times, anom_da, grid_gdf, paths, resume=args.resume)
        out[name] = (df, det, valid)
    return out


def _row(label, det, valid):
    return (f'  {label:<44} {det:>9,} {valid:>9,} '
            f'{100 * det / max(valid, 1):>8.1f}%')


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        '--dataset', default=DEFAULT_DATASET, nargs='+',
        help=f"One or more datasets, e.g. era5_lr (original season rule) "
             f"and/or era5_lr_floor90 (absolute floor). Giving both validates "
             f"both and prints a side-by-side summary + per-event comparison "
             f"(default: {DEFAULT_DATASET}). Ignored if --input-dir is given.",
    )
    parser.add_argument(
        '--percentile', default=DEFAULT_PERCENTILE,
        help=f"e.g. p95 (default: {DEFAULT_PERCENTILE}). Applies to all "
             f"datasets. Ignored if --input-dir is given.",
    )
    parser.add_argument(
        '--kernel', default=DEFAULT_KERNEL,
        help=f"Majority-filter kernel tag (default: {DEFAULT_KERNEL}). "
             f"Ignored if --input-dir is given.",
    )
    parser.add_argument(
        '--label-base', default=DEFAULT_LABEL_BASE,
        help=f"Folder with the label_events_floor.py output folders (default: {DEFAULT_LABEL_BASE}).",
    )
    parser.add_argument(
        '--input-dir', type=Path, default=None,
        help='Explicit override for ONE input directory (old-style usage); '
             'dataset/percentile/kernel are parsed from its name.',
    )
    parser.add_argument('--emdat-xlsx', default=DEFAULT_EMDAT_XLSX,
                        help="Path to the EM-DAT xlsx (see README).")
    parser.add_argument('--path-save', default=DEFAULT_PATH_SAVE,
                        help='Path passed to functions_Yann.func_load_event.')
    parser.add_argument('--anom-nc', default=DEFAULT_ANOM_NC,
                        help='Standardized-anomaly NetCDF (peak-anomaly date).')
    parser.add_argument(
        '--reference-dir', type=Path, default=None,
        help='Single-dataset floor run only: earlier run directory whose '
             'warm-season validation CSV is on disk. Not needed when both '
             'datasets are given in --dataset.',
    )
    parser.add_argument(
        '--resume', action='store_true',
        help='Resume from existing validation CSVs.',
    )
    args = parser.parse_args()

    datasets = [args.dataset] if isinstance(args.dataset, str) else args.dataset
    if args.input_dir is not None:
        datasets = [parse_input_dir(Path(args.input_dir))[0]]
        args.percentile = parse_input_dir(Path(args.input_dir))[1]
    if len(set(datasets)) != len(datasets):
        raise ValueError(f'Duplicate datasets: {datasets}')

    emdat_path = args.emdat_xlsx
    print(f'Loading EM-DAT from {emdat_path}...')
    emdat = pd.read_excel(emdat_path)
    print(f'  {len(emdat):,} events')
    if 'DisNo.' not in emdat.columns:
        raise ValueError(f"Expected 'DisNo.' column; got: {list(emdat.columns)}")

    results = {ds: run_one(args, ds, emdat) for ds in datasets}

    # ── summary ────────────────────────────────────────────────────────────
    print('\n' + '=' * 70)
    print('  EM-DAT DETECTION SUMMARY')
    print('=' * 70)
    print(f'  {"Catalogue":<44} {"Detected":>9} {"Valid":>9} {"Percent":>9}')
    print(f'  {"-" * 72}')
    for ds, r in results.items():
        tag = r['paths']['tag']
        if r['is_floor']:
            print(_row(f'{tag}  floor, no min-dur filter', *r['all_year'][1:]))
            print(_row(f'{tag}  floor + min-dur (analysis)', *r['warm_season'][1:]))
        else:
            print(_row(f'{tag}  all seasons (no filter)', *r['all_year'][1:]))
            print(_row(f'{tag}  warm season (3 months)', *r['warm_season'][1:]))
    print('=' * 70)

    # original-run internal all-year vs warm-season overlap (as before)
    for ds, r in results.items():
        am = r['all_year'][0].set_index('DisNo.')['detected']
        wm = r['warm_season'][0].set_index('DisNo.')['detected']
        ids = am.index.intersection(wm.index)
        both = int(((am.loc[ids] == True) & (wm.loc[ids] == True)).sum())
        a_only = int(((am.loc[ids] == True) & (wm.loc[ids] != True)).sum())
        w_only = int(((am.loc[ids] != True) & (wm.loc[ids] == True)).sum())
        print(f'  [{r["paths"]["tag"]}] BOTH {both:,} | all-year only '
              f'{a_only:,} | warm-season only {w_only:,}')

    # ── cross-run comparison: each floor run vs each non-floor run ─────────
    floors = [r for r in results.values() if r['is_floor']]
    origs = [r for r in results.values() if not r['is_floor']]
    for fr in floors:
        ftag = fr['paths']['tag']
        fdf = fr['warm_season'][0]   # floor analysis catalogue (min-dur filtered)
        if origs:
            for orr in origs:
                otag = orr['paths']['tag']
                for cat, label in (('warm_season', 'warm-season rule'),
                                   ('all_year', 'all seasons, no season rule')):
                    suffix = 'warm_season' if cat == 'warm_season' else 'all_year'
                    out_csv = (fr['paths']['input_dir'] /
                               f'emdat_validation_{ftag}_vs_{otag}_{suffix}.csv')
                    compare_dfs(fdf, ftag, orr[cat][0], otag, label, out_csv)
        elif args.reference_dir is not None:
            compare_with_reference(fdf, ftag, args.reference_dir,
                                   fr['paths']['input_dir'])


if __name__ == "__main__":
    main()
