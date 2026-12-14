"""
config.py
─────────
Every file-system path used by the AutoHeat code, in one place.

Each path is taken, in this order of precedence, from
  1. the environment variable named in the ``_env(...)`` call, e.g.
         export AUTOHEAT_OUTPUT_DIR=/scratch/me/autoheat_output
  2. ``src/config_local.py``, if it exists (not part of the repository; copy
     ``src/config_local.example.py`` and set the paths of your machine there)
  3. the default below. Input data default to folders under ``data/external/``,
     outputs to ``output/``.

Shell scripts read the same values via

    eval "$(python src/config.py --shell)"

which prints ``export NAME=value`` lines for every upper-case setting below.
"""
import os
import runpy
from pathlib import Path

_LOCAL_FILE = Path(__file__).with_name("config_local.py")
_LOCAL = runpy.run_path(str(_LOCAL_FILE)) if _LOCAL_FILE.exists() else {}


def _env(name, default):
    """Environment variable > config_local.py > default."""
    return os.environ.get(name, str(_LOCAL.get(name, default)))


REPO_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_DIR / "src"
REPO_DATA_DIR = REPO_DIR / "data"
_EXT = REPO_DATA_DIR / "external"           # default location of the input data

# ══════════════════════════════════════════════════════════════════════════
# INPUT DATA (not part of the repository)
# ══════════════════════════════════════════════════════════════════════════

# ERA5 daily-mean 2 m temperature, 0.25 deg, one file per year
#   era5_deterministic_recent.t2m.025deg.1h.<YEAR>.tmean1d.nc
ERA5_DAILY_DIR = _env(
    "AUTOHEAT_ERA5_DAILY_DIR",
    f"{_EXT}/era5/daily_t2m_mean")
# ERA5 monthly-mean 2 m temperature, 0.25 deg (for the ERA5 GMST series)
ERA5_MONTHLY_DIR = _env(
    "AUTOHEAT_ERA5_MONTHLY_DIR",
    f"{_EXT}/era5/monthly_t2m")
# ERA5 daily-maximum 2 m temperature (only for the heat-indicator comparison, compute_indices.py)
ERA5_TMAX_DIR = _env(
    "AUTOHEAT_ERA5_TMAX_DIR",
    f"{_EXT}/era5/daily_t2m_max")

# Folder for derived ERA5 files (preprocessing/ writes here)
ERA5_DERIVED_DIR = _env("AUTOHEAT_ERA5_DERIVED_DIR", f"{_EXT}/era5/derived")
# ERA5 land mask, 0.25 deg, with a 150 km buffer around the coast
ERA5_LANDMASK_150KM = _env(
    "AUTOHEAT_ERA5_LANDMASK_150KM",
    f"{ERA5_DERIVED_DIR}/era5_deterministic_recent.landmask_150km_buffer.025deg.nc")
# ERA5 land-sea mask, 0.25 deg (heat-indicator comparison only)
ERA5_LANDMASK = _env(
    "AUTOHEAT_ERA5_LANDMASK", f"{ERA5_DERIVED_DIR}/era5_deterministic_recent.landmask.025deg.nc")
# ERA5 GMST anomaly w.r.t. 1850-1900 (preprocessing/gmst_ts.sh)
ERA5_GMST_FILE = _env("AUTOHEAT_ERA5_GMST_FILE", f"{ERA5_DERIVED_DIR}/era5_gmst_anom_1850-1900_ipcc.yearly.nc")

# Daily anomalies, climatology and percentile exceedances, reference period 1980-2025
# (preprocessing/calc_exceedances.sh and src/make_floored_exceedance.py write here)
ERA5_EXC_DIR = _env("AUTOHEAT_ERA5_EXC_DIR", f"{ERA5_DERIVED_DIR}/t2m/exceedances/ref_1980_2025")

# CMIP6 daily tas, CMIP6-ng archive (Brunner et al. 2020), 2.5 deg regular grid
#   tas_day_<MODEL>_<experiment>_<member>_g025.nc
CMIP6NG_DIR = _env("AUTOHEAT_CMIP6NG_DIR", f"{_EXT}/cmip6-ng/tas/day/g025")

# GHS-POP population, regridded to 1 deg (and 0.25 deg)
POP_DIR_1DEG = _env("AUTOHEAT_POP_DIR_1DEG", f"{_EXT}/ghs-pop/regridded_1deg")
POP_DIR_025DEG = _env("AUTOHEAT_POP_DIR_025DEG", f"{_EXT}/ghs-pop/regridded_025deg")

# EM-DAT heatwave list (download from https://www.emdat.be, see README)
EMDAT_XLSX = _env("AUTOHEAT_EMDAT_XLSX", REPO_DATA_DIR / "external" / "emdat_heatwaves_2000_2025.xlsx")
# EM-DAT event geometries + time windows as prepared by Y. Quilcaille (read by functions_Yann.py)
EMDAT_GEOMETRY_DIR = _env("AUTOHEAT_EMDAT_GEOMETRY_DIR", f"{_EXT}/emdat_geometries")
# Supplementary table of Quilcaille et al. (see README)
QUILCAILLE_TABLE = _env("AUTOHEAT_QUILCAILLE_TABLE", REPO_DATA_DIR / "external" / "Quilcaille_suppl_table.xlsx")

# ClimWIP predictors (performance + independence) used by model_weighting/main.py
CLIMWIP_PREDICTOR_DIR = _env("AUTOHEAT_CLIMWIP_PREDICTOR_DIR", f"{_EXT}/climwip_predictors")
# perf_ind_metric_<region>.nc written by model_weighting/main.py (shipped in data/model_weighting)
PERF_IND_DIR = _env("AUTOHEAT_PERF_IND_DIR", REPO_DATA_DIR / "model_weighting")

# ══════════════════════════════════════════════════════════════════════════
# OUTPUT (everything the pipeline writes; the notebook reads from here)
# ══════════════════════════════════════════════════════════════════════════
OUTPUT_DIR = _env("AUTOHEAT_OUTPUT_DIR", REPO_DIR / "output")

# Event detection: run tag of the paper catalogue
DATASET = "era5_lr_floor90"            # ERA5 1 deg, absolute floor = P90 of all-days daily-mean T
PERCENTILE = "p95"                     # calendar-day percentile
KERNEL = "333"                         # majority-filter kernel (time, lat, lon) = (3, 3, 3)
TAG = f"{DATASET}_{PERCENTILE}"        # file prefix, era5_lr_floor90_p95

LABEL_BASE = _env("AUTOHEAT_LABEL_BASE", f"{OUTPUT_DIR}/label_events/era5/lr")
EVENT_DIR = f"{LABEL_BASE}/{TAG}_{KERNEL}"                # event catalogue of the paper

# Attribution
ATTR_BASE = f"{OUTPUT_DIR}/temporal_pooling_model_nonstationary"
ATTR_DIR = _env("AUTOHEAT_ATTR_DIR", f"{ATTR_BASE}/era5/all_regions/multi_dist_floor90_final")
GOF_LOOKUP_DIR = f"{ATTR_DIR}/gof_lookup_tables"
MODEL_GMST_CACHE_DIR = f"{ATTR_BASE}/model_gmst_cache"
PICONTROL_CSV = f"{ATTR_BASE}/picontrol_baselines.csv"   # preprocessing/precompute_picontrol_baselines.sh
WEIGHTS_PARQUET = _env("AUTOHEAT_WEIGHTS_PARQUET", f"{ATTR_DIR}/weights_all_regions.parquet")

# Sensitivity study, heat-indicator comparison, figures, logs
SENS_DIR = _env("AUTOHEAT_SENS_DIR", f"{OUTPUT_DIR}/sensitivity")
HEAT_INDICATOR_DIR = _env("AUTOHEAT_HEAT_INDICATOR_DIR", f"{OUTPUT_DIR}/heat_indicators")
FIG_DIR = _env("AUTOHEAT_FIG_DIR", f"{OUTPUT_DIR}/paper_figures")
LOG_DIR = _env("AUTOHEAT_LOG_DIR", f"{OUTPUT_DIR}/pipeline_run_logs")


# ══════════════════════════════════════════════════════════════════════════
# PRECOMPUTED INTERMEDIATE FILES (shipped in data/precomputed, used by the notebook)
# ══════════════════════════════════════════════════════════════════════════
# The notebook can run without the pipeline: for every group of files below it
# uses the pipeline output above if it exists, otherwise the precomputed copy
# (written by src/build_precomputed.py). AUTOHEAT_DATA_SOURCE overrides this:
#   auto         (default) pipeline output where present, else precomputed
#   pipeline     always the pipeline output
#   precomputed  always the precomputed files
PRECOMPUTED_DIR = _env("AUTOHEAT_PRECOMPUTED_DIR", REPO_DATA_DIR / "precomputed")
DATA_SOURCE = _env("AUTOHEAT_DATA_SOURCE", "auto")


def notebook_sources(source=None, verbose=True):
    """Paths the notebook reads, each group from the pipeline output or from PRECOMPUTED_DIR.

    Returns a dict of Paths (plus "ORIGIN": {group: "pipeline" | "precomputed"}).
    FIG1_ANOM_NC, HI_REGIONAL_NC and EMDAT_COUNTS_CSV exist only in the precomputed
    data (reduced versions of large or non-redistributable inputs) and are None when
    the pipeline output is used; EMDAT_XLSX is None when the precomputed data are used.
    """
    source = (source or DATA_SOURCE).lower()
    if source not in ("auto", "pipeline", "precomputed"):
        raise ValueError(f"AUTOHEAT_DATA_SOURCE must be auto, pipeline or precomputed, not {source!r}")
    pre = Path(PRECOMPUTED_DIR)

    # group: (pipeline paths, precomputed paths, file whose existence marks a usable pipeline output)
    groups = {
        "events": (dict(EVENT_DIR=EVENT_DIR),
                   dict(EVENT_DIR=pre / "label_events"),
                   f"{EVENT_DIR}/{TAG}_floodfill_hw_characteristics_warm_season_with_pop.parquet"),
        "attribution": (dict(ATTR_DIR=ATTR_DIR, PICONTROL_CSV=PICONTROL_CSV, WEIGHTS_PARQUET=WEIGHTS_PARQUET),
                        dict(ATTR_DIR=pre / "attribution",
                             PICONTROL_CSV=pre / "attribution" / "picontrol_baselines.csv",
                             WEIGHTS_PARQUET=pre / "attribution" / "weights_all_regions.parquet"),
                        f"{ATTR_DIR}/final_attribution_estimates.parquet"),
        "sensitivity": (dict(SENS_DIR=SENS_DIR),
                        dict(SENS_DIR=pre / "sensitivity"),
                        f"{SENS_DIR}/detection_summaries/f90_p95_333__floodfill.nc"),
        "heat_indicators": (dict(HEAT_INDICATOR_DIR=HEAT_INDICATOR_DIR, HI_REGIONAL_NC=None),
                            dict(HEAT_INDICATOR_DIR=pre / "heat_indicators",
                                 HI_REGIONAL_NC=pre / "heat_indicators" / "indices_era5_1980-2025_regional_means.nc"),
                            f"{HEAT_INDICATOR_DIR}/indices_era5_1980-2025.nc"),
        "era5": (dict(ERA5_EXC_DIR=ERA5_EXC_DIR, ERA5_GMST_FILE=ERA5_GMST_FILE, FIG1_ANOM_NC=None),
                 dict(ERA5_EXC_DIR=pre / "era5", ERA5_GMST_FILE=pre / "era5" / Path(ERA5_GMST_FILE).name,
                      FIG1_ANOM_NC=pre / "era5" / "fig1_event_anomaly.nc"),
                 f"{ERA5_EXC_DIR}/t2m_daily_ano_1deg_1980_2025_ref_1980_2025.nc"),
        "population": (dict(POP_DIR_1DEG=POP_DIR_1DEG),
                       dict(POP_DIR_1DEG=pre / "population"),
                       f"{POP_DIR_1DEG}/pop_2025_1deg.nc"),
        "emdat": (dict(EMDAT_XLSX=EMDAT_XLSX, EMDAT_COUNTS_CSV=None,
                       EMDAT_PROPS_CSV=f"{OUTPUT_DIR}/emdat_event_properties.csv"),
                  dict(EMDAT_XLSX=None, EMDAT_COUNTS_CSV=pre / "emdat" / "emdat_heatwave_counts_per_country.csv",
                       EMDAT_PROPS_CSV=pre / "emdat" / "emdat_event_properties.csv"),
                  str(EMDAT_XLSX)),
    }
    out, origin = {}, {}
    for g, (pipe, prec, marker) in groups.items():
        use_pipe = source == "pipeline" or (source == "auto" and Path(marker).exists())
        origin[g] = "pipeline" if use_pipe else "precomputed"
        out.update(pipe if use_pipe else prec)
    out = {k: (None if v is None else Path(v)) for k, v in out.items()}
    out["ORIGIN"] = origin

    if verbose:
        print(f"Data source (AUTOHEAT_DATA_SOURCE={source}):")
        for g, o in origin.items():
            print(f"  {g:16s} {o}")
        if origin["events"] != origin["attribution"]:
            print("  WARNING: event catalogue and attribution come from different sources; their event labels "
                  "only match if both are from the same run. Set AUTOHEAT_DATA_SOURCE to use one source.")
        if "precomputed" in origin.values() and not pre.exists():
            print(f"  WARNING: {pre} does not exist (see data/precomputed/README.md)")
    return out


def _shell_exports():
    import shlex
    for k, v in sorted(globals().items()):
        if k.isupper() and isinstance(v, (str, Path)):
            yield f"export {k}={shlex.quote(str(v))}"


if __name__ == "__main__":
    import sys
    if "--shell" in sys.argv:
        print("\n".join(_shell_exports()))
    else:
        for k, v in sorted(globals().items()):
            if k.isupper() and isinstance(v, (str, Path)):
                print(f"{k:24s} {v}")
