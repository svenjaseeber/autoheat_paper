# AutoHeat: automated detection and attribution of heatwaves

Code and data for *Anthropogenic climate change made more than 90% of heatwaves in the last decade more likely*

*Svenja Seeber, Dominik L. Schumacher, Yann Quilcaille, Sonie I. Seneviratne, submitted to Nature Climate Change*  
Archived version: *[Zenodo DOI — to be added]*

The code detects heatwaves in ERA5 (1980–2025) as connected space–time objects,
characterises them (duration, area, heat volume, population exposure), validates
the detection against EM-DAT, and attributes every event to climate change with
non-stationary extreme-value fits in ERA5 and up to 33 CMIP6 models, combined with
ClimWIP model weights. `notebooks/paper_figures.ipynb` produces all figures and
the numbers quoted in the paper.

## Generate figures from the precomputed data

The entire pipeline that detects and attributes more than 8,000 heatwaves will likely run
for some days. As a shortcut, we provide intermediate files of the paper in `data/precomputed/`, so
the figures can be reproduced without running the pipeline:

```bash
conda env create -f environment.yml && conda activate autoheat
jupyter lab notebooks/paper_figures.ipynb      # Run All
```

If you want to recreate the figures from these precomputed files, just create the environment and run the notebook 
paper_figures.ipynb with the commads above. 
The notebook will check whether the necessary files have been computed locally and, if not, fall back to the precomputed 
files. Some cells need files that we cannot easily distribute here but that are publicly available
(see `data/precomputed/README.md`)

## Workflow

```
preprocessing/                   ERA5 anomalies + P90/P95 exceedances, ERA5 GMST, CMIP6 piControl baselines
        │
run_pipeline.sh
   0  make_floored_exceedance.py           P95 exceedance AND T > P90 of all days
   1  label_events_floor.py                majority filter, labelling, flood fill, event characteristics
   2  population_exposure_ref_1980_2025.py population exposure (GHS-POP)
   3  run_subset_monitored.py              → temporal_pooling_scalable.py (+ temporal_pooling_model_nonstationary.py):
                                           event series in ERA5 and CMIP6, non-stationary fits, per AR6 region
      validate_emdat_floor.py              EM-DAT validation
   4  build_gof_lookup_tables.py           critical values of the goodness-of-fit tests
   5  bootstrap_permodel_ci.py             bootstrap confidence intervals, ERA5 and per model
        │
model_weighting/main.py  (optional)      ClimWIP performance/independence metrics → data/model_weighting
        │
run_final_estimates.sh
   6  model_weighting_gof.py               ClimWIP weights per AR6 region
   7  compute_final_attribution_estimates.py   weighted multi-model estimates per event
        │
src/sensitivity_scenarios.py             sensitivity of the detection (supplement)
src/emdat_event_properties.py            EM-DAT event area/anomaly (comparison with Quilcaille et al.)
src/compute_indices.py                   TXx / TX90p indices (comparison of heat indicators, supplement)
        │
notebooks/paper_figures.ipynb            all figures and numbers
```

## Repo structure

```
README.md
LICENSE, CITATION.cff, .zenodo.json
environment.yml               conda environment
run_pipeline.sh               steps 0-5 (detection -> per-model bootstrap)
run_final_estimates.sh        steps 6-7 (model weights -> final estimates)
src/
  config.py                   ALL paths (inputs and outputs); read by every script and the notebook
  config_local.example.py     template for machine-specific paths (copy to config_local.py)
  make_floored_exceedance.py  absolute-floor exceedance file
  label_events_floor.py       heatwave detection and characterisation
  population_exposure_ref_1980_2025.py
  run_subset_monitored.py     runs temporal_pooling_scalable.py per AR6 region (parallel, monitored)
  temporal_pooling_scalable.py            attribution driver (all models, multi-distribution fits)
  temporal_pooling_model_nonstationary.py attribution building blocks (event extraction, GMST, CMIP6 handling)
  season_window_helpers.py    year-boundary-safe seasonal windows
  shape_priors.py             soft priors on the shape parameters (shared by all fitting scripts)
  build_gof_lookup_tables.py
  bootstrap_permodel_ci.py
  model_weighting_gof.py      ClimWIP weights (Brunner et al. 2020)
  compute_final_attribution_estimates.py
  validate_emdat_floor.py     EM-DAT validation
  functions_Yann.py           EM-DAT geometry loading (Y. Quilcaille)
  sensitivity_scenarios.py    sensitivity study: scenario list + orchestration
  label_scenario.py, emdat_scenario.py, summarize_scenario.py, sensitivity_helpers.py
  supp_fig_model_weights.py   model-weighting figure helpers
  emdat_event_properties.py   EM-DAT event properties for the Quilcaille comparison
  compute_indices.py          TXx / TX90p / days above TX90 per grid cell
  build_precomputed.py        fills data/precomputed from a finished pipeline run (authors only)
preprocessing/
  calc_exceedances.sh         ERA5 daily anomalies, climatology, P90/P95 exceedances (cdo)
  gmst_ts.sh                  ERA5 GMST anomaly w.r.t. 1850-1900 (cdo, nco)
  precompute_picontrol_baselines.sh   CMIP6 piControl global-mean tas per model (cdo)
model_weighting/
  main.py, run_all_regions.sh, svenja_weighting/   ClimWIP performance + independence metrics
data/
  model_weighting/perf_ind_metric_<region>.nc      metrics for the 44 AR6 land regions (output of model_weighting/)
  model_weighting/weights_all_regions.parquet      ClimWIP weights used in the paper (output of step 6)
  external/                                        EM-DAT and Quilcaille tables (not included, see data/external/README.md)
  precomputed/                                     intermediate files of the paper run, read by the notebook
                                                   when no pipeline output exists (see data/precomputed/README.md)
notebooks/
  paper_figures.ipynb
```

## Installation

```bash
conda env create -f environment.yml
conda activate autoheat
```

`preprocessing/` also needs [CDO](https://code.mpimet.mpg.de/projects/cdo) and [NCO](https://nco.sourceforge.net/)
(included in the environment).

## Input data

None of the input data are part of this repository (only the reduced intermediate
files in `data/precomputed/`, which are enough for the notebook). By default, `src/config.py`
expects them in folders under `data/external/`; set your own locations as described under
[Configuration](#configuration).

| Data | Used by | Setting in `config.py` |
|---|---|---|
| ERA5 daily-mean 2 m temperature, 0.25°, 1980–2025 (Hersbach et al. 2020) | `preprocessing/calc_exceedances.sh` | `ERA5_DAILY_DIR` |
| ERA5 monthly-mean 2 m temperature, 0.25°, 1950–2025 | `preprocessing/gmst_ts.sh` | `ERA5_MONTHLY_DIR` |
| ERA5 land mask with a 150 km coastal buffer, 0.25° | `preprocessing/calc_exceedances.sh` | `ERA5_LANDMASK_150KM` |
| CMIP6 daily `tas`, historical + SSP3-7.0 + piControl, regridded to 2.5° (CMIP6-ng, Brunner et al. 2020) | attribution | `CMIP6NG_DIR` |
| GHS-POP population grids 1980–2025 (5-year steps), regridded to 1° | step 2 | `POP_DIR_1DEG` |
| EM-DAT heatwave records 2000–2025 | step 3c, notebook | `EMDAT_XLSX` (see `data/external/README.md`) |
| EM-DAT event geometries and time windows (prepared by Y. Quilcaille) | step 3c, `emdat_event_properties.py` | `EMDAT_GEOMETRY_DIR` |
| ClimWIP predictors (performance and independence fields per model) | `model_weighting/main.py` | `CLIMWIP_PREDICTOR_DIR` |
| Supplementary table of Quilcaille et al. | notebook | `QUILCAILLE_TABLE` |
| ERA5 daily-maximum 2 m temperature, 0.25° | `compute_indices.py` | `ERA5_TMAX_DIR` |

Intermediate inputs produced by `preprocessing/` go to `ERA5_EXC_DIR`,
`ERA5_GMST_FILE` and `PICONTROL_CSV`.

## Configuration

Every path is defined once, in `src/config.py`. To use your own locations, either copy
`src/config_local.example.py` to `src/config_local.py` (not tracked by git) and set the paths
there, or export the environment variables named in `config.py`, which take precedence, e.g.

```bash
export AUTOHEAT_OUTPUT_DIR=/scratch/me/autoheat_output   # everything the pipeline writes
export AUTOHEAT_ERA5_EXC_DIR=/data/era5/exceedances       # preprocessed ERA5 files
export AUTOHEAT_CMIP6NG_DIR=/data/cmip6-ng/tas/day/g025
```

`python src/config.py` prints all resolved paths. The shell scripts read the same
values (`eval "$(python src/config.py --shell)"`). The run settings of the paper
(models, number of bootstrap samples, workers) are at the top of `run_pipeline.sh`.

## Running

All commands are run from the repository root.

```bash
# 0. preprocessing (once)
bash preprocessing/calc_exceedances.sh
bash preprocessing/gmst_ts.sh
bash preprocessing/precompute_picontrol_baselines.sh

# 1. ClimWIP metrics (optional: the results are included in data/model_weighting;
#    delete those files to recompute them)
bash model_weighting/run_all_regions.sh

# 2. detection, attribution, bootstrap (attention, can take several days!)
bash run_pipeline.sh

# 3. model weights and final estimates
bash run_final_estimates.sh

# 4. sensitivity of the detection (supplementary figure)
python src/sensitivity_scenarios.py list
python src/sensitivity_scenarios.py run --group analysis

# 5. inputs of two comparisons in the notebook
source <(python src/config.py --shell)
python src/emdat_event_properties.py \
    --validation-csv "$EVENT_DIR/emdat_validation_${TAG}_floodfill_warm_season.csv" \
    --out "$OUTPUT_DIR/emdat_event_properties.csv"
python src/compute_indices.py --source era5 --start 1980 --end 2025 --workers 4

# 6. figures
jupyter lab notebooks/paper_figures.ipynb

# 7. optional: to refresh the precomputed files shipped with the repository
python src/build_precomputed.py
```


## Main outputs (under `OUTPUT_DIR`)

| File | Content |
|---|---|
| `label_events/era5/lr/era5_lr_floor90_p95_333/era5_lr_floor90_p95_floodfill_labeled.nc` | labelled heatwave footprints (flood fill), daily, 1° |
| `.../era5_lr_floor90_p95_floodfill_hw_characteristics.parquet` | all detected events |
| `.../era5_lr_floor90_p95_floodfill_hw_characteristics_warm_season.parquet` | analysis catalogue (events ≥ 3 days)¹ |
| `.../*_with_pop.parquet` | catalogues with population exposure |
| `.../emdat_validation_era5_lr_floor90_p95_floodfill_*.csv` | EM-DAT validation, one row per EM-DAT event |
| `temporal_pooling_model_nonstationary/era5/all_regions/multi_dist_floor90_final/temporal_pooling_era5_results.parquet` | ERA5 event values, fits and series per event |
| `.../temporal_pooling_era5_results_permodel.parquet` | the same per CMIP6 model |
| `.../bootstrap_ci_era5_hv.parquet`, `.../bootstrap_ci_hv.parquet` | bootstrap results, ERA5 and per model |
| `.../weights_all_regions.parquet` | ClimWIP weights |
| `.../final_attribution_estimates.parquet` | final probability ratios, intensity changes, return periods per event |
| `.../final_attribution_estimates_excl_failed.parquet` | the same, without sources that fail the fit checks |
| `paper_figures/` | figures of the notebook |

¹ The name `warm_season` is a bit misleading. It actually contains only the events with a minimum duration of at least 3 days

## Notes

- **Compute time.** Steps 3 and 5 of `run_pipeline.sh` can take several days to run (attribution for 46 regions × 33 models; 1000 bootstrap samples per event and dataset).
- **Antarctica.** Events whose dominant continent is Antarctica or whose centroid lies
  south of 60°S are excluded in the analysis (notebook).
- **CMIP6 members.** One member per model: `r1i1p1f1`, or `r1i1p1f2` where the
  former does not exist.

## Credits

- ClimWIP model weighting: Brunner et al. (2020), *Earth Syst. Dynam.*, doi:10.5194/esd-11-995-2020.
  
  `model_weighting_gof.py::calculate_weights_data` follows ESMValTool's ClimWIP implementation.
- `src/functions_Yann.py` and the EM-DAT event geometries: Yann Quilcaille.

## Data sources and licences of the shipped data

The files in `data/precomputed/` and `data/model_weighting/` are derived from

- ERA5 (Hersbach et al. 2020), Copernicus Climate Change Service, Copernicus licence;
- CMIP6 model output (CMIP6-ng, Brunner et al. 2020), under the licences of the modelling centres (mostly CC BY 4.0);
- GHS-POP R2023A, European Commission Joint Research Centre, CC BY 4.0;
- EM-DAT, CRED / UCLouvain: only derived quantities (number of heatwaves per country, event area and
  temperature anomaly per EM-DAT event number). The EM-DAT records themselves are not redistributed.

Please cite these sources when you use the data.

## Funding

This research was supported by the NCCR CLIM+, funded by the Swiss National Science Foundation
(grant no. 51AU-0_229306). The project has also received funding from the European Union's
Horizon 2020 and Horizon Europe research and innovation programmes under grant agreements
101137682 (AI4PEX project), 101081369 (SPARCCLE project) and 101003469 (XAIDA project).

## Citation

If you use this code or data, please cite the paper and the archived version of this repository
(see `CITATION.cff`).

## License

Code: BSD 3-Clause License (see `LICENSE`). Data in `data/`: CC BY 4.0, subject to the
licences of the underlying sources listed above.
