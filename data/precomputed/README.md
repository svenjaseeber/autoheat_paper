# Precomputed intermediate files

These files let `notebooks/paper_figures.ipynb` reproduce the figures and numbers
of the paper without running the full calculations and without the raw ERA5, CMIP6 and
EM-DAT data. They are the output of the paper run, written by
`src/build_precomputed.py`; `MANIFEST.csv` lists size and SHA-256 of every file.

## How the notebook chooses its input

For each group below, the notebook reads your own pipeline output (the paths in
`src/config.py`) if it exists, and otherwise the files in this folder. The first
code cell prints which source each group comes from. To force one source, set
`AUTOHEAT_DATA_SOURCE` before starting Jupyter:

```bash
export AUTOHEAT_DATA_SOURCE=precomputed   # always these files
export AUTOHEAT_DATA_SOURCE=pipeline      # always your own output
export AUTOHEAT_DATA_SOURCE=auto          # default
```

Figures are always written to `config.FIG_DIR` (`output/paper_figures`); this folder is never modified.

## Content

| Folder | Group | Content | Written by |
|---|---|---|---|
| `label_events/` | events | event catalogue: labelled cubes (majority filter, flood fill), event characteristics, population exposure, EM-DAT validation | `label_events_floor.py`, `population_exposure_ref_1980_2025.py`, `validate_emdat_floor.py` |
| `attribution/` | attribution | ERA5 fits, per-model fits, final multi-model estimates, ClimWIP weights, piControl baselines, bootstrap summaries | `temporal_pooling_scalable.py`, `bootstrap_permodel_ci.py`, `model_weighting_gof.py`, `compute_final_attribution_estimates.py` |
| `sensitivity/` | sensitivity | detection summaries of the sensitivity scenarios | `sensitivity_scenarios.py` |
| `heat_indicators/` | heat_indicators | TXx / TX90 / days above TX90 per AR6 land region | `compute_indices.py` (reduced) |
| `era5/` | era5 | P95 + floor-P90 exceedances (1 deg), ERA5 GMST anomaly, temperature anomaly of the Figure 1 event | `preprocessing/`, `make_floored_exceedance.py` (anomaly reduced) |
| `population/` | population | GHS-POP regridded to 1 deg, 1980–2025 every 5 years | see README |
| `emdat/` | emdat | number of EM-DAT heatwaves per country; EM-DAT event area and anomaly | `build_precomputed.py`, `emdat_event_properties.py` |

### Reduced files

Some files are too large to share, or may not be redistributed. They are replaced
by reduced versions that contain only what the notebook uses:

* `attribution/bootstrap_ci_era5_hv.parquet`: without the per-replicate arrays
  (`*_boot_full`). The summary percentiles and PIT arrays are kept.
* `attribution/bootstrap_ci_hv.parquet` (per CMIP6 model; 7 GB in full): only
  label, model, metric, distribution, `n_boot_valid`, the log10 PR percentiles, and
  `chain_ok`. `chain_ok` is true when the bootstrap chain of log10 PR has at least one finite value.
* `heat_indicators/indices_era5_1980-2025_regional_means.nc`: cos(lat)-weighted
  means per AR6 land region of the 0.25 deg index file.
* `era5/fig1_event_anomaly.nc`: daily anomaly minus its day-of-year climatology,
  on the days of the Figure 1 event only. The full field is 4 GB.
* `emdat/emdat_heatwave_counts_per_country.csv`: number of EM-DAT heatwaves per
  country, replacing the EM-DAT spreadsheet. EM-DAT's terms of use do not allow
  redistribution of the spreadsheet, but it can be downloaded free of charge for
  non-commercial use after registration (see `data/external/README.md`).

### Not included

With only the precomputed data, the following notebook cells are skipped and print a message:

* **CMIP6 member check**: needs the CMIP6-ng archive.
* **Comparison with Quilcaille et al.**: needs their supplementary table, which can be downloaded
  from <https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-025-09450-9/MediaObjects/41586_2025_9450_MOESM1_ESM.xlsx>
  (see `data/external/README.md`).
* **ClimaMeter maps and ranking**: need the raw 0.25 deg ERA5 fields, which are too large to share here but
  can be downloaded from the Copernicus Climate Data Store (<https://cds.climate.copernicus.eu>, dataset
  *ERA5 hourly data on single levels*, 2 m temperature).

## Rebuilding

After a full pipeline run (`run_pipeline.sh`, `run_final_estimates.sh`):

```bash
python src/build_precomputed.py            # source folders default to the paths in src/config.py
```
