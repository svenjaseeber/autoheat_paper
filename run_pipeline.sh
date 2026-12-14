#!/usr/bin/env bash
#
# run_pipeline.sh
# ───────────────
# Heatwave detection and attribution for the paper: from the ERA5 exceedance
# files (preprocessing/) to the per-model bootstrap results. The final
# multi-model estimates are computed afterwards with run_final_estimates.sh.
#
# Event definition (paper): ERA5 1 deg, daily-mean T above its calendar-day P95
# AND above the P90 of all days at that cell (absolute floor), majority filter
# 3x3x3, flood-fill restoration 2 cells / 2 days, minimum duration 3 days.
#
# Steps
#   0   make_floored_exceedance.py        P95 exceedance + P90 absolute floor   (skipped if the file exists)
#   1   label_events_floor.py             detection, labelling, event characteristics
#   2   population_exposure_ref_1980_2025.py   population exposure per event
#   3a  run_subset_monitored.py           attribution, AR6 region 0 only (fills the model GMST cache)
#   3b  run_subset_monitored.py           attribution, all 46 land regions (temporal_pooling_scalable.py)
#   3c  validate_emdat_floor.py           EM-DAT validation of the detection
#   4   build_gof_lookup_tables.py        goodness-of-fit critical values
#   5a  bootstrap_permodel_ci.py --era5-only     ERA5 fits + bootstrap
#   5b  bootstrap_permodel_ci.py                 per-model fits + bootstrap (after a --verify-only check)
#
# All paths come from src/config.py (override with AUTOHEAT_* environment
# variables, see README). Several steps reuse output that already exists
# (e.g. labelled NetCDF files, finished regions), so start from an empty
# OUTPUT_DIR for a clean rerun.
#
# The full run takes several days: start it inside tmux/screen or with nohup.
#
# Usage:
#   bash run_pipeline.sh                       # asks before the full per-model bootstrap
#   bash run_pipeline.sh --yes-full-bootstrap  # no question

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="${REPO_DIR}/src"
eval "$(python "${SRC}/config.py" --shell)"

# ══════════════════════════════════════════════════════════════════════════
# SETTINGS (as used for the paper)
# ══════════════════════════════════════════════════════════════════════════

FLOOR_PCT=90                       # absolute floor: P90 of all-days daily-mean T
EXC_FILE="${ERA5_EXC_DIR}/heat_${PERCENTILE}_1980_2025_land_150km_1deg.nc"
ANOM_ABS_FILE="${ERA5_EXC_DIR}/t2m_daily_ano_1deg_1980_2025_ref_1980_2025.nc"
CLIM_FILE="${ERA5_EXC_DIR}/t2m_daily_clim_1deg_1980_2025.nc"
FLOORED_EXC_FILE="${ERA5_EXC_DIR}/heat_${PERCENTILE}_floor${FLOOR_PCT}_1980_2025_land_150km_1deg.nc"
FLOOR_MAP_FILE="${ERA5_EXC_DIR}/t2m_floor_p${FLOOR_PCT}_1deg_1980_2025.nc"

ALL_REGIONS="$(seq -s ' ' 0 45)"   # AR6 land regions (46-57 are ocean)

# CMIP6 models: one member each, r1i1p1f1, else r1i1p1f2
MODELS="ACCESS-CM2 ACCESS-ESM1-5 AWI-CM-1-1-MR BCC-CSM2-MR CAMS-CSM1-0 CESM2 CESM2-WACCM CMCC-CM2-SR5 CMCC-ESM2 CNRM-CM6-1 CNRM-CM6-1-HR CNRM-ESM2-1 CanESM5 EC-Earth3 EC-Earth3-AerChem EC-Earth3-Veg EC-Earth3-Veg-LR FGOALS-g3 GFDL-ESM4 INM-CM4-8 INM-CM5-0 IPSL-CM5A2-INCA IPSL-CM6A-LR KACE-1-0-G MIROC-ES2L MIROC6 MPI-ESM1-2-HR MPI-ESM1-2-LR MRI-ESM2-0 NorESM2-LM NorESM2-MM TaiESM1 UKESM1-0-LL"

BOOTSTRAP_N_BOOT=1000
GOF_N_SIM=2000
WORKERS=16                          # bootstrap / GOF worker processes
GOF_LOOKUP_TABLE="${GOF_LOOKUP_DIR}/gof_lookup_tables.parquet"

# ══════════════════════════════════════════════════════════════════════════

SKIP_CONFIRM_FULL_BOOTSTRAP=false
for arg in "$@"; do
    case "$arg" in
        --yes-full-bootstrap) SKIP_CONFIRM_FULL_BOOTSTRAP=true ;;
        *) echo "Unknown argument: $arg"; exit 1 ;;
    esac
done

mkdir -p "${LOG_DIR}" "${ATTR_DIR}" "${GOF_LOOKUP_DIR}"
cd "${SRC}"

log_step() {
    echo ""
    echo "════════════════════════════════════════════════════════════════"
    echo "  $(date '+%Y-%m-%d %H:%M:%S')  $1"
    echo "════════════════════════════════════════════════════════════════"
}

for f in "${EXC_FILE}" "${ANOM_ABS_FILE}" "${CLIM_FILE}" "${ERA5_GMST_FILE}" "${PICONTROL_CSV}"; do
    [ -f "$f" ] || { echo "Missing input: $f  (see preprocessing/ and README)"; exit 1; }
done

# ── STEP 0 ────────────────────────────────────────────────────────────────
if [ -f "${FLOORED_EXC_FILE}" ]; then
    log_step "STEP 0: floored exceedance file exists -- skipping (${FLOORED_EXC_FILE})"
else
    log_step "STEP 0: make_floored_exceedance.py (P${FLOOR_PCT} floor)"
    python make_floored_exceedance.py \
        --exceedance-file "${EXC_FILE}" \
        --anom-abs-file "${ANOM_ABS_FILE}" \
        --clim-file "${CLIM_FILE}" \
        --var t2m --floor-pct "${FLOOR_PCT}" \
        --out-file "${FLOORED_EXC_FILE}" \
        --out-floor-map "${FLOOR_MAP_FILE}" \
        2>&1 | tee "${LOG_DIR}/0_make_floored_exceedance.log"
fi

# ── STEP 1 ────────────────────────────────────────────────────────────────
log_step "STEP 1: label_events_floor.py ${DATASET} ${PERCENTILE}"
python label_events_floor.py "${DATASET}" "${PERCENTILE}" \
    2>&1 | tee "${LOG_DIR}/1_label_events_floor.log"

# ── STEP 2 ────────────────────────────────────────────────────────────────
log_step "STEP 2: population_exposure_ref_1980_2025.py ${DATASET} ${PERCENTILE}"
python population_exposure_ref_1980_2025.py "${DATASET}" "${PERCENTILE}" \
    2>&1 | tee "${LOG_DIR}/2_population_exposure.log"

# ── STEP 3a: region 0 alone first, so that the model GMST cache is built once ─
log_step "STEP 3a: attribution, region 0 (GMST cache warm-up)"
python run_subset_monitored.py \
    --regions 0 \
    --models ${MODELS} \
    --all-events --gev-workers 2 --max-concurrent 1 \
    --out-dir "${ATTR_DIR}" \
    --script "${SRC}/temporal_pooling_scalable.py" \
    2>&1 | tee "${LOG_DIR}/3a_region0_warmup.log"

# ── STEP 3b ───────────────────────────────────────────────────────────────
log_step "STEP 3b: attribution, all 46 regions"
python run_subset_monitored.py \
    --regions ${ALL_REGIONS} \
    --models ${MODELS} \
    --all-events \
    --gev-workers 2 \
    --max-concurrent 3 \
    --nice 5 \
    --ionice-class 2 \
    --out-dir "${ATTR_DIR}" \
    --script "${SRC}/temporal_pooling_scalable.py" \
    2>&1 | tee "${LOG_DIR}/3b_all_regions.log"

# ── STEP 3c ───────────────────────────────────────────────────────────────
log_step "STEP 3c: validate_emdat_floor.py ${DATASET} ${PERCENTILE}"
python validate_emdat_floor.py \
    --dataset "${DATASET}" --percentile "${PERCENTILE}" --kernel "${KERNEL}" \
    2>&1 | tee "${LOG_DIR}/3c_validate_emdat.log"

# ── STEP 4 ────────────────────────────────────────────────────────────────
log_step "STEP 4: build_gof_lookup_tables.py"
python build_gof_lookup_tables.py --n-sim "${GOF_N_SIM}" --workers "${WORKERS}" \
    --out-dir "${GOF_LOOKUP_DIR}" \
    2>&1 | tee "${LOG_DIR}/4_gof_lookup_tables.log"

# ── STEP 5a ───────────────────────────────────────────────────────────────
log_step "STEP 5a: bootstrap_permodel_ci.py --era5-only"
python bootstrap_permodel_ci.py --era5-only \
    --out-dir "${ATTR_DIR}" \
    --gof-lookup-table "${GOF_LOOKUP_TABLE}" \
    --n-boot "${BOOTSTRAP_N_BOOT}" --workers "${WORKERS}" \
    2>&1 | tee "${LOG_DIR}/5a_bootstrap_era5.log"

# ── STEP 5b ───────────────────────────────────────────────────────────────
log_step "STEP 5b: bootstrap_permodel_ci.py --verify-only (member-index mapping check)"
python bootstrap_permodel_ci.py \
    --out-dir "${ATTR_DIR}" \
    --gof-lookup-table "${GOF_LOOKUP_TABLE}" \
    --n-boot "${BOOTSTRAP_N_BOOT}" \
    --verify-only \
    2>&1 | tee "${LOG_DIR}/5b_bootstrap_permodel_verify.log"

if [ "$SKIP_CONFIRM_FULL_BOOTSTRAP" = false ]; then
    echo ""
    read -p "Check the verification above. Run the FULL per-model bootstrap now? [y/N] " confirm
    if [ "$confirm" != "y" ] && [ "$confirm" != "Y" ]; then
        echo "Stopped. Run the full per-model bootstrap later with:"
        echo "  cd ${SRC} && python bootstrap_permodel_ci.py --out-dir ${ATTR_DIR} --gof-lookup-table ${GOF_LOOKUP_TABLE} --n-boot ${BOOTSTRAP_N_BOOT} --workers ${WORKERS} --nice 5 --ionice-class 2"
        exit 0
    fi
fi

log_step "STEP 5b: bootstrap_permodel_ci.py -- full per-model run"
python bootstrap_permodel_ci.py \
    --out-dir "${ATTR_DIR}" \
    --gof-lookup-table "${GOF_LOOKUP_TABLE}" \
    --n-boot "${BOOTSTRAP_N_BOOT}" --workers "${WORKERS}" \
    --nice 5 --ionice-class 2 \
    2>&1 | tee "${LOG_DIR}/5b_bootstrap_permodel_full.log"

log_step "DONE -- next: bash run_final_estimates.sh"
echo "Events      : ${EVENT_DIR}"
echo "Attribution : ${ATTR_DIR}"
echo "Logs        : ${LOG_DIR}"
