#!/bin/bash
# =============================================================================
# calc_exceedances.sh
#
# Computes p90 and p95 binary exceedance masks for ERA5 t2m at 0.25° and 1°.
# Also outputs absolute and standardised anomaly files for 1980-2025.
# Paths: src/config.py (ERA5_DAILY_DIR -> ERA5_EXC_DIR).
#
# Pipeline:
#   1. Compute daily climatological mean over 1980-2025 (ydaymean)
#   2. Compute anomalies per year (ydaysub)
#   3. Merge anomalies into one file
#   4. Extract climatology period (1980-2025)
#   5. Compute min/max and ydrunpctl thresholds
#   6. Compute binary exceedance masks + apply land mask
#   7. Save absolute anomaly files (0.25° and 1°)
#   8. Compute and save standardised anomaly files (0.25° and 1°)
#
# Usage:
#   bash preprocessing/calc_exceedances.sh
# =============================================================================

set -euo pipefail

# ── paths ─────────────────────────────────────────────────────────────────────
eval "$(python "$(dirname "${BASH_SOURCE[0]}")/../src/config.py" --shell)"
RAW_DIR="${ERA5_DAILY_DIR}"
OUT_DIR="${ERA5_EXC_DIR}"
TMP_DIR="${OUT_DIR}/tmp"
LANDMASK_HR="${ERA5_LANDMASK_150KM}"
mkdir -p "${OUT_DIR}" "${TMP_DIR}"

# ── settings ──────────────────────────────────────────────────────────────────
YEAR_START=1980
YEAR_END=2025
CLIM_START=1980
CLIM_END=2025
WINDOW=15
PERCENTILES="90 95"

echo "=== ERA5 exceedance pipeline ==="
echo "Full period : ${YEAR_START}-${YEAR_END}"
echo "Climatology : ${CLIM_START}-${CLIM_END}"
echo "Window      : ${WINDOW}-day centred"
echo

# ── Step 1: daily climatological mean over the climatology period ────────────
CLIM_MEAN="${TMP_DIR}/t2m_daily_clim_${CLIM_START}_${CLIM_END}.nc"

if [ ! -f "${CLIM_MEAN}" ]; then
    echo "[1/8] Computing daily climatological mean..."
    CLIM_MERGED="${TMP_DIR}/t2m_daily_${CLIM_START}_${CLIM_END}.nc"

    CLIM_FILES=""
    for yr in $(seq ${CLIM_START} ${CLIM_END}); do
        CLIM_FILES="${CLIM_FILES} ${RAW_DIR}/era5_deterministic_recent.t2m.025deg.1h.${yr}.tmean1d.nc"
    done

    cdo -O mergetime ${CLIM_FILES} "${CLIM_MERGED}"
    cdo -O ydaymean "${CLIM_MERGED}" "${CLIM_MEAN}"
    rm -f "${CLIM_MERGED}"
    echo "  -> ${CLIM_MEAN}"
else
    echo "[1/8] Climatological mean already exists, skipping."
fi

# ── Step 1b: regrid climatological mean to 1° ────────────────────────────────
CLIM_MEAN_LR="${OUT_DIR}/t2m_daily_clim_1deg_${CLIM_START}_${CLIM_END}.nc"

if [ ! -f "${CLIM_MEAN_LR}" ]; then
    echo "[1b/8] Regridding climatological mean to 1 deg..."
    cdo -O remapcon,r360x180 "${CLIM_MEAN}" "${CLIM_MEAN_LR}"
    echo "  -> ${CLIM_MEAN_LR}"
else
    echo "[1b/8] Regridded climatological mean already exists, skipping."
fi

# ── Step 2: compute anomalies per year ───────────────────────────────────────
echo "[2/8] Computing annual anomaly files..."

for yr in $(seq ${YEAR_START} ${YEAR_END}); do
    ANO_YR="${TMP_DIR}/t2m_daily_ano_${yr}_ref_${CLIM_START}_${CLIM_END}.nc"
    if [ ! -f "${ANO_YR}" ]; then
        RAW_YR="${RAW_DIR}/era5_deterministic_recent.t2m.025deg.1h.${yr}.tmean1d.nc"
        echo "  anomaly ${yr}..."
        cdo -O ydaysub "${RAW_YR}" "${CLIM_MEAN}" "${ANO_YR}"
    else
        echo "  anomaly ${yr} already exists, skipping."
    fi
done

# ── Step 3: merge all anomalies ──────────────────────────────────────────────
ANOM_FULL="${TMP_DIR}/t2m_daily_ano_${YEAR_START}_${YEAR_END}_ref_${CLIM_START}_${CLIM_END}.nc"

if [ ! -f "${ANOM_FULL}" ]; then
    echo "[3/8] Merging all anomaly files..."
    ANOM_FILES=""
    for yr in $(seq ${YEAR_START} ${YEAR_END}); do
        ANOM_FILES="${ANOM_FILES} ${TMP_DIR}/t2m_daily_ano_${yr}_ref_${CLIM_START}_${CLIM_END}.nc"
    done
    cdo -O mergetime ${ANOM_FILES} "${ANOM_FULL}"
    echo "  -> ${ANOM_FULL}"
    echo -n "  timesteps: "; cdo ntime "${ANOM_FULL}"
else
    echo "[3/8] Merged anomaly file already exists, skipping."
fi

# ── Step 4: extract climatology period from anomalies ────────────────────────
ANOM_CLIM="${TMP_DIR}/t2m_daily_ano_${CLIM_START}_${CLIM_END}.nc"

if [ ! -f "${ANOM_CLIM}" ]; then
    echo "[4/8] Extracting climatology period from anomalies..."
    cdo -O selyear,${CLIM_START}/${CLIM_END} "${ANOM_FULL}" "${ANOM_CLIM}"
    echo "  -> ${ANOM_CLIM}"
    echo -n "  timesteps: "; cdo ntime "${ANOM_CLIM}"
else
    echo "[4/8] Climatology anomaly file already exists, skipping."
fi

# ── Step 5: compute min/max and percentile thresholds at 0.25° ───────────────
ANOM_MIN="${TMP_DIR}/t2m_daily_min_ano_${CLIM_START}_${CLIM_END}.nc"
ANOM_MAX="${TMP_DIR}/t2m_daily_max_ano_${CLIM_START}_${CLIM_END}.nc"

if [ ! -f "${ANOM_MIN}" ]; then
    echo "[5/8] Computing running min..."
    cdo -O ydrunmin,${WINDOW} "${ANOM_CLIM}" "${ANOM_MIN}"
    echo "  -> ${ANOM_MIN}"
else
    echo "[5/8] Running min already exists, skipping."
fi

if [ ! -f "${ANOM_MAX}" ]; then
    echo "[5/8] Computing running max..."
    cdo -O ydrunmax,${WINDOW} "${ANOM_CLIM}" "${ANOM_MAX}"
    echo "  -> ${ANOM_MAX}"
else
    echo "[5/8] Running max already exists, skipping."
fi

for PCT in ${PERCENTILES}; do
    PCT_FILE_HR="${TMP_DIR}/t2m_daily_ano_p${PCT}_${CLIM_START}_${CLIM_END}.nc"
    if [ ! -f "${PCT_FILE_HR}" ]; then
        echo "  [5/8] Computing p${PCT} threshold at 0.25 deg..."
        cdo -O ydrunpctl,${PCT},${WINDOW} \
            "${ANOM_CLIM}" "${ANOM_MIN}" "${ANOM_MAX}" \
            "${PCT_FILE_HR}"
        echo "  -> ${PCT_FILE_HR}"
    else
        echo "  [5/8] p${PCT} threshold at 0.25 deg already exists, skipping."
    fi
done

# ── Step 6: regrid to 1°, compute exceedances at both resolutions ─────────────
echo "[6/8] Computing exceedance masks..."

# regrid anomalies to 1°
ANOM_FULL_LR="${TMP_DIR}/t2m_daily_ano_1deg_${YEAR_START}_${YEAR_END}_ref_${CLIM_START}_${CLIM_END}.nc"
if [ ! -f "${ANOM_FULL_LR}" ]; then
    echo "  Regridding anomalies to 1 deg..."
    cdo -O remapcon,r360x180 "${ANOM_FULL}" "${ANOM_FULL_LR}"
    echo "  -> ${ANOM_FULL_LR}"
else
    echo "  Regridded anomalies already exist, skipping."
fi

# regrid land mask to 1° (nearest neighbour to preserve binary values)
LANDMASK_LR="${TMP_DIR}/landmask_150km_1deg.nc"
if [ ! -f "${LANDMASK_LR}" ]; then
    echo "  Regridding land mask to 1 deg..."
    cdo -O remapnn,r360x180 "${LANDMASK_HR}" "${LANDMASK_LR}"
    echo "  -> ${LANDMASK_LR}"
else
    echo "  Regridded land mask already exists, skipping."
fi

for PCT in ${PERCENTILES}; do

    PCT_FILE_HR="${TMP_DIR}/t2m_daily_ano_p${PCT}_${CLIM_START}_${CLIM_END}.nc"
    PCT_FILE_LR="${TMP_DIR}/t2m_daily_ano_p${PCT}_1deg_${CLIM_START}_${CLIM_END}.nc"

    # regrid threshold to 1°
    if [ ! -f "${PCT_FILE_LR}" ]; then
        echo "  Regridding p${PCT} threshold to 1 deg..."
        cdo -O remapcon,r360x180 "${PCT_FILE_HR}" "${PCT_FILE_LR}"
        echo "  -> ${PCT_FILE_LR}"
    else
        echo "  p${PCT} threshold at 1 deg already exists, skipping."
    fi

    for RES in hr lr; do
        if [ "${RES}" = "hr" ]; then
            ANOM="${ANOM_FULL}"
            PCT_THRESH="${PCT_FILE_HR}"
            LANDMASK="${LANDMASK_HR}"
            TAG="0_25deg"
            LAND_SUFFIX="_land_150km"
        else
            ANOM="${ANOM_FULL_LR}"
            PCT_THRESH="${PCT_FILE_LR}"
            LANDMASK="${LANDMASK_LR}"
            TAG="1deg"
            LAND_SUFFIX="_land_150km"
        fi

        OUT_NOMASK="${OUT_DIR}/heat_p${PCT}_${CLIM_START}_${CLIM_END}_${TAG}.nc"
        OUT_LAND="${OUT_DIR}/heat_p${PCT}_${CLIM_START}_${CLIM_END}${LAND_SUFFIX}_${TAG}.nc"

        # no mask — binary 0/1
        if [ ! -f "${OUT_NOMASK}" ]; then
            echo "  p${PCT} ${TAG} exceedance (no mask)..."
            cdo -O gtc,0 \
                -ydaysub "${ANOM}" "${PCT_THRESH}" \
                "${OUT_NOMASK}"
            echo "  -> ${OUT_NOMASK}"
        else
            echo "  p${PCT} ${TAG} exceedance (no mask) already exists, skipping."
        fi

        # land mask — binary 0/1
        if [ ! -f "${OUT_LAND}" ]; then
            echo "  p${PCT} ${TAG} exceedance (${LAND_SUFFIX} mask)..."
            cdo -O setmisstoc,0 \
                -ifthen "${LANDMASK}" \
                -gtc,0 \
                -ydaysub "${ANOM}" "${PCT_THRESH}" \
                "${OUT_LAND}"
            echo "  -> ${OUT_LAND}"
        else
            echo "  p${PCT} ${TAG} exceedance (${LAND_SUFFIX} mask) already exists, skipping."
        fi

    done  # resolution
done  # percentiles

# ── Step 7: save absolute anomaly files ──────────────────────────────────────
echo "[7/8] Saving absolute anomaly files..."

ANOM_ABS_HR="${OUT_DIR}/t2m_daily_ano_0_25deg_${YEAR_START}_${YEAR_END}_ref_${CLIM_START}_${CLIM_END}.nc"
ANOM_ABS_LR="${OUT_DIR}/t2m_daily_ano_1deg_${YEAR_START}_${YEAR_END}_ref_${CLIM_START}_${CLIM_END}.nc"

if [ ! -f "${ANOM_ABS_HR}" ]; then
    echo "  Copying absolute anomaly (0.25 deg)..."
    cp "${ANOM_FULL}" "${ANOM_ABS_HR}"
    echo "  -> ${ANOM_ABS_HR}"
else
    echo "  Absolute anomaly (0.25 deg) already exists, skipping."
fi

if [ ! -f "${ANOM_ABS_LR}" ]; then
    echo "  Copying absolute anomaly (1 deg)..."
    cp "${ANOM_FULL_LR}" "${ANOM_ABS_LR}"
    echo "  -> ${ANOM_ABS_LR}"
else
    echo "  Absolute anomaly (1 deg) already exists, skipping."
fi

# ── Step 8: compute standardised anomaly files ────────────────────────────────
echo "[8/8] Computing standardised anomaly files..."

CLIM_STD_HR="${TMP_DIR}/t2m_daily_clim_std_${CLIM_START}_${CLIM_END}.nc"
CLIM_STD_LR="${TMP_DIR}/t2m_daily_clim_std_1deg_${CLIM_START}_${CLIM_END}.nc"
ANOM_STD_HR="${OUT_DIR}/t2m_daily_ano_std_0_25deg_${YEAR_START}_${YEAR_END}_ref_${CLIM_START}_${CLIM_END}.nc"
ANOM_STD_LR="${OUT_DIR}/t2m_daily_ano_std_1deg_${YEAR_START}_${YEAR_END}_ref_${CLIM_START}_${CLIM_END}.nc"

if [ ! -f "${CLIM_STD_HR}" ]; then
    echo "  Computing daily climatological std (0.25 deg)..."
    cdo -O ydaystd "${ANOM_CLIM}" "${CLIM_STD_HR}"
    echo "  -> ${CLIM_STD_HR}"
else
    echo "  Daily climatological std (0.25 deg) already exists, skipping."
fi

if [ ! -f "${CLIM_STD_LR}" ]; then
    echo "  Regridding climatological std to 1 deg..."
    cdo -O remapcon,r360x180 "${CLIM_STD_HR}" "${CLIM_STD_LR}"
    echo "  -> ${CLIM_STD_LR}"
else
    echo "  Daily climatological std (1 deg) already exists, skipping."
fi

if [ ! -f "${ANOM_STD_HR}" ]; then
    echo "  Standardising anomalies (0.25 deg)..."
    cdo -O ydaydiv "${ANOM_FULL}" "${CLIM_STD_HR}" "${ANOM_STD_HR}"
    echo "  -> ${ANOM_STD_HR}"
else
    echo "  Standardised anomaly (0.25 deg) already exists, skipping."
fi

if [ ! -f "${ANOM_STD_LR}" ]; then
    echo "  Standardising anomalies (1 deg)..."
    cdo -O ydaydiv "${ANOM_FULL_LR}" "${CLIM_STD_LR}" "${ANOM_STD_LR}"
    echo "  -> ${ANOM_STD_LR}"
else
    echo "  Standardised anomaly (1 deg) already exists, skipping."
fi

# ── cleanup ───────────────────────────────────────────────────────────────────
echo
read -rp "Delete temporary files in ${TMP_DIR}? [y/N] " confirm
if [[ "${confirm}" =~ ^[Yy]$ ]]; then
    rm -rf "${TMP_DIR}"
    echo "Temporary files removed."
fi

echo
echo "=== Done. Output files in ${OUT_DIR} ==="
ls -lh "${OUT_DIR}"/*.nc

