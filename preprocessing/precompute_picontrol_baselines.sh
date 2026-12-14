#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# precompute_picontrol_baselines.sh
#
# For every model that has a piControl tas file in the CMIP6-ng day/g025 tree,
# compute the GLOBAL-MEAN, TIME-MEAN tas (a single scalar baseline per model)
# using cdo's area-weighted fldmean + timmean.
#
# piControl is a stationary control run, so its time-mean global tas is the
# pre-industrial baseline against which warming levels (GWL) are measured:
#     GWL(window) = mean_global_tas(window in hist+ssp) - picontrol_baseline
#
# Output: a CSV  model,picontrol_tas_K  that the Python pipeline reads to
# choose each member's ERA5-matched 46-yr reference window.
#
# NOTE on member: piControl is (almost always) a single run per model, usually
# r1i1p1f1. We compute ONE baseline per MODEL and apply it to all that model's
# historical+ssp members. If a model has multiple piControl members, the first
# match (sorted) is used; adjust GLOB below if you need a specific one.
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

# ── config ───────────────────────────────────────────────────────────────────
eval "$(python "$(dirname "${BASH_SOURCE[0]}")/../src/config.py" --shell)"
SRC_DIR="${CMIP6NG_DIR}"
OUT_CSV="${PICONTROL_CSV}"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

# files look like:  tas_day_<MODEL>_piControl_<member>_g025.nc
GLOB="tas_day_*_piControl_*_g025.nc"

mkdir -p "$(dirname "$OUT_CSV")"
echo "model,picontrol_member,picontrol_tas_K,n_years" > "$OUT_CSV"

# ── discover models with a piControl file ─────────────────────────────────────
mapfile -t PI_FILES < <(ls "${SRC_DIR}/"${GLOB} 2>/dev/null | sort)
if [[ ${#PI_FILES[@]} -eq 0 ]]; then
    echo "No piControl files found in ${SRC_DIR} matching ${GLOB}" >&2
    exit 1
fi
echo "Found ${#PI_FILES[@]} piControl file(s)."

# keep only the FIRST piControl file per model (sorted -> lowest member)
declare -A SEEN
for f in "${PI_FILES[@]}"; do
    base="$(basename "$f")"
    # tas_day_<MODEL>_piControl_<member>_g025.nc  -> field 3 = MODEL, 5 = member
    model="$(echo "$base"  | cut -d'_' -f3)"
    member="$(echo "$base" | cut -d'_' -f5)"
    if [[ -n "${SEEN[$model]:-}" ]]; then
        continue
    fi
    SEEN[$model]=1

    echo "  [$model] member=$member  ($base)"

    # area-weighted global mean per timestep, then mean over all time -> 1 number.
    # cdo fldmean is area-weighted by default (uses cell areas from the grid).
    gm_ts="${TMP_DIR}/${model}_fldmean.nc"
    gm_sc="${TMP_DIR}/${model}_scalar.nc"

    # fldmean (global area-weighted mean) -> timmean (mean over all years)
    # (works directly on the daily file; timmean averages all daily steps, which
    #  equals the climatological global mean of the control run.)
    if ! cdo -s -timmean -fldmean "$f" "$gm_sc" 2>"${TMP_DIR}/err"; then
        echo "    cdo failed for $model:" >&2
        cat "${TMP_DIR}/err" >&2
        continue
    fi

    # extract the scalar value and the number of years (for sanity/logging)
    val="$(cdo -s output "$gm_sc" | tr -d '[:space:]')"
    nyrs="$(cdo -s nyear "$f" 2>/dev/null || echo NA)"

    echo "${model},${member},${val},${nyrs}" >> "$OUT_CSV"
    echo "    picontrol_tas = ${val} K   (${nyrs} yr)"
done

echo
echo "Wrote baselines -> ${OUT_CSV}"
echo "Rows: $(($(wc -l < "$OUT_CSV") - 1))"
