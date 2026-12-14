#!/usr/bin/env bash
#
# run_final_estimates.sh
# ──────────────────────
# After run_pipeline.sh:
#   1. model_weighting_gof.py                 ClimWIP weights per AR6 region, from the
#                                             performance/independence metrics in
#                                             data/model_weighting (model_weighting/main.py)
#   2. compute_final_attribution_estimates.py weighted multi-model estimates per event
#        a) final_attribution_estimates.parquet               default discard rule
#        b) final_attribution_estimates_excl_failed.parquet   --exclude-failed-sources
#
# Usage: bash run_final_estimates.sh

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="${REPO_DIR}/src"
eval "$(python "${SRC}/config.py" --shell)"
mkdir -p "${LOG_DIR}"
cd "${SRC}"

REGIONS="GIC NWN NEN WNA CNA ENA NCA SCA CAR NWS NSA NES SAM SWS SES SSA NEU WCE EEU MED SAH WAF CAF NEAF SEAF WSAF ESAF MDG RAR WSB ESB RFE WCA ECA TIB EAS ARP SAS SEA NAU CAU EAU SAU NZ"

echo "== 1. model weights -> ${WEIGHTS_PARQUET}"
python model_weighting_gof.py \
    --regions ${REGIONS} \
    --perf-ind-dir "${PERF_IND_DIR}" \
    --out-weights "${WEIGHTS_PARQUET}" \
    2>&1 | tee "${LOG_DIR}/6_model_weighting.log"

COMMON_ARGS=(
    --bootstrap-dir "${ATTR_DIR}"
    --weights-parquet "${WEIGHTS_PARQUET}"
    --attr-parquet "${ATTR_DIR}/temporal_pooling_era5_results.parquet"
    --n-pool 20000
    --seed 0
)

echo "== 2a. final estimates (default discard rule)"
python compute_final_attribution_estimates.py "${COMMON_ARGS[@]}" \
    --out-path "${ATTR_DIR}/final_attribution_estimates.parquet" \
    2>&1 | tee "${LOG_DIR}/7a_final_estimates.log"

echo "== 2b. final estimates, failed sources excluded"
python compute_final_attribution_estimates.py "${COMMON_ARGS[@]}" \
    --exclude-failed-sources \
    --out-path "${ATTR_DIR}/final_attribution_estimates_excl_failed.parquet" \
    2>&1 | tee "${LOG_DIR}/7b_final_estimates_excl_failed.log"

echo "Done: ${ATTR_DIR}/final_attribution_estimates*.parquet"
