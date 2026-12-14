#!/bin/bash
#################################
# run_all_regions.sh
#################################
# Runs main.py once for each of the 44 AR6 land regions and writes
# perf_ind_metric_<region>.nc to config.PERF_IND_DIR (data/model_weighting).
#
# Regions whose output file already exists are skipped, so delete the files
# in data/model_weighting to recompute them. One failing region does not stop
# the loop; a pass/fail summary is printed at the end. Logs: ./logs/
#
# Usage:
#   bash run_all_regions.sh
#   NICE=10 bash run_all_regions.sh        # lower CPU priority on a shared server
#################################

set -u   # catch unset-variable typos; deliberately NOT `set -e`, since one
         # region's failure should not abort the whole loop

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

LOG_DIR="logs"
mkdir -p "$LOG_DIR"

NICE_LEVEL="${NICE:-}"   # optional: NICE=10 ./run_all_regions.sh

REGIONS=(
    GIC NWN NEN WNA CNA ENA
    NCA SCA CAR NWS NSA NES SAM SWS
    SES SSA NEU WCE EEU MED SAH WAF CAF
    NEAF SEAF WSAF ESAF MDG RAR WSB ESB RFE
    WCA ECA TIB EAS ARP SAS SEA NAU CAU EAU SAU NZ
)

n_total=${#REGIONS[@]}
succeeded=()
failed=()

echo "======================================================================"
echo "  run_all_regions.sh -- ${n_total} region(s)"
echo "  Logs -> ${SCRIPT_DIR}/${LOG_DIR}/"
[ -n "$NICE_LEVEL" ] && echo "  nice level: $NICE_LEVEL"
echo "======================================================================"

for i in "${!REGIONS[@]}"; do
    region="${REGIONS[$i]}"
    log_file="${LOG_DIR}/main_${region}.log"
    n=$((i + 1))

    echo ""
    echo "[$n/$n_total] ${region} -- log: ${log_file}"

    if [ -n "$NICE_LEVEL" ]; then
        nice -n "$NICE_LEVEL" python main.py "$region" > "$log_file" 2>&1
    else
        python main.py "$region" > "$log_file" 2>&1
    fi
    exit_code=$?

    if [ $exit_code -eq 0 ]; then
        echo "  OK"
        succeeded+=("$region")
    else
        echo "  FAILED (exit code $exit_code) -- see ${log_file}"
        failed+=("$region")
    fi
done

echo ""
echo "======================================================================"
echo "  Done. ${#succeeded[@]}/${n_total} succeeded."
if [ ${#failed[@]} -gt 0 ]; then
    echo "  FAILED (${#failed[@]}): ${failed[*]}"
    echo "  Check the corresponding logs in ${LOG_DIR}/ before re-running --"
    echo "  re-running this script will only retry regions whose output"
    echo "  file doesn't exist yet, so failed regions will be retried"
    echo "  automatically without redoing the ones that already succeeded."
else
    echo "  All regions succeeded."
fi
echo "======================================================================"
