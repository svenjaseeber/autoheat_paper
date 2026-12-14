#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# gmst_ts.sh
#
# ERA5 global-mean surface air temperature (GMST) anomaly relative to 1850-1900:
#   monthly global means 1950-2025 (area-weighted fldmean of 0.25 deg ERA5 t2m),
#   minus the 1961-1990 monthly climatology, plus 0.36 K (IPCC AR6 offset
#   1850-1900 -> 1961-1990); yearly means of that series.
#
# Output (config.ERA5_GMST_FILE):
#   <ERA5_DERIVED_DIR>/era5_gmst_anom_1850-1900_ipcc.nc         monthly
#   <ERA5_DERIVED_DIR>/era5_gmst_anom_1850-1900_ipcc.yearly.nc  yearly (used by the pipeline)
#
# Needs: cdo, nco (ncwa)
# Usage: bash preprocessing/gmst_ts.sh
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail
eval "$(python "$(dirname "${BASH_SOURCE[0]}")/../src/config.py" --shell)"

start_yr=1950
end_yr=2025
wrkdir="${ERA5_MONTHLY_DIR}"
archdir="${ERA5_DERIVED_DIR}"
mkdir -p "${archdir}"

yy=$start_yr
while [ $yy -le $end_yr ]
do
    cdo -select,name=t2m $wrkdir/era5_deterministic_recent.t2m.025deg.1m.$yy.nc \
        $archdir/era5_deterministic_recent.t2m.025deg.1m.$yy.nc
    yy=`expr $yy + 1`
    echo "increasing year to $yy"
done

# merge, fldmean, drop dummy lat/lon with ncwa
tmpgmst=$archdir/era5_deterministic_recent.t2m.025deg.$start_yr-$end_yr.monthly.gmst.tmp.nc
gmst=$archdir/era5_deterministic_recent.t2m.025deg.$start_yr-$end_yr.monthly.gmst.nc

cdo -b F32 -fldmean -mergetime $archdir/era5_deterministic_recent.t2m.025deg.1m.*.nc $tmpgmst
ncwa -a lat,lon $tmpgmst $gmst
rm $tmpgmst

rm $archdir/era5_deterministic_recent.t2m.025deg.1m.*.nc

# monthly climatology 1961-1990, shifted to 1850-1900 (IPCC AR6: +0.36 K)
cdo -b F32 -addc,0.36 \
    -ymonsub $gmst \
    -ymonmean -seldate,1961-01-01,1990-12-31 $gmst \
    $archdir/era5_gmst_anom_1850-1900_ipcc.nc

# yearly version
cdo -b F32 -yearmonmean $archdir/era5_gmst_anom_1850-1900_ipcc.nc \
    $archdir/era5_gmst_anom_1850-1900_ipcc.yearly.nc

echo "Done. Output files:"
echo "  $archdir/era5_gmst_anom_1850-1900_ipcc.nc"
echo "  $archdir/era5_gmst_anom_1850-1900_ipcc.yearly.nc"
