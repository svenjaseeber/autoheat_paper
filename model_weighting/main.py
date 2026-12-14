"""
main.py
───────
ClimWIP performance and independence metrics (Brunner et al. 2020) for ONE AR6 land region.

Reads the predictors in config.CLIMWIP_PREDICTOR_DIR
  performance  : <dir>/Svenja/daily_t_variability_{models,era5}_<region>.nc
                 <dir>/Svenja/hv_sensitivity_{models,era5}_<region>.nc
  independence : <dir>/independence/{tas,psl}_mon_CMIP6_svenja_g025_indmask_ann_1905-2005_mean.nc
and writes config.PERF_IND_DIR/perf_ind_metric_<region>.nc with
  delta_q(member)                 performance metric (normalised distance to ERA5)
  delta_i(member, member_model)   independence metric (normalised inter-member distance)
plus two diagnostic plots in <OUTPUT_DIR>/model_weighting_plots.

The weights themselves are computed from these files by src/model_weighting_gof.py.

Usage:  python main.py <REGION>          (all regions: bash run_all_regions.sh)
"""

#################################
# packages
#################################

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import config

import svenja_weighting.function as swf
import svenja_weighting.pre_processing as swpp
import svenja_weighting.plots as swp

import argparse
from pathlib import Path


ALL_REGIONS = [
    "GIC", "NWN", "NEN", "WNA", "CNA", "ENA",
    "NCA", "SCA", "CAR", "NWS", "NSA", "NES", "SAM", "SWS",
    "SES", "SSA", "NEU", "WCE", "EEU", "MED", "SAH", "WAF", "CAF",
    "NEAF", "SEAF", "WSAF", "ESAF", "MDG", "RAR", "WSB", "ESB", "RFE",
    "WCA", "ECA", "TIB", "EAS", "ARP", "SAS", "SEA", "NAU", "CAU", "EAU", "SAU", "NZ",
]


def main():
    parser = argparse.ArgumentParser(description="Performance/independence "
                                     "metric calculation for one AR6 region.")
    parser.add_argument("region", nargs="?", default="ARP",
                        choices=ALL_REGIONS,
                        help="AR6 region abbreviation, e.g. 'ARP' (default).")
    args = parser.parse_args()
    region = args.region

    print('==== starting performance and independence calc ====')

    predictors_root = str(config.CLIMWIP_PREDICTOR_DIR).rstrip("/") + "/"

    perf_path = predictors_root + 'Svenja/'
    indep_path = predictors_root + 'independence/'

    os.makedirs(config.PERF_IND_DIR, exist_ok=True)
    plot_dir = Path(config.OUTPUT_DIR) / "model_weighting_plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    outfile = str(Path(config.PERF_IND_DIR) / f'perf_ind_metric_{region}.nc')

    print("Path(outfile).exists()", Path(outfile).exists())

    if not Path(outfile).exists():

        common_models = swpp.model_soup(perf_path, region)

        dsDeltaQ = swpp.pre_process_perf(perf_path, region, default_models=common_models)
        dsWi = swpp.pre_process_indep(indep_path, default_models=common_models)

        swf.make_output_file(dsDeltaQ, dsWi, outfile)

        swp.performance_order(outfile, region, plotname=plot_dir / f'performance_order_{region}.png')
        swp.independence_square(outfile, plotname=plot_dir / f'independence_metric_{region}.png')

    print('---- performance calc ----')


if __name__ == '__main__':
    main()
