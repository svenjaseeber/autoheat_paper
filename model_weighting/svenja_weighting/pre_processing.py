import xarray as xr
import numpy as np
import functools
from functools import reduce
from . import function as swf

def model_soup(perf_path, region):
    perf = pre_process_perf_load_delta(perf_path,region,default_models=False)
    models = []
    for x in perf:
        models.append(list(x.member.data))
    common = reduce(np.intersect1d,models)
    print('Initial Ensemble Size:', len(common))
    return tuple(common)

# ################################
# Performance
# ################################

def pre_process_perf(path, region, default_models):
    deltas = pre_process_perf_load_delta(path, region, default_models=default_models)
    return pre_process_perf_rest(deltas)

def pre_process_perf_load_delta(path, region, default_models):
    if region not in ["GIC", "NWN", "NEN", "WNA", "CNA", "ENA", "NCA", "SCA", "CAR","NWS",
    "NSA", "NES", "SAM", "SWS", "SES", "SSA","NEU", "WCE", "EEU", "MED", "SAH", "WAF", "CAF",
    "NEAF", "SEAF", "WSAF", "ESAF", "MDG", "RAR", "WSB", "ESB", "RFE", "WCA", "ECA", "TIB", "EAS",
    "ARP", "SAS", "SEA", "NAU", "CAU", "EAU", "SAU", "NZ"]:
        raise NotImplementedError(region)

    # load, filter for common models
    var_fn = f'daily_t_variability_models_{region}.nc'
    sen_fn = f'hv_sensitivity_models_{region}.nc'

    var_base = swf.load_models(path,var_fn,default_models=default_models)
    sen_base = swf.load_models(path,sen_fn,default_models=default_models)

    # load observations
    var_obs_fn = f'daily_t_variability_era5_{region}.nc'
    sen_obs_fn = f'hv_sensitivity_era5_{region}.nc'

    var_obs_base = swf.load_target(path,var_obs_fn)
    sen_obs_base = swf.load_target(path,sen_obs_fn)

    # compute predictor-obs RMSEs
    var_base_delta = swf.compute_predictor_deltas(var_base,var_obs_base,'t_variability')
    sen_base_delta = swf.compute_predictor_deltas(sen_base,sen_obs_base,'hv_sensitivity')

    return [var_base_delta, sen_base_delta]

def pre_process_perf_rest(deltas):
    ds_norm = []
    for delta in deltas:
        ds_norm.append(swf.normalize_predictor_deltas(delta,delta))  #ds_norm.append(delta)
    dsDeltaQ = swf.performance_metric(*ds_norm)
    print("performance deltas computed")
    return dsDeltaQ

# ################################
# Independence
# ################################
def pre_process_indep_load(path, default_models):
    ind_tas_fn = 'tas_mon_CMIP6_svenja_g025_indmask_ann_1905-2005_mean.nc'
    ind_psl_fn = 'psl_mon_CMIP6_svenja_g025_indmask_ann_1905-2005_mean.nc'

    # load, filter for common models
    dsT_clim_mask = swf.load_array(path,ind_tas_fn,default_models=default_models)
    dsP_clim_mask = swf.load_array(path,ind_psl_fn,default_models=default_models)
    return dsT_clim_mask, dsP_clim_mask

def pre_process_indep(path, default_models):

    dsT_clim_mask, dsP_clim_mask = pre_process_indep_load(path,default_models=default_models)

    inds = [dsT_clim_mask,dsP_clim_mask]

    # get and normailize inter-model RMSEs
    ds_clim_mask_err = []

    for ds in inds:
        ds_clim_mask_err.append(swf.normalize_independence_matrix(swf.get_error(ds)))

    # average to compute independence metric
    dsWi = sum(ds_clim_mask_err)/len(ds_clim_mask_err)
    print("independence deltas computed")

    return dsWi
