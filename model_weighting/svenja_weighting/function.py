#################################
# packages
#################################

import xarray as xr
import numpy as np

import xskillscore

import itertools
import math
import time
import csv

##################################################################
# functions for output file creations
##################################################################

# load performance predictors
def load_models(path,filename,default_models=True):
    res = xr.open_dataset(path+filename,use_cftime = True)
    res = res.sortby(res.member)
    if default_models is False:
        return res
    try:
        return res.sel(member=list(default_models))
    except:
        print(res)
        raise

# load norm files
def load_array(path,filename,default_models=True):
    res = xr.open_dataarray(path+filename,use_cftime = True)
    res = res.sortby(res.member)
    if default_models is False:
        return res
    try:
        return res.sel(member=list(default_models))
    except:
        print(res)
        raise

# load target
def load_target(path,filename):
    res = xr.open_dataarray(path+filename,use_cftime = True)
    return res

# cosine-latitude weighted average
def cos_lat_weighted_mean(ds):
  weights = np.cos(np.deg2rad(ds.lat))
  weights.name = "weights"
  ds_weighted = ds.weighted(weights)
  weighted_mean = ds_weighted.mean(('lon', 'lat'))
  return weighted_mean


# compute rmse between model and observations
def compute_predictor_deltas(ds,ds_obs,key):
    weights = [np.cos(np.deg2rad(ds.lat))]*len(ds.lon)
    weights = xr.concat(weights, "lon")
    weights['lon'] = ds.lon
    rmse = xskillscore.rmse(ds[key],ds_obs,dim=['lat','lon'],weights=weights,skipna=True)
    return rmse

def normalize_predictor_deltas(ds,ds_all):
    ds_norm = (ds-ds_all.min('member'))/(ds_all.max('member')-ds_all.min('member'))
    return ds_norm

# compute performace metric
# need to be able to compute for an arbitrary number of predictors
def performance_metric(*ds_list):
    return sum(ds_list)/len(ds_list)

# compute independence matrix
def get_error(ds):
    if np.ndim(ds.lat) == 1:
        weights = [np.cos(np.deg2rad(ds.lat))]*len(ds.lon)
        weights = xr.concat(weights, "lon")
        weights['lon'] = ds.lon
    if np.ndim(ds.lat) == 2:
        coords=dict(x=("x", ds.x), y=("y", ds.y))
        ds = ds.assign_coords(coords)
        weights = np.cos(np.deg2rad(ds.lat))
    mod_coords = ds.member.values
    nmod = len(mod_coords)
    res = xr.DataArray(np.empty(shape=(nmod, nmod)),
                        dims=("member", "member_model"), coords=dict(member=mod_coords, member_model=mod_coords))

    for mod1 in ds.transpose("member", ..., transpose_coords=False):
        for mod2 in ds.transpose("member", ..., transpose_coords=False):
            if np.ndim(ds.lat) == 1:
                a = xskillscore.rmse(mod1,mod2,dim=['lat','lon'],weights=weights,skipna=True)
            if np.ndim(ds.lat) == 2:
                a = xskillscore.rmse(mod1,mod2,dim=['x','y'],weights=weights,skipna=True)
            res.loc[dict(member=mod1.member, member_model=mod2.member)] = a

    return res.where(res!=0)

# normalize for independence
def normalize_independence_matrix(ds):
    return ds/np.nanmean(ds)

# make output file
def make_output_file(dsDeltaQ,dsWi,outfile='perf_ind_metrics.nc'):
    print('Models Used: ',dsWi.member.data)
    dsWi = dsWi.to_dataset(name='delta_i')
    dsWi['delta_q'] = dsDeltaQ
    dsWi.to_netcdf(outfile)
