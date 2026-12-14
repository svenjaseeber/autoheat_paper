import cftime as cft
import geopandas as gpd
import numpy as np
import os
import regionmask
import xarray as xr
import cftime as cft




#==================================================================================================
# 1. BASIC FUNCTIONS I USED TO SAVE
#==================================================================================================
def geoseries_to_wkt_da(gs, dim='region', name='multipolygon_wkt'):
    """Convert a GeoSeries to a xarray.DataArray of WKT strings.

    - gs: geopandas.GeoSeries
    - dim: name for the dimension (default 'region')
    - name: variable name used in the resulting DataArray
    """
    # use to_wkt if available, otherwise fallback to .apply(lambda g: g.wkt)
    try:
        wkt_series = gs.to_wkt()
    except Exception:
        wkt_series = gs.apply(lambda g: g.wkt if g is not None else "")

    da = xr.DataArray(
        wkt_series.values.astype('U'),
        coords={dim: gs.index.values},
        dims=[dim],
        name=name,
    )

    if hasattr(gs, 'crs') and gs.crs is not None:
        try:
            da.attrs['crs'] = getattr(gs.crs, 'to_string', lambda: str(gs.crs))()
        except Exception:
            da.attrs['crs'] = str(gs.crs)

    return da

def func_save_event(evt_id, path_save):
    """Save event boundaries as netCDF (WKT) with optional mask.

    Parameters
    ----------
    evt_id: object
        Expected to have attribute `event_region` as GeoSeries and `identifier_event` string
    path_save: str
        Directory to save into
    save_mask: bool
        If True, attempt to compute and store mask if lon/lat are provided
    lon, lat: xarray.DataArray
        Coordinates for mask computation (used only if save_mask=True)
    """
    os.makedirs(path_save, exist_ok=True)

    # Always write netCDF only
    path_file = os.path.join(path_save, f'event_{evt_id.identifier_event}.nc')
    OUT = xr.Dataset()
    
    # add WKT as DataArray
    OUT["multipolygon_wkt"] = geoseries_to_wkt_da(evt_id.event_region, dim='region', name='multipolygon_wkt')
    
    # preparing dates
    ymd = ['Year', 'Month', 'Day']
    OUT['start_date'] = xr.DataArray(
        np.array([evt_id.event_period['Start'][t] for t in ymd], dtype='float32'),
        coords={'time':ymd},
        dims=['time']
        )
    OUT['end_date'] = xr.DataArray(
        np.array([evt_id.event_period['End'][t] for t in ymd], dtype='float32'),
        coords={'time':ymd},
        dims=['time']
        )
    # missing info set as NaN
    if 'time_Start' in evt_id.warnings:
        for t in evt_id.warnings['time_Start']:
            OUT['start_date'].loc[{'time':t}] = np.nan
    if 'time_End' in evt_id.warnings:
        for t in evt_id.warnings['time_End']:
            OUT['end_date'].loc[{'time':t}] = np.nan
    
    # event characteristics
    OUT.attrs['emdat_event_identifier'] = evt_id.identifier_event
    OUT.attrs['emdat_event_country'] = evt_id.country
    OUT.attrs['emdat_event_location'] = evt_id.location_init
    OUT.attrs['emdat_event_deaths'] = str(evt_id.evt['Total Deaths'].values)
    OUT.attrs['emdat_event_damage'] = str(evt_id.evt['Total Damage, Adjusted (2019 US$)'].values)

    # other attributes
    OUT.attrs['info'] = 'Processed information from EM-DAT database for Svenja Seeber by Yann Quilcaille'
    OUT.attrs['contact'] = 'Yann Quilcaille <yann.quilcaille@env.ethz.ch>'

    OUT.to_netcdf(path_file)
    return path_file
#==================================================================================================
#==================================================================================================
    
    

#==================================================================================================
# 2. BASIC FUNCTIONS I USED TO LOAD
#==================================================================================================
def wkt_da_to_geoseries(da):
    """Convert a DataArray of WKT strings back to a GeoSeries.

    The DataArray can be created by geoseries_to_wkt_da function.
    """
    if isinstance(da, xr.DataArray) and da.ndim == 1:
        strings = [str(s) for s in da.values]
        gs = gpd.GeoSeries.from_wkt(strings, index=da.coords[da.dims[0]].values)
        crs = da.attrs.get('crs', None)
        if crs:
            try:
                gs = gs.set_crs(crs)
            except Exception:
                pass
        return gs
    else:
        raise ValueError("Input must be a 1-d xarray.DataArray of WKT strings")

def func_load_event(identifier_event, path_save):
    """Load event boundaries from netCDF saved with `func_save_event`.

    Returns a GeoSeries (event_region).
    """
    path_nc = os.path.join(path_save, f'event_{identifier_event}.nc')

    if not os.path.exists(path_nc):
        raise FileNotFoundError(path_nc)

    ds = xr.open_dataset(path_nc)
    if 'multipolygon_wkt' not in ds:
        raise ValueError('No multipolygon_wkt variable in netCDF file')
    
    # create dictionary with all info:
    dict_out = {}

    return ds, wkt_da_to_geoseries(ds['multipolygon_wkt'])
#==================================================================================================
#==================================================================================================




#==================================================================================================
# 3. BASIC FUNCTIONS TO HANDLE FORMAT
#==================================================================================================
class treat_emdat_event:
    def __init__(self, var_nc, var_geo):
        self.var_nc = var_nc
        self.var_geo = var_geo
    
    #----------------------------------------------------------------
    # masking functions
    #----------------------------------------------------------------
    @staticmethod
    def sample_coord(coord):
        # Acknowledging: https://github.com/regionmask/regionmask/issues/38
        # checking if xarray
        if type(coord) == xr.DataArray:
            coord = coord.values
        
        # sample coords for the percentage overlap
        d_coord = coord[1] - coord[0]
        n_cells = len(coord)
        left = coord[0] - d_coord / 2 + d_coord / 20
        right = coord[-1] + d_coord / 2 - d_coord / 20

        return np.linspace(left, right, n_cells * 10)

    def mask_3D_frac_approx(self, regions, lon, lat, **kwargs):
        """Sample with 10 times higher resolution.
        """

        backend = regionmask.core.mask._determine_method(lon, lat)
        if "rasterize" not in backend:
            raise ValueError("'lon' and 'lat' must be 1D and equally spaced.")

        if np.min(lat) < -90 or np.max(lat) > 90:
            raise ValueError("lat must be between -90 and +90")

        lon_name = getattr(lon, "name", "lon")
        lat_name = getattr(lat, "name", "lat")

        lon_sampled = self.sample_coord(lon)
        lat_sampled = self.sample_coord(lat)

        mask_resampled = regions.mask_3D(lon_sampled, lat_sampled, **kwargs)

        # this is almost as fast as via a pure numpy function
        mask = mask_resampled.coarsen(lon=10, lat=10).mean()
        mask_reshaped = mask_resampled.values.reshape(-1, lat.size, 10, lon.size, 10)

        # maybe fix edges
        sel = np.abs(lat_sampled) <= 90
        if kwargs.get("wrap_lon") is not False and sel.any():

            e1 = mask_reshaped[:, 0].mean(axis=(1, 3), where=sel[:10].reshape(-1, 1, 1))
            e2 = mask_reshaped[:, -1].mean(axis=(1, 3), where=sel[-10:].reshape(-1, 1, 1))

            mask.data[:, 0] = e1
            mask.data[:, -1] = e2

        coords = {lon_name: lon, lat_name: lat}
        return mask.assign_coords(coords)

    def mask_reg(self, data_temp):
        '''
        Function creating a mask for a given region
        Input:
            data_temp: xarray.DataArray
                data to be masked
        Output:
            mask: xarray.DataArray
                mask with 1 for the region and 0 outside
        '''
        # some ESMs have their lat & lon not equally spaced (yeah yeah...), so averaging spacing
        df_lon, df_lat = np.diff(data_temp['lon'].values), np.diff(data_temp['lat'].values)
        if len(set(df_lon)) > 1:
            data_temp.coords['lon'] = data_temp['lon'].values[0] + np.mean(df_lon) * np.arange(data_temp['lon'].size)
        if len(set(df_lat)) > 1:
            data_temp.coords['lat'] = data_temp['lat'].values[0] + np.mean(df_lat) * np.arange(data_temp['lat'].size)
        
        # preparing mask
        reg = regionmask.Regions([self.var_geo.item()])
        mask = self.mask_3D_frac_approx(reg, data_temp['lon'], data_temp['lat'])
        
        # check for very small regions
        if mask.region.size==0:
            # problem: mask is 0, probably because this region is too small
            # solution: taking the one grid cell over the centroids of the polygons --> may cause issues for sparsely data regions (eg small cities, islands)
            global_centroid = np.mean( reg.centroids, axis=0 )
            lon_c = data_temp['lon'].values[np.argmin( np.abs(global_centroid[0] - data_temp['lon'].values) )]
            lat_c = data_temp['lat'].values[np.argmin( np.abs(global_centroid[1] - data_temp['lat'].values) )]
            mask = xr.zeros_like( data_temp['lat'] * data_temp['lon'] )
            mask.loc[{'lon':lon_c, 'lat':lat_c}] = 1
            return mask
            
        else:
            return mask.sel(region=0).drop( ('region', 'abbrevs', 'names') )
    #----------------------------------------------------------------
    #----------------------------------------------------------------
    
    
    #----------------------------------------------------------------
    # selection in time
    #----------------------------------------------------------------
    def format_date(self, dict_date, tm, val0=None):

        # behavior if missing values (Year must be present)
        behavior_month = {'Start': 1, 'End': 12}
        # For day, Start->1, End->last day of month (callable)
        # We use self.n_days to compute last day

        # Copy to avoid mutating input
        dd = dict(dict_date)
        # Year must be present
        if np.isnan(dd['Year']):
            raise Exception("Necessary to have values provided for Year")

        # Month default
        if np.isnan(dd['Month']):
            dd['Month'] = behavior_month[tm]

        # Day default
        if np.isnan(dd['Day']):
            if tm == 'Start':
                dd['Day'] = 1
            else:  # End
                dd['Day'] = self.n_days(int(dd['Year']), int(dd['Month']))

        # Ensure integer values
        y, m, d = int(dd['Year']), int(dd['Month']), int(dd['Day'])

        # If val0 is numpy datetime64 (or None) return numpy.datetime64 preserving time part if present
        if (type(val0) == np.datetime64) or (val0 is None):
            date_str = f"{y:04d}-{m:02d}-{d:02d}"
            if (val0 is not None) and ('T' in str(val0)):
                tt = 'T' + str(val0).split('T')[1]
                return np.datetime64(date_str + tt)
            else:
                return np.datetime64(date_str, 'D')

        # Otherwise assume cftime-like object and build the proper type
        format_t = type(val0)
        # fix for 360-day calendars: day 31 does not exist
        if (format_t in [cft.Datetime360Day]) and (d == 31):
            d = 30
        return format_t(year=y, month=m, day=d, hour=getattr(val0, 'hour', 0), minute=getattr(val0, 'minute', 0), second=getattr(val0, 'second', 0), microsecond=getattr(val0, 'microsecond', 0))

    @staticmethod
    def n_days(yr, m):
        d = {1:31, 2:28, 3:31, 4:30, 5:31, 6:30, 7:31, 8:31, 9:30, 10:31, 11:30, 12:31 }[m]
        if (m == 2) and (yr % 4 == 0):
            d += 1
        return d
    
    # edit Svenja: add option to just return dates
    def select_time(self, data, select = True):
        '''
        Function to select data over the event period
        Input:
            data: xarray.DataArray
                data to be selected
        Output:
            data_selected: xarray.DataArray
                data selected over the event period
        '''
        # preparing dates
        start_date = {}
        end_date = {}
        for t in ['Year', 'Month', 'Day']:
            start_date[t] = float(self.var_nc['start_date'].sel(time=t).values)
            end_date[t] = float(self.var_nc['end_date'].sel(time=t).values)
        
        # formatting dates
        date0 = data['time'].values[0]
        date_start = self.format_date(start_date, val0=date0, tm='Start')
        date_end = self.format_date(end_date, val0=date0, tm='End')
        
        # select the data if necessary
        if select == True:
            # selecting data
            data_selected = data.sel(time=slice(date_start, date_end))
            
            return data_selected
        
        # else just return start and end date
        else: 
            return date_start, date_end


    #----------------------------------------------------------------
    #----------------------------------------------------------------


    #----------------------------------------------------------------
    # spatial average
    #----------------------------------------------------------------
    @staticmethod
    def spatial_average(data_temp, mask_reg):
        '''
        Function to calculate the spatial average over a given region
        Input:
            data_temp: xarray.DataArray
                data to be averaged
            mask_reg: xarray.DataArray
                mask with 1 for the region and 0 outside
        Output:
            spatially averaged data: xarray.DataArray
        '''
        return data_temp.weighted(mask_reg).mean(('lat','lon'))
    #----------------------------------------------------------------
    #----------------------------------------------------------------
#==================================================================================================
#==================================================================================================


