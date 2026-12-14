#################################
# packages
#################################

import xarray as xr
import numpy as np
import matplotlib.pyplot as plt

__all__ = ["performance_order"]

def performance_order(outfile,region,plotname="performance_order.png"):
    if region not in ["GIC", "NWN", "NEN", "WNA", "CNA", "ENA", "NCA", "SCA", "CAR","NWS",
    "NSA", "NES", "SAM", "SWS", "SES", "SSA","NEU", "WCE", "EEU", "MED", "SAH", "WAF", "CAF",
    "NEAF", "SEAF", "WSAF", "ESAF", "MDG", "RAR", "WSB", "ESB", "RFE", "WCA", "ECA", "TIB", "EAS",
    "ARP", "SAS", "SEA", "NAU", "CAU", "EAU", "SAU", "NZ"]:
        raise NotImplementedError(region)

    ################################################
    fig = plt.figure(figsize=(8,4))
    ax = plt.subplot(111)
    ################################################
    dsWi = xr.open_dataset(outfile,use_cftime = True)

    dsWi = dsWi.assign_coords({"perf": ("member", dsWi.delta_q.data)})
    dsWi_sort = dsWi.sortby(['perf'],ascending=True) #False

    ind = np.arange(0,len(dsWi_sort.delta_q)*2,2)
    for ii in ind:
        tickwid = [-0.5+ii,0.5+ii]
        plt.plot(tickwid,[dsWi_sort.delta_q.isel(member=int(ii/2)),dsWi_sort.delta_q.isel(member=int(ii/2))],linewidth=2,color='k')
        plt.xlim([-1,ind[-1]+1])
        plt.ylim([-0.1,1.1])
        xticks = ind
        ax.set_xticks(xticks)
        labels = dsWi_sort.member.data
        ax.set_xticklabels(labels,fontsize=5,rotation = 90)
        plt.ylabel('Aggregate Distance from Observed',fontsize=10)
        plt.title(f'Performance Metric: {region}' ,fontsize=12,fontweight='bold',loc='left')
        plt.savefig(plotname,bbox_inches='tight',dpi=300)
