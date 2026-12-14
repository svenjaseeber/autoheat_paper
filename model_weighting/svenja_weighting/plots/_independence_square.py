
#################################
# packages
#################################

import xarray as xr
import numpy as np
import matplotlib.pyplot as plt

__all__ = ["independence_square"]

def independence_square(outfile,plotname="independence_metric.png"):

    ################################################
    fig = plt.figure(figsize=(13,10))
    ax = plt.subplot(111)
    ################################################
    dsWi = xr.open_dataset(outfile,use_cftime = True)

    ind_order = np.arange(1,len(dsWi.delta_i)+1)

    dsWi = dsWi.assign_coords({"fam_order": ("member", ind_order)})
    dsWi = dsWi.assign_coords({"fam_order_2": ("member_model", ind_order)})
    dsWi_sort_a = dsWi.sortby(['fam_order'],ascending=False)
    dsWi_sort_b = dsWi_sort_a.sortby(['fam_order_2'],ascending=True)
    plt.pcolor(dsWi_sort_b['delta_i'],vmin=0,vmax=2.3,cmap='viridis')
    label_1 = dsWi_sort_b.member_model.data
    label_2 = dsWi_sort_b.member.data
    ax.set_xticks(np.arange(0.5,len(label_1)+0.5))
    ax.set_xticklabels(label_1,fontsize=9,rotation=90)
    ax.set_yticks(np.arange(0.5,len(label_2)+0.5))
    ax.set_yticklabels(label_2,fontsize=9)
    plt.title(f'Independence Metric',fontsize=13,fontweight='bold',loc='left')
    cbar = plt.colorbar()
    cbar.set_label('intermember distance',fontsize=10)
    fig.savefig(str(plotname),bbox_inches='tight',dpi=300)
    plt.close()
