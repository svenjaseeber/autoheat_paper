"""
supp_fig_model_weights.py
Two-panel supplementary figure for the ClimWIP model weighting:
  a  model-independence matrix (delta_i, one example region, members x members, grouped by model)
  b  model performance, delta_q (distance to ERA5) for every model x region, best models at the top

Usage in a notebook:   from supp_fig_model_weights import load_perf, plot_model_weights
Usage as a script:     python supp_fig_model_weights.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib as mpl
import matplotlib.pyplot as plt

# ───────────────────────── configuration (all decisions are here) ─────────────────────────
import config
PERF_IND_DIR = Path(config.PERF_IND_DIR)     # perf_ind_metric_<region>.nc (model_weighting/main.py)
REGIONS = [  # 44 regions, in the order they are shown on the x axis of panel b
    "GIC","NWN","NEN","WNA","CNA","ENA","NCA","SCA","CAR","NWS","NSA","NES",
    "SAM","SWS","SES","SSA","NEU","WCE","EEU","MED","SAH","WAF","CAF","NEAF",
    "SEAF","WSAF","ESAF","MDG","RAR","WSB","ESB","RFE","WCA","ECA","TIB","EAS",
    "ARP","SAS","SEA","NAU","CAU","EAU","SAU","NZ",
]
IND_REGION  = "ARP"          # region whose delta_i is shown in panel a
CMAP_A      = "viridis"      # panel a (as in your original)
CMAP_B      = "YlOrRd"       # panel b: sequential, light = close to ERA5 (your original: "RdYlGn_r")
LABEL_A     = "Independence"                # colour-bar label, panel a (your original wording)
LABEL_B     = "Distance to ERA5"            # colour-bar label, panel b
SORT_B_BY_MEAN = True        # best (lowest mean delta_q) model at the top
REGION_ORDER   = "as_listed" # "as_listed" (REGIONS order above) or "alphabetical" (what pivot() gave you before)
WIDTH_MM, SIZE_A_MM, ROW_MM = 180, 105, 2.5   # figure width, side of the square matrix in a, row pitch in b

LABEL_PITCH_MM = 2.3   # minimum vertical spacing of the model names in panel a

RC = {"font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5, "xtick.labelsize": 6,
      "ytick.labelsize": 6, "axes.linewidth": 0.5, "xtick.major.width": 0.4, "ytick.major.width": 0.4,
      "xtick.major.size": 2, "ytick.major.size": 2, "figure.facecolor": "white", "axes.facecolor": "white",
      "savefig.facecolor": "white", "pdf.fonttype": 42, "ps.fonttype": 42}


# ───────────────────────── data ─────────────────────────
def load_perf(perf_dir=PERF_IND_DIR, regions=REGIONS):
    """Long table (region, model, delta_q) from perf_ind_metric_<region>.nc (your code, unchanged logic)."""
    from model_weighting_gof import combine_members_to_models   # your module; keep on sys.path
    rows = []
    for region in regions:
        p = Path(perf_dir) / f"perf_ind_metric_{region}.nc"
        if not p.exists():
            print(f"  [skip] {p.name} not found")
            continue
        with xr.open_dataset(p) as ds:
            combined_q, _ = combine_members_to_models(ds)
        rows += [dict(region=region, model=m, delta_q=dq) for m, dq in combined_q.items()]
    return pd.DataFrame(rows)


def load_independence(region=IND_REGION, perf_dir=PERF_IND_DIR):
    ds = xr.open_dataset(Path(perf_dir) / f"perf_ind_metric_{region}.nc")
    members = ds["member"].values.astype(str)
    models = np.array(["-".join(m.split("-")[:-1]) for m in members])   # strip the member id
    return ds["delta_i"].values, models


def _spread(pos, gap):
    """Push sorted label positions apart until neighbours are >= gap apart (keeps the mean position)."""
    p = np.array(pos, float)
    for _ in range(500):
        d = np.diff(p)
        bad = d < gap - 1e-9
        if not bad.any():
            break
        for i in np.where(bad)[0]:
            m = (gap - d[i]) / 2
            p[i] -= m; p[i + 1] += m
    return p


# ───────────────────────── figure ─────────────────────────
def plot_model_weights(delta_i, member_models, df_perf, region=IND_REGION, savepath=None, dpi=300):
    """delta_i: (n_members x n_members) array; member_models: model name per member (same order)."""
    # panel a: ticks centred on each model's block of members, boundaries between models
    ordered = list(dict.fromkeys(member_models))
    centres = [np.where(member_models == m)[0].mean() for m in ordered]
    bounds = np.where(member_models[:-1] != member_models[1:])[0] + 0.5

    # panel b: model x region matrix
    pv = df_perf.pivot(index="model", columns="region", values="delta_q")
    cols = [r for r in REGIONS if r in pv.columns] if REGION_ORDER == "as_listed" else sorted(pv.columns)
    pv = pv[cols]
    if SORT_B_BY_MEAN:
        pv = pv.loc[pv.mean(axis=1).sort_values().index]
    nb = pv.shape[0]

    # geometry in mm (figure coordinates are computed from it)
    LEFT, RIGHT = 26, 18                       # model-name column / colour-bar + tick labels
    top, a_xlab, gap, b_xlab, bottom = 7, 2, 9, 9, 3
    H_B = nb * ROW_MM
    W = WIDTH_MM
    H = top + SIZE_A_MM + a_xlab + gap + H_B + b_xlab + bottom
    W_B = W - LEFT - RIGHT
    mm = lambda x, y, w, h: [x / W, 1 - (y + h) / H, w / W, h / H]

    with mpl.rc_context(RC):
        fig = plt.figure(figsize=(W / 25.4, H / 25.4))

        # --- a ---
        ya = top
        xa = LEFT + (W_B - SIZE_A_MM) / 2          # centred over panel b
        axa = fig.add_axes(mm(xa, ya, SIZE_A_MM, SIZE_A_MM))
        ima = axa.imshow(delta_i, cmap=CMAP_A, interpolation="nearest", aspect="equal")
        axa.set_xticks([]); axa.set_yticks([])      # model names: nudged labels + leader lines (below)
        n = delta_i.shape[0]
        pos = _spread(centres, LABEL_PITCH_MM / (SIZE_A_MM / n))
        tr = mpl.transforms.blended_transform_factory(axa.transAxes, axa.transData)
        for name, c, q in zip(ordered, centres, pos):
            axa.plot([0, -0.02], [c, q], color="0.45", lw=0.3, transform=tr, clip_on=False, solid_capstyle="butt")
            axa.text(-0.025, q, name, transform=tr, ha="right", va="center", fontsize=6, clip_on=False)
        for b in bounds:
            axa.axvline(b, color="white", lw=0.25, alpha=0.5); axa.axhline(b, color="white", lw=0.25, alpha=0.5)
        axa.set_title(f"Model independence (region {region})", loc="left", pad=3)
        caxa = fig.add_axes(mm(xa + SIZE_A_MM + 2.5, ya, 2.5, SIZE_A_MM))
        cba = fig.colorbar(ima, cax=caxa); cba.set_label(LABEL_A); cba.outline.set_linewidth(0.4)

        # --- b ---
        yb = top + SIZE_A_MM + a_xlab + gap
        axb = fig.add_axes(mm(LEFT, yb, W_B, H_B))
        imb = axb.imshow(pv.values, cmap=CMAP_B, interpolation="nearest", aspect="auto")
        axb.set_xticks(range(pv.shape[1])); axb.set_xticklabels(pv.columns, rotation=90)
        axb.set_yticks(range(nb)); axb.set_yticklabels(pv.index)
        axb.set_title("Model performance (distance to ERA5, all regions)", loc="left", pad=3)
        caxb = fig.add_axes(mm(LEFT + W_B + 2.5, yb, 2.5, H_B))
        cbb = fig.colorbar(imb, cax=caxb); cbb.set_label(LABEL_B); cbb.outline.set_linewidth(0.4)

        for ax in (axa, axb):
            for s in ax.spines.values(): s.set_linewidth(0.4)
        for letter, ax, yy in (("a", axa, ya), ("b", axb, yb)):
            fig.text(2 / W, 1 - (yy - 1) / H, letter, fontsize=12, fontweight="bold", va="top", ha="left")

        if savepath:
            for ext in ("png", "pdf"):
                fig.savefig(f"{savepath}.{ext}", dpi=dpi, bbox_inches=None)
    return fig, pv


if __name__ == "__main__":
    df_perf = load_perf()
    delta_i, member_models = load_independence()
    fig, pv = plot_model_weights(delta_i, member_models, df_perf,
                                 savepath=str(Path(config.FIG_DIR) / "supp_fig_model_weights"))
    plt.show()
