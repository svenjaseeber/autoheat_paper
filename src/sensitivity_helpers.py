"""
sensitivity_helpers.py
──────────────────────
Helpers for sensitivity_analysis.ipynb. They work on the files written by
summarize_scenario.py / sensitivity_scenarios.py (folder <SENS_DIR>/detection_summaries):

    <name>__floodfill.nc              hwdays, onsets  (cls, year, lat, lon)
    <name>__floodfill_events.parquet  unfiltered event catalogue + duration_days_maj,
                                      dur_class, excluded_antarctica, continent_name, event_year
    <name>__emdat.csv                 EM-DAT validation rows (detected, matched_orig_labels)

Minimum event duration ("none" / "3 d" / "5 d") is applied here, never in the detection:
    events : duration_days of the MAJORITY catalogue >= minimum   (as in the pipeline)
    maps   : sum of the duration classes kept (class 0: <3 d, 1: 3-4 d, 2: >=5 d)
    EM-DAT : an EM-DAT event counts as detected if at least one of the catalogue events that
             matched it (matched_orig_labels) survives the minimum
"""

from __future__ import annotations

import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.colors import TwoSlopeNorm
from scipy import stats

# ─────────────────────────────── constants ────────────────────────────────────
MIN_ORDER = ["none", "3 d", "5 d"]
MINS = {"none": 0, "3 d": 3, "5 d": 5}
CLS_KEPT = {"none": (0, 1, 2), "3 d": (1, 2), "5 d": (2,)}      # duration classes of summarize_scenario
DEFAULT_MIN = "3 d"                                              # baseline choice of the paper

CONTINENTS_PLOT = ["Asia", "North America", "Europe", "Africa", "South America", "Oceania", "Australia"]
GROUP_ORDER = ["baseline", "floor", "doy_kernel", "majority", "dilation", "floor_extra"]
GROUP_TITLES = {"baseline": "Baseline", "floor": "Annual percentile",
                "doy_kernel": "DOY percentile · majority-filter neighbourhood (time × lat × lon)",
                "majority": "Majority fraction 50 %",
                "dilation": "Footprint restoration steps", "floor_extra": "Annual percentile (extra)"}
# Okabe & Ito (2008) colour-blind-safe palette
GROUP_COLORS = {"baseline": "#000000", "floor": "#0072B2", "doy_kernel": "#E69F00",
                "majority": "#009E73", "dilation": "#CC79A7", "floor_extra": "#56B4E9"}
MIN_MARKERS = {"none": dict(marker="o", mfc="white"), "3 d": dict(marker="o"), "5 d": dict(marker="D")}

COAST = os.environ.get("SENS_NO_COAST", "0") != "1"      # coastlines need Natural Earth data (downloaded on first use)

RC = {"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
      "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7, "xtick.labelsize": 6,
      "ytick.labelsize": 6, "legend.fontsize": 6, "axes.linewidth": 0.6,
      "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False,
      "pdf.fonttype": 42, "ps.fonttype": 42}

# larger type for the 5-panel Supplementary figure (sizes in pt at the final width of 180 mm)
# group headers that are set on two lines in the 5-panel figure (the break is the only difference)
HEADER_BREAK = {"doy_kernel": "DOY percentile · majority-filter\nneighbourhood (time × lat × lon)"}
GROUP_SHORT = {"baseline": "Baseline", "floor": "Annual percentile", "doy_kernel": "DOY pct. · neighbourhood",
               "majority": "Majority fraction 50 %", "dilation": "Footprint restoration",
               "floor_extra": "Annual pct. (extra)"}
RC_LARGE = {**RC, "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 9, "xtick.labelsize": 8,
            "ytick.labelsize": 8, "legend.fontsize": 8,
            # empty (NaN) cells show the axes background: keep it white whatever the notebook's rcParams say
            "axes.facecolor": "white", "figure.facecolor": "white", "savefig.facecolor": "white"}


# ─────────────────────────────── loading ──────────────────────────────────────
def load_all(sens_dir, names, footprint="floodfill"):
    """{name: dict(ds, ev, em)}; scenarios without summary or event table are reported."""
    out, missing = {}, []
    sd = os.path.join(sens_dir, "detection_summaries")
    for n in names:
        nc = os.path.join(sd, f"{n}__{footprint}.nc")
        evf = os.path.join(sd, f"{n}__{footprint}_events.parquet")
        emf = os.path.join(sd, f"{n}__emdat.csv")
        if not (os.path.exists(nc) and os.path.exists(evf)):
            missing.append(n)
            continue
        out[n] = dict(ds=xr.open_dataset(nc).load(), ev=pd.read_parquet(evf),
                      em=pd.read_csv(emf) if os.path.exists(emf) else None)
    return out, missing


def events_min(ev, minimum, drop_antarctica=True):
    d = ev[~ev["excluded_antarctica"]] if drop_antarctica else ev
    return d[d["duration_days_maj"] >= MINS[minimum]]


# ─────────────────────────────── event statistics ─────────────────────────────
def trend_pct_per_decade(s: pd.Series):
    """OLS slope per decade as % of the series mean (same definition as the growth rates of
    the main figure), and its two-sided p-value."""
    s = s.dropna()
    if len(s) < 4 or not np.isfinite(s.mean()) or s.mean() == 0:
        return np.nan, np.nan
    r = stats.linregress(s.index.values.astype(float), s.values.astype(float))
    return r.slope * 10 / s.mean() * 100, r.pvalue


def annual_hv(ev, years, stat="sum", conts=None):
    """DataFrame (year x [Global + continents]) of the annual heat volume (sum or mean over
    events starting in that year). Missing years are 0 for 'sum', NaN for 'mean'."""
    conts = conts or CONTINENTS_PLOT
    fill = 0.0 if stat == "sum" else np.nan
    cols = {}
    for c in conts:
        sub = ev[ev["continent_name"] == c]
        cols[c] = sub.groupby("event_year")["heat_volume"].agg(stat).reindex(years, fill_value=fill) \
            if len(sub) else pd.Series(fill, index=years, dtype=float)
    out = pd.DataFrame(cols, index=years)
    out.insert(0, "Global", ev.groupby("event_year")["heat_volume"].agg(stat).reindex(years, fill_value=fill))
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def emdat_detection(em, ev_all, minimum):
    """Detection of the EM-DAT events for one minimum duration (see module docstring)."""
    if em is None or not len(em):
        return dict(n_valid=0, n_det=0, rate=np.nan, lo=np.nan, hi=np.nan)
    keep = set(ev_all.loc[ev_all["duration_days_maj"] >= MINS[minimum], "orig_label"].astype(int))
    valid = em[em["detected"].notna()]
    det = valid["matched_orig_labels"].fillna("").astype(str).map(
        lambda s: any(int(float(x)) in keep for x in s.split(",") if x.strip()))
    n, k = len(valid), int(det.sum())
    lo, hi = wilson(k, n)
    return dict(n_valid=n, n_det=k, rate=k / n if n else np.nan, lo=lo, hi=hi)


def emdat_consistency(em, ev_all):
    """With no minimum the re-derived detection must equal the validator's own flag."""
    if em is None:
        return None
    d = emdat_detection(em, ev_all, "none")
    orig = int((em["detected"] == True).sum())          # noqa: E712
    return d["n_det"], orig


# ─────────────────────────────── spatial statistics ───────────────────────────
def weights(lat):
    return np.cos(np.deg2rad(np.asarray(lat, float)))


def cell_map(ds, minimum, var="onsets"):
    """(lat, lon) mean per year of `var` for events passing the minimum duration."""
    x = ds[var].sel(cls=list(CLS_KEPT[minimum])).sum("cls")
    return x.sum("year").values.astype(float) / ds.sizes["year"]


def land_mask(data, lat_min=-60.0):
    """cells touched by any scenario (union) north of lat_min; state this in the caption."""
    ref = next(iter(data.values()))["ds"]
    m = np.zeros((ref.sizes["lat"], ref.sizes["lon"]), bool)
    for d in data.values():
        m |= d["ds"]["hwdays"].sum(("cls", "year")).values > 0
    return m & (ref["lat"].values[:, None] > lat_min)


def weighted_corr(a, b, lat, mask):
    w = (weights(lat)[:, None] * np.ones_like(a)) * mask
    w = w / w.sum()
    ma, mb = (w * a).sum(), (w * b).sum()
    cov = (w * (a - ma) * (b - mb)).sum()
    den = np.sqrt((w * (a - ma) ** 2).sum() * (w * (b - mb) ** 2).sum())
    return cov / den if den > 0 else np.nan


def zonal_share(ds, minimum):
    """share of event-days per latitude row (sums to 1)."""
    x = ds["hwdays"].sel(cls=list(CLS_KEPT[minimum])).sum(("cls", "year", "lon")).values.astype(float)
    return x / x.sum() if x.sum() > 0 else x


# ─────────────────────────────── ordering / labels ────────────────────────────
def ordered_names(data, registry):
    """baseline first, then groups in GROUP_ORDER, scenarios in registry order."""
    out = []
    for g in GROUP_ORDER:
        out += [n for n in registry if n in data and registry[n].group == g]
    return out


def pretty(sc):
    return sc.pretty


# ─────────────────────────────── full computation ─────────────────────────────
def compute_results(data, registry, years, hv_stat="sum", default_min=DEFAULT_MIN, base="f90_p95_333"):
    """All numbers behind the figure. Returns a dict."""
    names = ordered_names(data, registry)
    assert base in data, f"baseline '{base}' has no summary yet"
    conts = [c for c in CONTINENTS_PLOT
             if any((d["ev"]["continent_name"] == c).any() for d in data.values())]
    cols = ["Global"] + conts
    rows, hv = [], {}
    lat = data[base]["ds"]["lat"].values
    mask = land_mask(data)
    maps_ev = {(n, m): cell_map(d["ds"], m, "onsets") for n, d in data.items() for m in MIN_ORDER}
    maps_dy = {(n, m): cell_map(d["ds"], m, "hwdays") for n, d in data.items() for m in MIN_ORDER}
    ref_ev, ref_dy = maps_ev[(base, default_min)], maps_dy[(base, default_min)]

    for n in names:
        d = data[n]
        for m in MIN_ORDER:
            e = events_min(d["ev"], m)
            ahv = annual_hv(e, years, "sum", conts)                 # always the SUM for totals/cumulative
            ahv_t = ahv if hv_stat == "sum" else annual_hv(e, years, hv_stat, conts)
            em = emdat_detection(d["em"], d["ev"], m)
            r = dict(scenario=n, min=m, group=registry[n].group, label=registry[n].pretty,
                     n_events=len(e), events_per_year=len(e) / len(years),
                     total_hv=float(e["heat_volume"].sum()),
                     mean_event_hv=float(e["heat_volume"].mean()) if len(e) else np.nan,
                     median_duration=float(e["duration_days"].median()) if len(e) else np.nan,
                     median_mean_area_km2=float(e["mean_area_km2"].median()) if len(e) else np.nan,
                     emdat_rate=100 * em["rate"], emdat_lo=100 * em["lo"], emdat_hi=100 * em["hi"],
                     emdat_n_valid=em["n_valid"], emdat_n_det=em["n_det"],
                     corr_events=weighted_corr(maps_ev[(n, m)], ref_ev, lat, mask),
                     corr_days=weighted_corr(maps_dy[(n, m)], ref_dy, lat, mask))
            for c in cols:
                s, p = trend_pct_per_decade(ahv_t[c])
                r[f"trend_{c}"], r[f"p_{c}"] = s, p
                r[f"hv_{c}"] = float(ahv[c].sum())
                half = len(years) // 2
                a, b = ahv[c].iloc[:half].mean(), ahv[c].iloc[half:].mean()
                r[f"late_early_{c}"] = b / a if a > 0 else np.nan
            rows.append(r)
            if m == default_min:
                hv[n] = ahv
    tab = pd.DataFrame(rows).set_index(["scenario", "min"])
    base_row = tab.loc[(base, default_min)]
    for c in cols:
        tab[f"hv_ratio_{c}"] = tab[f"hv_{c}"] / base_row[f"hv_{c}"]
    tab["events_ratio"] = tab["n_events"] / base_row["n_events"]

    # maps at the default minimum: across-scenario coefficient of variation
    stack = np.stack([maps_ev[(n, default_min)] for n in names])
    mean, std = stack.mean(0), stack.std(0)
    thr = 0.02 * np.nanmax(mean[mask]) if mask.any() else 0
    cv = np.where(mask & (mean > thr), std / np.where(mean > 0, mean, 1), np.nan)

    zon = {n: zonal_share(data[n]["ds"], default_min) for n in names}
    cum = {n: hv[n]["Global"].cumsum() / hv[base]["Global"].sum() for n in names}
    cum_c = {n: hv[n][cols].cumsum() for n in names}
    return dict(names=names, cols=cols, conts=conts, table=tab, years=years, lat=lat,
                lon=data[base]["ds"]["lon"].values, mask=mask, base=base, default_min=default_min,
                map_base=np.where(mask, maps_ev[(base, default_min)] * 10, np.nan),   # events / cell / decade
                map_cv=cv, zonal=zon, cum=cum, cum_c=cum_c, hv_year=hv, hv_stat=hv_stat)


# ─────────────────────────────── figure ───────────────────────────────────────
def _lon180(lon, arr):
    lon = np.asarray(lon)
    shift = int((lon > 180).sum())
    lon2 = np.where(lon > 180, lon - 360, lon)
    return np.roll(lon2, shift), np.roll(arr, shift, axis=-1)


def _map_axes(fig, spec):
    try:
        import cartopy.crs as ccrs
        return fig.add_subplot(spec, projection=ccrs.Robinson()), ccrs.PlateCarree()
    except Exception:                                     # noqa: BLE001
        return fig.add_subplot(spec), None


def _draw_map(ax, tr, lon, lat, arr, **kw):
    lon2, a2 = _lon180(lon, arr)
    if tr is not None:
        im = ax.pcolormesh(lon2, lat, a2, transform=tr, shading="nearest", rasterized=True, **kw)
        if COAST:
            ax.coastlines(linewidth=0.3)
        ax.set_global()
    else:
        im = ax.pcolormesh(lon2, lat, a2, shading="nearest", rasterized=True, **kw)
        ax.set_xticks([]); ax.set_yticks([])
    return im


def plot_figure_full(res, registry, width_mm=180, savepath=None):
    """The earlier 9-panel version (kept for reference; plot_figure is the 5-panel figure).
    Supplementary figure. Layout is set in millimetres (figure width 180 mm).
    a-e: one row per scenario (shared rows); f-g: maps; h-i: zonal profile and cumulative curves."""
    mpl.rcParams.update(RC)
    from matplotlib.lines import Line2D
    tab, names, cols = res["table"], res["names"], res["cols"]
    base, dmin = res["base"], res["default_min"]

    rows = []
    for g in GROUP_ORDER:
        sel = [n for n in names if registry[n].group == g]
        if sel:
            if g != "baseline":
                rows.append(("hdr", GROUP_TITLES[g], g))
            rows += [("sc", n, g) for n in sel]
    ny = len(rows)
    ycen = -np.arange(ny)

    # ---- geometry (mm; y measured from the bottom of the figure, built from the bottom up) -----
    ROW_H = 4.3
    TOP_MARGIN, TITLE_H = 3, 10
    top_h = ny * ROW_H
    XLAB_H = 15
    ZON_Y, ZON_H = 12.0, 46.0                       # bottom row: zonal profile + cumulative curves
    CBM_Y = ZON_Y + ZON_H + 16.0                    # colour bars of the two maps
    MAP_Y, MAP_H = CBM_Y + 2.4 + 4.0, 50.0
    y_top_bot = MAP_Y + MAP_H + 6.0 + 11.0 + XLAB_H  # bottom edge of the a-e axes
    H = y_top_bot + top_h + TITLE_H + TOP_MARGIN
    W = width_mm
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))

    def axmm(x0, y0, w, h, **kw):
        return fig.add_axes([x0 / W, y0 / H, w / W, h / H], **kw)

    xs, widths, gap = 27.0, [34, 20, 20, 33, 33], 3.0
    x0s = [xs + sum(widths[:i]) + gap * i for i in range(5)]
    axs = [axmm(x0s[i], y_top_bot, widths[i], top_h) for i in range(5)]
    for ax in axs:
        ax.set_ylim(-(ny - 1) - 0.5, 0.5)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axs[1:]:
        ax.set_yticks([])
    axs[0].set_yticks([y for (k, *_), y in zip(rows, ycen) if k == "sc"])
    axs[0].set_yticklabels([registry[n].pretty for (k, n, g) in rows if k == "sc"])
    axs[0].tick_params(axis="y", length=0, pad=2)
    for (k, t, g), y in zip(rows, ycen):
        if k == "hdr":
            axs[0].text(-0.78, y, t, transform=axs[0].get_yaxis_transform(), ha="left", va="center",
                        fontsize=6.3, fontweight="bold", color=GROUP_COLORS[g], clip_on=False)
    for ax in axs:                                       # light band behind the baseline row
        for (k, n, g), y in zip(rows, ycen):
            if k == "sc" and n == base:
                ax.axhspan(y - 0.5, y + 0.5, color="0.93", zorder=0, lw=0)

    def dots(ax, col, xlabel):
        for (k, n, g), y in zip(rows, ycen):
            if k != "sc":
                continue
            xv = [tab.loc[(n, m), col] for m in MIN_ORDER]
            ax.hlines(y, np.nanmin(xv), np.nanmax(xv), color=GROUP_COLORS[g], lw=0.9, alpha=0.45, zorder=2)
            for m, x in zip(MIN_ORDER, xv):
                kw = dict(MIN_MARKERS[m])
                ax.plot(x, y, ls="none", ms=3.4, mec=GROUP_COLORS[g], mfc=kw.pop("mfc", GROUP_COLORS[g]),
                        mew=0.8, zorder=3, **kw)
        ax.axvline(tab.loc[(base, dmin), col], color="0.35", lw=0.7, ls="--", zorder=1)
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", lw=0.3, color="0.85", zorder=0)
        ax.margins(x=0.08)

    dots(axs[0], "events_per_year", "Events per year\n(excl. Antarctica)")
    dots(axs[1], "emdat_rate", "EM-DAT events\ndetected (%)")
    dots(axs[2], "corr_events", "Spatial correlation\nof event frequency")
    axs[2].set_xlim(min(np.nanmin(tab["corr_events"]) - 0.02, 0.95), 1.01)

    def heat(ax, prefix, cmap, norm, fmt, title, cax_x, cax_w, cbar_label, sig=False, ticks=None):
        M = np.full((ny, len(cols)), np.nan)
        P = np.full_like(M, np.nan)
        for i, (k, n, g) in enumerate(rows):
            if k == "sc":
                for j, c in enumerate(cols):
                    M[i, j] = tab.loc[(n, dmin), f"{prefix}_{c}"]
                    if sig:
                        P[i, j] = tab.loc[(n, dmin), f"p_{c}"]
        cm = plt.get_cmap(cmap).copy()
        cm.set_bad("white")
        im = ax.imshow(np.ma.masked_invalid(M), aspect="auto", cmap=cm, norm=norm,
                       extent=(0, len(cols), -(ny - 1) - 0.5, 0.5), interpolation="nearest")
        for i in range(ny):
            for j in range(len(cols)):
                if np.isfinite(M[i, j]):
                    r, g_, b_, _ = cm(norm(M[i, j]))
                    tc = "white" if 0.299 * r + 0.587 * g_ + 0.114 * b_ < 0.45 else "black"
                    ax.text(j + 0.5, -i, fmt(M[i, j]) + ("*" if sig and P[i, j] < 0.05 else ""),
                            ha="center", va="center", fontsize=4.6, color=tc)
        ax.set_xticks(np.arange(len(cols)) + 0.5)
        ax.set_xticklabels([c.replace("North ", "N. ").replace("South ", "S. ") for c in cols],
                           rotation=60, ha="right", rotation_mode="anchor")
        ax.tick_params(axis="x", length=2, pad=1)
        ax.spines[["left", "bottom"]].set_visible(False)
        ax.set_title(title, fontsize=6.5, pad=2)
        cax = axmm(cax_x, y_top_bot - XLAB_H - 4, cax_w, 2.6)
        cb = plt.colorbar(im, cax=cax, orientation="horizontal")
        cb.ax.tick_params(labelsize=5, length=2, pad=1)
        cb.set_label(cbar_label, fontsize=5.5, labelpad=1)
        cb.ax.minorticks_off()
        if ticks is not None:
            cb.set_ticks(ticks)
            cb.set_ticklabels([f"{t:g}" for t in ticks])

    heat(axs[3], "hv_ratio", "RdBu_r", mpl.colors.LogNorm(vmin=0.4, vmax=2.5), lambda v: f"{v:.2f}",
         "Total heat volume\nrelative to baseline", x0s[3] + 3, widths[3] - 6, "ratio (log scale)",
         ticks=[0.5, 1, 2])
    tr = np.nanmax(np.abs(tab.xs(dmin, level="min")[[f"trend_{c}" for c in cols]].values))
    heat(axs[4], "trend", "YlOrBr", mpl.colors.Normalize(vmin=0, vmax=max(float(tr), 1.0)),
         lambda v: f"{v:+.0f}", f"Trend in annual {'total' if res['hv_stat'] == 'sum' else 'mean'}\nheat volume",
         x0s[4] + 3, widths[4] - 6, "% per decade (* p < 0.05)", sig=True)

    # marker legend under a-c (free space left of the heat-map colour bars)
    h = [Line2D([], [], ls="none", ms=3.4, mec="0.2", mew=0.8, mfc=kw.get("mfc", "0.2"), marker=kw["marker"],
                label=("no minimum duration" if m == "none" else f"minimum {m}")) for m, kw in MIN_MARKERS.items()]
    h.append(Line2D([], [], color="0.35", lw=0.7, ls="--", label="baseline (3 d minimum)"))
    fig.legend(handles=h, loc="upper left", ncol=2, bbox_to_anchor=((xs - 22) / W, (y_top_bot - XLAB_H + 2) / H),
               fontsize=5.5, handletextpad=0.3, columnspacing=1.2, borderaxespad=0)
    for ax, letter in zip(axs, "abcde"):
        x_l = (x0s[axs.index(ax)] - (xs - 2 if letter == "a" else 0.5)) / W
        y_l = (y_top_bot + top_h + (TITLE_H - 3.5 if letter in "de" else 0.8)) / H
        fig.text(x_l, y_l, letter, fontsize=9, fontweight="bold", va="bottom", ha="left")

    # ---- bottom block ---------------------------------------------------------------------------
    lon, lat = res["lon"], res["lat"]
    y_maps = MAP_Y
    mw = 80.0
    axf, trf = _map_axes_mm(fig, axmm, 8, y_maps, mw, MAP_H)
    vmax = np.nanpercentile(res["map_base"], 99)
    im = _draw_map(axf, trf, lon, lat, res["map_base"], cmap="YlOrRd", vmin=0, vmax=vmax)
    axf.set_title("Baseline: heatwave onsets per cell and decade", fontsize=6.5, pad=2)
    cb = fig.colorbar(im, cax=axmm(8 + 15, CBM_Y, mw - 30, 2.4), orientation="horizontal")
    cb.ax.tick_params(labelsize=5, length=2, pad=1); cb.set_label("events per decade", fontsize=5.5, labelpad=1)
    axg, trg = _map_axes_mm(fig, axmm, 8 + mw + 12, y_maps, mw, MAP_H)
    fin = np.isfinite(res["map_cv"])
    im = _draw_map(axg, trg, lon, lat, res["map_cv"], cmap="PuBu", vmin=0,
                   vmax=np.nanpercentile(res["map_cv"], 98) if fin.any() else 1)
    axg.set_title("Spread across scenarios", fontsize=6.5, pad=2)
    cb = fig.colorbar(im, cax=axmm(8 + mw + 12 + 15, CBM_Y, mw - 30, 2.4), orientation="horizontal")
    cb.ax.tick_params(labelsize=5, length=2, pad=1)
    cb.set_label("coefficient of variation of event frequency", fontsize=5.5, labelpad=1)

    y_zon = ZON_Y
    axh = axmm(16, y_zon, 72, ZON_H)
    axi = axmm(16 + 72 + 22, y_zon, 66, ZON_H)
    for n in names:
        g = registry[n].group
        lw, z, col = (1.6, 5, "black") if n == base else (0.8, 3, GROUP_COLORS[g])
        axh.plot(res["lat"], 100 * res["zonal"][n], color=col, lw=lw, zorder=z, alpha=1 if n == base else 0.85)
        axi.plot(res["years"], res["cum"][n].values, color=col, lw=lw, zorder=z, alpha=1 if n == base else 0.85)
    axh.set_xlabel("Latitude (°N)"); axh.set_ylabel("Share of event days per\nlatitude row (%)")
    axi.set_xlabel("Year"); axi.set_ylabel("Cumulative global heat volume\n(fraction of baseline total)")
    axh.set_xlim(-60, 85)
    axi.axhline(1, color="0.7", lw=0.5, ls=":")
    for ax in (axh, axi):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(lw=0.3, color="0.9")
    gh = [Line2D([], [], color=GROUP_COLORS[g], lw=1.2, label=GROUP_TITLES[g])
          for g in GROUP_ORDER if any(registry[n].group == g for n in names)]
    axi.legend(handles=gh, loc="upper left", fontsize=5.5, labelspacing=0.3)
    for ax, letter in zip([axf, axg, axh, axi], "fghi"):
        pos = ax.get_position()
        fig.text(pos.x0 - (0.012 if letter in "fg" else 0.075), pos.y1 + (0.014 if letter in "fg" else 0.008),
                 letter, fontsize=9, fontweight="bold", va="bottom", ha="left")
    if savepath:
        for ext in ("png", "pdf"):
            fig.savefig(f"{savepath}.{ext}", dpi=300 if ext == "png" else None)
    return fig


def plot_figure(res, registry, width_mm=180, savepath=None, baseline_note=True):
    """Supplementary figure, 5 panels in two rows (layout set in millimetres, final width 180 mm).
    Row 1 (one row per scenario, shared by all three panels):
        a  events per year          b  EM-DAT events detected          c  trend in annual heat volume per continent
    Row 2:
        d  variation in heatwave number across scenarios (map)          e  cumulative global heat volume
    Dot panels show three minimum durations per scenario (open circle none, filled circle 3 d, diamond 5 d);
    the heat map and the map use the default minimum of the paper (res['default_min'])."""
    with mpl.rc_context(RC_LARGE):
        return _plot_figure(res, registry, width_mm, savepath, baseline_note)


def _plot_figure(res, registry, width_mm, savepath, baseline_note):
    from matplotlib.lines import Line2D
    tab, names, cols = res["table"], res["names"], res["cols"]
    base, dmin = res["base"], res["default_min"]

    rows = []
    for g in GROUP_ORDER:
        sel = [n for n in names if registry[n].group == g]
        if sel:
            if g != "baseline":
                t = HEADER_BREAK.get(g, GROUP_TITLES[g])
                rows.append(("hdr", t, g))
                rows += [("gap", "", g)] * (t.count("\n"))      # one extra row per extra header line
            rows += [("sc", n, g) for n in sel]
    ny = len(rows)
    ycen = -np.arange(ny)

    # ---- geometry (mm; y from the bottom of the figure, built from the bottom up) ------------------
    W = width_mm
    ROW_H, TITLE_H, TOP_MARGIN = 4.7, 12.0, 3.0
    top_h = ny * ROW_H
    MAPW = 88.0
    MAPH = MAPW / 1.972                              # Robinson: width / height
    R2_Y, R2_TITLE = 16.5, 9.0                       # bottom of row 2, height reserved for its titles
    CB_Y = 8.5                                       # colour bar of the map (label sits below it)
    XLAB_H = 17.0                                    # tick labels + axis label under row 1
    y_top_bot = R2_Y + MAPH + R2_TITLE + 4.0 + XLAB_H + 12.0 + (8.0 if baseline_note else 0.0)
    H = y_top_bot + top_h + TITLE_H + TOP_MARGIN
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))

    def axmm(x0, y0, w, h, **kw):
        return fig.add_axes([x0 / W, y0 / H, w / W, h / H], **kw)

    xs, widths, x0s = 41.0, [31.0, 31.0, 62.0], [41.0, 76.0, 115.0]
    axs = [axmm(x0s[i], y_top_bot, widths[i], top_h) for i in range(3)]
    sc_y = [y for (k, *_), y in zip(rows, ycen) if k == "sc"]
    for ax in axs:
        ax.set_ylim(-(ny - 1) - 0.5, 0.5)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].set_yticks(sc_y)
    axs[0].set_yticklabels([registry[n].pretty for (k, n, g) in rows if k == "sc"])
    axs[1].set_yticks(sc_y); axs[1].set_yticklabels([])
    axs[2].set_yticks([])
    for ax in axs[:2]:
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=2)
        ax.grid(axis="y", lw=0.3, color="0.9", zorder=0)
    for ax in axs:                                        # light band behind the baseline row
        for (k, n, g), y in zip(rows, ycen):
            if k == "sc" and n == base:
                ax.axhspan(y - 0.5, y + 0.5, color="0.93", zorder=0, lw=0)
    for i, ((k, t, g), y) in enumerate(zip(rows, ycen)):  # group headers, left-aligned at the figure margin
        if k == "hdr":
            nl = t.count("\n") + 1
            fig.text(2.0 / W, (y_top_bot + top_h - (i + nl / 2) * ROW_H) / H, t, ha="left", va="center",
                     fontsize=8.5, fontweight="bold", color=GROUP_COLORS[g],
                     bbox=dict(fc="white", ec="none", pad=0.6), zorder=10)

    def dots(ax, col, xlabel, title):
        for (k, n, g), y in zip(rows, ycen):
            if k != "sc":
                continue
            xv = [tab.loc[(n, m), col] for m in MIN_ORDER]
            ax.hlines(y, np.nanmin(xv), np.nanmax(xv), color=GROUP_COLORS[g], lw=1.1, alpha=0.45, zorder=2)
            for m, x in zip(MIN_ORDER, xv):
                kw = dict(MIN_MARKERS[m])
                ax.plot(x, y, ls="none", ms=4.2, mec=GROUP_COLORS[g], mfc=kw.pop("mfc", GROUP_COLORS[g]),
                        mew=1.0, zorder=3, **kw)
        ax.axvline(tab.loc[(base, dmin), col], color="0.35", lw=0.8, ls="--", zorder=1)
        ax.set_xlabel(xlabel)
        ax.set_title(title, pad=3)
        ax.grid(axis="x", lw=0.3, color="0.85", zorder=0)
        ax.margins(x=0.08)
        ax.tick_params(axis="x", length=2.5, pad=1.5)

    dots(axs[0], "events_per_year", "events per year\n(excl. Antarctica)", "Number of\nevents")
    dots(axs[1], "emdat_rate", "events detected (%)", "Detection of\nEM-DAT events")

    # ---- c: trend heat map -----------------------------------------------------------------------
    M = np.full((ny, len(cols)), np.nan)
    P = np.full_like(M, np.nan)
    for i, (k, n, g) in enumerate(rows):
        if k == "sc":
            for j, c in enumerate(cols):
                M[i, j], P[i, j] = tab.loc[(n, dmin), f"trend_{c}"], tab.loc[(n, dmin), f"p_{c}"]
    vmax = max(float(np.nanmax(np.abs(M))), 1.0)
    norm = mpl.colors.Normalize(vmin=0, vmax=vmax)
    cm = plt.get_cmap("YlOrBr").copy()
    cm.set_bad("white")
    ax = axs[2]
    im = ax.imshow(np.ma.masked_invalid(M), aspect="auto", cmap=cm, norm=norm,
                   extent=(0, len(cols), -(ny - 1) - 0.5, 0.5), interpolation="nearest")
    for i in range(ny):
        for j in range(len(cols)):
            if np.isfinite(M[i, j]):
                r, g_, b_, _ = cm(norm(M[i, j]))
                tc = "white" if 0.299 * r + 0.587 * g_ + 0.114 * b_ < 0.45 else "black"
                ax.text(j + 0.5, -i, f"{M[i, j]:+.0f}" + ("*" if P[i, j] < 0.05 else ""),
                        ha="center", va="center", fontsize=6.4, color=tc)
    ax.set_xticks(np.arange(len(cols)) + 0.5)
    ax.set_xticklabels([c.replace("North ", "N. ").replace("South ", "S. ") for c in cols],
                       rotation=60, ha="right", rotation_mode="anchor")
    ax.tick_params(axis="x", length=2.5, pad=1.5)
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.set_title(f"Trend in annual {'total' if res['hv_stat'] == 'sum' else 'mean'}\nheat volume", pad=3)
    cb = plt.colorbar(im, cax=axmm(x0s[2] + 8, y_top_bot - XLAB_H - 4, widths[2] - 16, 2.6), orientation="horizontal")
    cb.ax.tick_params(labelsize=7.5, length=2, pad=1)
    cb.set_label("% per decade   (* p < 0.05)", fontsize=8, labelpad=1.5)
    cb.ax.minorticks_off()

    # marker legend under a and b
    h = [Line2D([], [], ls="none", ms=4.2, mec="0.2", mew=1.0, mfc=kw.get("mfc", "0.2"), marker=kw["marker"],
                label=("no minimum duration" if m == "none" else f"minimum {m}")) for m, kw in MIN_MARKERS.items()]
    h.append(Line2D([], [], color="0.35", lw=0.8, ls="--", label="baseline (3 d minimum)"))
    fig.legend(handles=h, loc="upper left", ncol=2, bbox_to_anchor=(3.0 / W, (y_top_bot - 15.5) / H),
               fontsize=8, handletextpad=0.4, columnspacing=1.4, borderaxespad=0, labelspacing=0.35)
    if baseline_note:
        fig.text(3.0 / W, (y_top_bot - 27.0) / H,
                 "Baseline design: annual P90, DOY P95, majority-filter neighbourhood 3×3×3\n"
                 "(time × lat × lon), majority fraction 60 %, footprint restoration 2 cells/days",
                 ha="left", va="top", fontsize=7.5, color="0.2", linespacing=1.25)

    # ---- row 2 -------------------------------------------------------------------------------------
    lon, lat = res["lon"], res["lat"]
    axg, trg = _map_axes_mm(fig, axmm, 4.0, R2_Y, MAPW, MAPH)
    fin = np.isfinite(res["map_cv"])
    im = _draw_map(axg, trg, lon, lat, res["map_cv"], cmap="PuBu", vmin=0,
                   vmax=np.nanpercentile(res["map_cv"], 98) if fin.any() else 1)
    axg.set_title("Variation in heatwave numbers \n across detection designs", pad=3)
    cb = fig.colorbar(im, cax=axmm(4.0 + 14, CB_Y, MAPW - 28, 2.4), orientation="horizontal")
    cb.ax.tick_params(labelsize=7.5, length=2, pad=1)
    cb.set_label("coefficient of variation (SD / mean)", fontsize=8, labelpad=1.5)

    axi = axmm(112.0, R2_Y, 64.0, MAPH)
    for n in names:
        g = registry[n].group
        lw, z, col = (1.8, 5, "black") if n == base else (1.0, 3, GROUP_COLORS[g])
        axi.plot(res["years"], res["cum"][n].values, color=col, lw=lw, zorder=z, alpha=1 if n == base else 0.85)
    axi.set_xlabel("Year")
    axi.set_ylabel("Fraction of baseline total", labelpad=2)
    axi.set_title("Cumulative global heat volume", pad=3)
    axi.axhline(1, color="0.7", lw=0.6, ls=":")
    axi.spines[["top", "right"]].set_visible(False)
    axi.grid(lw=0.3, color="0.9")
    axi.tick_params(length=2.5, pad=1.5)
    gh = [Line2D([], [], color=GROUP_COLORS[g], lw=1.6, label=GROUP_SHORT[g])
          for g in GROUP_ORDER if any(registry[n].group == g for n in names)]
    axi.legend(handles=gh, loc="upper left", fontsize=7.5, labelspacing=0.25, handlelength=1.4,
               frameon=True, facecolor="white", edgecolor="none", framealpha=0.9, borderpad=0.3)

    # ---- panel letters (consecutive a-e) -------------------------------------------------------------
    y_l1 = (y_top_bot + top_h + TITLE_H - 3.0) / H
    y_l2 = (R2_Y + MAPH + R2_TITLE - 3.0) / H
    for letter, x_mm, y in [("a", 1.5, y_l1), ("b", x0s[1] - 3.0, y_l1), ("c", x0s[2] - 3.0, y_l1),
                            ("d", 1.5, y_l2), ("e", 97.0, y_l2)]:
        fig.text(x_mm / W, y, letter, fontsize=12, fontweight="bold", va="bottom", ha="left")
    if savepath:
        for ext in ("png", "pdf"):
            fig.savefig(f"{savepath}.{ext}", dpi=300 if ext == "png" else None)
    return fig


def _map_axes_mm(fig, axmm, x0, y0, w, h):
    try:
        import cartopy.crs as ccrs
        ax = axmm(x0, y0, w, h, projection=ccrs.Robinson())
        return ax, ccrs.PlateCarree()
    except Exception:                                     # noqa: BLE001
        return axmm(x0, y0, w, h), None


def plot_cumulative_by_continent(res, registry):
    """extra diagnostic (not the supplementary figure): cumulative HV per continent, all scenarios."""
    mpl.rcParams.update(RC)
    cols = res["cols"]
    nc = 4
    nr = int(np.ceil(len(cols) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(7.1, 1.7 * nr), squeeze=False, sharex=True)
    for ax, c in zip(axs.ravel(), cols):
        base_total = res["cum_c"][res["base"]][c].iloc[-1]
        for n in res["names"]:
            g = registry[n].group
            ax.plot(res["years"], res["cum_c"][n][c] / base_total,
                    color="black" if n == res["base"] else GROUP_COLORS[g],
                    lw=1.5 if n == res["base"] else 0.7, alpha=1 if n == res["base"] else 0.8)
        ax.set_title(c, fontsize=7)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axs.ravel()[len(cols):]:
        ax.axis("off")
    fig.supylabel("Cumulative heat volume (fraction of the baseline's total)", fontsize=7)
    fig.tight_layout()
    return fig
