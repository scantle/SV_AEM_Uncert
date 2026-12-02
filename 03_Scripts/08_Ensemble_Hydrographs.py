import matplotlib
matplotlib.use('TkAgg')
import os
import sys
from pathlib import Path
import project_paths as paths
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import seaborn as sns
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import r2_score
import geopandas as gpd

#----------------------------------------------------------------------------------------------------------------------#
# Setup
#----------------------------------------------------------------------------------------------------------------------#

data_dir = paths.DERIVED_DIR

# Optional arguments: run folder, obs ensemble file name, comma-separated well list (default: all wells)
#   pixi run python 03_Scripts/08_Ensemble_Hydrographs.py <run_dir> svihm_ies.0.obs.csv M2,G40
f_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else paths.run_dir('06_wtfx')
obs_file = f_dir / (sys.argv[2] if len(sys.argv) > 2 else "svihm_ies.3.obs.csv")
well_subset = [w.strip().upper() for w in sys.argv[3].split(',')] if len(sys.argv) > 3 else None

# Extract iteration number...
iter = obs_file.name.split('.')[1]

# Batch folders from launch_ies.py keep results in <batch>/manager
run_name = f_dir.parent.name if f_dir.name == 'manager' else f_dir.name
plt_dir = paths.PLOT_DIR / f'{run_name}_iter{iter}'
hds_plot_dir = plt_dir / 'hds_plots'
hds_plot_dir.mkdir(parents=True, exist_ok=True)

head_obs_file = data_dir / 'head_obs_master.csv'
str_obs_file = data_dir / 'streamflow_obs_std.csv'

# Stream gauge cells (row, col, 1-based; SFR gage reaches in SVIHM.gag) and model grid for the locator maps
GAUGES = {'FJ':  (61, 10, 'Fort Jones (USGS)'),
          'SCK': (73, 29, 'Lower Shackleford Creek (DWR)'),
          'AS':  (133, 129, 'Above Serpa Lane (RCD)'),
          'BY':  (280, 129, 'Below Youngs Dam (RCD)')}
xoff, yoff, nrow, dx = 499977.0, 4571330.0, 440, 100.0
domain_shp = paths.GIS_DIR / 'Model_Domain_20180222.shp'
sfr_shp = paths.GIS_DIR / 'sfr_properties.shp'
n_members = 30   # ensemble members drawn as thin lines on the streamflow plots

plt.ioff()  # faster

# Plot settings
plt.rcParams.update({
    "font.family": "Bahnschrift",
    "axes.grid": True,
    "grid.color": "0.85",
    "grid.linewidth": 0.6,
    "grid.linestyle": "-",
    "grid.alpha": 0.8,
    "axes.axisbelow": True,
    "figure.dpi": 300,
    "axes.unicode_minus": False,    # Bahnschrift has no unicode minus glyph
})

#----------------------------------------------------------------------------------------------------------------------#
# Functions
#----------------------------------------------------------------------------------------------------------------------#

def cell_xy(r, c):
    """Cell center (UTM) from 1-based row, col"""
    return xoff + (c - 0.5) * dx, yoff + nrow * dx - (r - 0.5) * dx

#----------------------------------------------------------------------------------------------------------------------#

def gauge_locator(fig, rect, x, y):
    """Small model-domain map with the stream network and the gauge marked"""
    ax = fig.add_axes(rect)
    domain.boundary.plot(ax=ax, color='0.4', lw=0.6)
    sfr.plot(ax=ax, color='C0', lw=0, alpha=0.6)
    ax.scatter([x], [y], s=60, marker='*', color='C3', edgecolor='k', lw=0.5, zorder=5)
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel('')
    ax.set_ylabel('')
    ax.grid(False)
    ax.set_facecolor('white')
    return ax

#----------------------------------------------------------------------------------------------------------------------#

def ensemble_bands(ax, x, m):
    """5-95% and 25-75% bands, a sample of members and the median. Returns the 5/25/50/75/95 percentiles."""
    q = np.nanpercentile(m, [5, 25, 50, 75, 95], axis=0)
    ax.fill_between(x, q[0], q[4], color='0.85', lw=0, label='ensemble 5-95%')
    ax.fill_between(x, q[1], q[3], color='0.7', lw=0, label='ensemble 25-75%')
    for r in m.index[np.random.default_rng(0).permutation(len(m))[:n_members]]:
        ax.plot(x, m.loc[r].values, color='0.5', lw=0.3, alpha=0.5)
    ax.plot(x, q[2], color='0.25', lw=1.0, label='ensemble median')
    return q

#----------------------------------------------------------------------------------------------------------------------#

def parse_daily_date_from_obsnme(obsnme: str):
    """
    Expect patterns like 'FJ_19901001', 'AS_20050715', or 7-day blocks 'FJ_w19901001'.
    Takes the substring after the first '_' and parses YYYYMMDD.
    """
    try:
        date_part = obsnme.split("_", 1)[1].lstrip("w")
        # daily flows are stored as YYYYMMDD
        return pd.to_datetime(date_part, format="%Y%m%d")
    except Exception:
        return pd.NaT

#----------------------------------------------------------------------------------------------------------------------#

def parse_monthly_date(obsnme):
    # e.g., "FJ_1990-10_VOL"
    try:
        return pd.to_datetime(obsnme.split("_")[1], format="%Y-%m")
    except:
        return pd.NaT

#----------------------------------------------------------------------------------------------------------------------#

def parse_yearly_date(obsnme):
    # e.g., "FJ_1991_VOL"
    try:
        return pd.to_datetime(obsnme.split("_")[1], format="%Y")
    except:
        return pd.NaT


#----------------------------------------------------------------------------------------------------------------------#
# Load Data
#----------------------------------------------------------------------------------------------------------------------#

# Observed data sets with observations & std deviations
head_obs = pd.read_csv(head_obs_file)
head_obs["date"] = pd.to_datetime(head_obs["date"])
str_obs = pd.read_csv(str_obs_file)

# Model domain and stream network for the gauge locator maps
domain = gpd.read_file(domain_shp)
sfr = gpd.read_file(sfr_shp).set_crs(domain.crs, allow_override=True)

# PEST iteration results
run_results = pd.read_csv(obs_file, dtype={"real_name": str}, index_col=['real_name'])

# Make column names case-insensitive
run_results.columns = run_results.columns.str.lower()
str_obs["obsnme_lower"] = str_obs["obsnme"].str.lower()
head_obs["obsnme_lower"] = head_obs["obsnme"].str.lower()


# Little trick to get FJ streamflow into two groups for better plots

# Split FJ daily flows at Oct 1, 2010
mask_fj = str_obs["obsgnme"] == "str_FJ"

# Extract date from obsnme (YYYYMMDD)
# (Safe here because only daily FJ records are in str_FJ)
str_obs.loc[mask_fj, "date_tmp"] = pd.to_datetime(
    str_obs.loc[mask_fj, "obsnme"].str.split("_").str[1],
    format="%Y%m%d"
)

# Split into two pseudo-groups
# cutoff = pd.Timestamp("2010-10-01")
# str_obs.loc[mask_fj & (str_obs["date_tmp"] < cutoff),  "obsgnme"] = "str_FJ_pre2010"
# str_obs.loc[mask_fj & (str_obs["date_tmp"] >= cutoff), "obsgnme"] = "str_FJ_post2010"

# Cleanup temp column
str_obs.drop(columns=["date_tmp"], inplace=True)

# A little reporting because it's hard to read through these files
print(f"HDS R2: {run_results.loc['base','r2_heads']}")
print(f"FJ lNSE: {run_results.loc['base','fj_nse']} lkge: {run_results.loc['base','fj_kge']}")
print(f"AS lNSE: {run_results.loc['base','as_nse']} lkge: {run_results.loc['base','as_kge']}")
print(f"BY lNSE: {run_results.loc['base','by_nse']} lkge: {run_results.loc['base','by_kge']}")
print(f"SK lNSE: {run_results.loc['base','sck_nse']} lkge: {run_results.loc['base','sck_kge']}")

#----------------------------------------------------------------------------------------------------------------------#
# Plot streamflow gauges (with locator map)
#----------------------------------------------------------------------------------------------------------------------#

# One figure per gauge: 7-day targets (daily targets for older runs) with the ensemble as 5-95% / 25-75% bands, the
# median, a sample of members and the base, observed daily flow behind, and the per-target bias (sim - obs, log10)
for gid, (r, c, label) in tqdm(GAUGES.items(), desc='Gauge:'):
    tgt = str_obs[(str_obs['obsgnme'] == f'str7d_{gid}') & str_obs['obsnme_lower'].isin(run_results.columns)].copy()
    if tgt.empty:
        tgt = str_obs[(str_obs['obsgnme'] == f'str_{gid}') & str_obs['obsnme_lower'].isin(run_results.columns)].copy()
    if tgt.empty:
        print(f'[WARN] No matching streamflow obs in run_results for {gid}')
        continue
    daily = str_obs[str_obs['obsgnme'] == f'str_{gid}'].copy()
    for df in [tgt, daily]:
        df['date'] = df['obsnme'].apply(parse_daily_date_from_obsnme)
    tgt = tgt.dropna(subset=['date']).sort_values('date')
    daily = daily.dropna(subset=['date']).sort_values('date')

    x = tgt['date'].values
    y_obs = 10 ** tgt['obsval'].values
    wt = tgt['weight'].values > 0
    sim = run_results[tgt['obsnme_lower']]
    base_sim = sim.loc['base'] if 'base' in sim.index else None
    ens_sim = sim.drop(index='base', errors='ignore')

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), gridspec_kw={'height_ratios': [3, 1.3]})
    ax = axes[0]
    ax.plot(daily['date'], 10 ** daily['obsval'], color='C0', lw=0.4, alpha=0.4, label='observed daily')
    q = ensemble_bands(ax, x, 10 ** ens_sim)
    if base_sim is not None:
        ax.plot(x, 10 ** base_sim.values, 'k-', lw=1.2, label='base realization')
    ax.plot(x[wt], y_obs[wt], 'o', ms=3, color='C0', label='observed target')
    if (~wt).any():
        ax.plot(x[~wt], y_obs[~wt], 'o', ms=3, mfc='none', mec='C0', label='observed target (zero weight)')
    lo, hi = np.nanmin([q[0].min(), y_obs.min()]), np.nanmax([q[4].max(), y_obs.max()])
    ax.set_yscale('log')
    ax.set_ylim(lo / 1.5, hi * 1.5)
    ax.set_xlim(x.min(), x.max())
    ax.set_ylabel('Streamflow (m³/d)')
    ax.set_title(f'{gid} - {label}', loc='left')
    ax.legend(loc='lower left', fontsize=8, ncol=4)

    # Bias panel
    b = ens_sim - tgt['obsval'].values
    axb = axes[1]
    axb.axhline(0, color='k', lw=0.8)
    axb.fill_between(x, b.quantile(.05).values, b.quantile(.95).values, color='0.85', lw=0)
    axb.plot(x, b.median().values, '.', ms=3, color='C3')
    axb.set_xlim(ax.get_xlim())
    axb.set_ylabel('Sim - obs (log10)')
    axb.set_title('Ensemble median bias per target (5-95% shaded)', loc='left', fontsize=10)

    gx, gy = cell_xy(r, c)
    gauge_locator(fig, [0.915, 0.62, 0.16, 0.30], gx, gy)
    out = plt_dir / f'streamflow_{gid}_ensemble.png'
    fig.savefig(out, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {out}')

#------------------------------------------------------------#
# Volume groups
#------------------------------------------------------------#

vol_groups = [g for g in str_obs["obsgnme"].unique() if str(g).startswith("vol_")]

for g in vol_groups:
    sub = str_obs.loc[str_obs["obsgnme"] == g].copy()

    if g == "vol_FJ_month":
        sub["date"] = sub["obsnme"].apply(parse_monthly_date)
    elif g == "vol_FJ_year":
        sub["date"] = sub["obsnme"].apply(parse_yearly_date)
    else:
        print(f"[WARN] no parser for group {g}")
        continue

    sub = sub.dropna(subset=["date"])
    sub = sub.sort_values("date")

    # Match to simulation columns
    obs_cols = sorted(set(sub["obsnme_lower"]) & set(run_results.columns))
    if len(obs_cols) == 0:
        print(f"[WARN] no matching obs in run_results for {g}")
        continue

    sub = sub[sub["obsnme_lower"].isin(obs_cols)]
    obs_cols = sub["obsnme_lower"].tolist()  # preserve date order

    sim = run_results[obs_cols]

    # Observations
    x = sub["date"].values
    y_obs = sub["obsval"].values
    y_std = sub["standard_deviation"].values
    y_hi = y_obs + 1*y_std
    y_lo = y_obs - 1*y_std

    # Base vs ensemble
    if "base" in sim.index:
        base_sim = sim.loc["base"].values
        ens_sim = sim.drop(index="base")
    else:
        base_sim = None
        ens_sim = sim

    n_ens = ens_sim.shape[0]

    # Plot
    fig, ax = plt.subplots(figsize=(12,8))

    # All ensemble members
    for _, row in ens_sim.iterrows():
        ax.plot(x, row.values, color="0.7", lw=0.5, alpha=0.5)
    if n_ens > 0:
        ax.plot([], [], color="0.7", lw=0.5, alpha=0.5, label=f"ensemble (n={n_ens})")

    # Base member
    if base_sim is not None:
        ax.plot(x, base_sim, "k-", lw=2, label="base realization")

    # Observed
    ax.plot(x, y_obs, "C0-", lw=2, label="observed")

    # ±1σ
    #ax.plot(x, y_hi, "C0--", lw=1, alpha=0.8, label="+1σ")
    #ax.plot(x, y_lo, "C0--", lw=1, alpha=0.8, label="-1σ")

    ax.set_xlim(x.min(), x.max())
    ax.margins(x=0)

    ax.set_title(f"Volume Group: {g}")
    ax.set_ylabel("Volume (same units as obsval)")
    ax.set_xlabel("Date")
    ax.legend()
    fig.autofmt_xdate()
    plt.tight_layout()

    out = plt_dir / f"{g}_ensemble_volume.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)

    print(f"Saved {out}")

#----------------------------------------------------------------------------------------------------------------------#
# Plot heads
#----------------------------------------------------------------------------------------------------------------------#

# use only difference targets for time series
diff_df = head_obs.loc[head_obs["group"] == "hds_diff"].copy()
wells = sorted(diff_df["wellid"].dropna().unique())
if well_subset is not None:
    wells = [w for w in wells if str(w).upper() in well_subset]

# accumulate observed vs base simulated elevations for final scatter
scat_obs = []
scat_sim = []
scat_obs_uw = []
scat_sim_uw = []

for wid in tqdm(wells, total=len(wells), desc=f"Well:"):
    sub = diff_df.loc[diff_df["wellid"] == wid].copy()
    sub = sub.dropna(subset=["date"])
    sub = sub.sort_values("date")

    # match obs names to simulation columns (lowercase)
    obs_cols = sorted(set(sub["obsnme_lower"]) & set(run_results.columns))
    if len(obs_cols) == 0:
        print(f"[WARN] no matching hds_diff obs in run_results for well {wid}")
        continue

    sub = sub[sub["obsnme_lower"].isin(obs_cols)]
    obs_cols = sub["obsnme_lower"].tolist()  # preserve time order

    sim_diff = run_results[obs_cols]

    x = sub["date"].values
    y_obs_diff = sub["obval"].values
    y_std_diff = sub["stdev"].values
    w_obs = sub["weight"].values

    # ±1σ bands for differences
    y_hi_diff = y_obs_diff + 1.0 * y_std_diff
    y_lo_diff = y_obs_diff - 1.0 * y_std_diff

    # base vs ensemble for differences
    if "base" in sim_diff.index:
        base_diff = sim_diff.loc["base"].values
        ens_diff = sim_diff.drop(index="base")
    else:
        base_diff = None
        ens_diff = sim_diff
    n_ens = ens_diff.shape[0]

    # --- get average obs + sim for this well ---

    avg_row = head_obs.loc[(head_obs["group"] == "hds_avg") & (head_obs["wellid"] == wid)]
    if len(avg_row) == 0:
        print(f"[WARN] no hds_avg row for well {wid}")
        continue
    avg_row = avg_row.iloc[0]

    avg_val = avg_row["obval"]
    avg_std = avg_row["stdev"]
    avg_name = avg_row["obsnme"].lower()

    if avg_name not in run_results.columns:
        print(f"[WARN] avg obs '{avg_name}' not found in run_results for well {wid}")
        continue

    sim_avg_series = run_results[avg_name]

    if "base" in sim_avg_series.index:
        base_avg = sim_avg_series.loc["base"]
        ens_avg_series = sim_avg_series.drop(index="base")
    else:
        base_avg = None
        ens_avg_series = sim_avg_series

    # --- reconstruct elevations: avg + diff ---

    # observed elevations: scalar avg + diff series
    y_obs_elev = avg_val + y_obs_diff

    # base elevation time series
    base_elev = None
    if base_diff is not None and base_avg is not None:
        base_elev = base_avg + base_diff
        mask_scatter = (w_obs > 0) & np.isfinite(y_obs_elev) & np.isfinite(base_elev)
        # weighted (used in R²)
        mask_w = (w_obs > 0) & np.isfinite(y_obs_elev) & np.isfinite(base_elev)
        if mask_w.any():
            scat_obs.append(y_obs_elev[mask_w])
            scat_sim.append(base_elev[mask_w])
        # unweighted (plotted only)
        mask_uw = (w_obs == 0) & np.isfinite(y_obs_elev) & np.isfinite(base_elev)
        if mask_uw.any():
            scat_obs_uw.append(y_obs_elev[mask_uw])
            scat_sim_uw.append(base_elev[mask_uw])

    # ensemble elevation time series
    # ens_diff and ens_avg_series share the same index
    ens_elev_dict = {}
    for rname, row in ens_diff.iterrows():
        if rname in ens_avg_series.index:
            ens_elev_dict[rname] = ens_avg_series.loc[rname] + row.values

    # --- figure with 3 axes: diff (top), elev + avg (bottom row) ---

    fig = plt.figure(figsize=(12, 8))
    gs = fig.add_gridspec(2, 2, height_ratios=[2, 2], width_ratios=[3, 1])

    ax_diff = fig.add_subplot(gs[0, :])
    ax_elev = fig.add_subplot(gs[1, 0])
    ax_avg = fig.add_subplot(gs[1, 1], sharey=ax_elev)

    # TOP: differences

    # ensemble diff
    for _, row in ens_diff.iterrows():
        ax_diff.plot(x, row.values, color="0.7", lw=0.5, alpha=0.5)
    if n_ens > 0:
        ax_diff.plot([], [], color="0.7", lw=0.5, alpha=0.5)

    # base diff
    if base_diff is not None:
        ax_diff.plot(x, base_diff, "k-", lw=2, label="base diff")

    # obs diff: filled for weight>0, hollow for weight==0
    mask_wt = w_obs > 0
    if mask_wt.any():
        ax_diff.plot(x[mask_wt], y_obs_diff[mask_wt], "o", ms=4, color="C0")
    if (~mask_wt).any():
        ax_diff.plot(x[~mask_wt], y_obs_diff[~mask_wt], "o", ms=4, mfc="none", mec="C0")

    # ±1σ bands for differences
    #ax_diff.plot(x, y_hi_diff, "C0--", lw=1, alpha=0.8, label="+1σ (diff)")
    #ax_diff.plot(x, y_lo_diff, "C0--", lw=1, alpha=0.8)

    ax_diff.set_title(f"Head differences: {wid}")
    ax_diff.set_ylabel("Head difference (m)")
    ax_diff.set_xlabel("Date")
    ax_diff.grid(alpha=0.2)

    # BOTTOM-LEFT: head elevations

    # ensemble elevations
    for rname, vals in ens_elev_dict.items():
        ax_elev.plot(x, vals, color="0.7", lw=0.5, alpha=0.5)
    if len(ens_elev_dict) > 0:
        ax_elev.plot([], [], color="0.7", lw=0.5, alpha=0.5)

    # base elevation
    if base_elev is not None:
        ax_elev.plot(x, base_elev, "k-", lw=2)

    # obs elevations
    if mask_wt.any():
        ax_elev.plot(x[mask_wt], y_obs_elev[mask_wt], "o", ms=4, color="C0")
    if (~mask_wt).any():
        ax_elev.plot(x[~mask_wt], y_obs_elev[~mask_wt], "o", ms=4, mfc="none", mec="C0")

    ax_elev.set_title(f"Head elevations: {wid}")
    ax_elev.set_ylabel("Head elevation (m)")
    ax_elev.set_xlabel("Date")
    ax_elev.grid(alpha=0.2)

    # BOTTOM-RIGHT: averages

    # arbitrary x-range for horizontal lines
    x0, x1 = 0.0, 1.0

    # ensemble avg heads
    if len(ens_avg_series) > 0:
        for val in np.atleast_1d(ens_avg_series.values):
            ax_avg.hlines(val, x0, x1, colors="0.7", lw=0.5, alpha=0.5)
        ax_avg.hlines(np.nan, x0, x1, colors="0.7", lw=0.5, alpha=0.5)

    # base avg head
    if base_avg is not None:
        ax_avg.hlines(base_avg, x0, x1, colors="k", lw=2, label="base avg")

    # observed avg + std dev (±1σ)
    ax_avg.hlines(avg_val, x0, x1, colors="C0", lw=2, label="obs avg")
    # if avg_std is not None and not np.isnan(avg_std):
    #     ax_avg.hlines(avg_val + 1*avg_std, x0, x1, colors="C0", linestyles="--", lw=1, alpha=0.8)
    #     ax_avg.hlines(avg_val - 1*avg_std, x0, x1, colors="C0", linestyles="--", lw=1, alpha=0.8)

    ax_avg.set_xlim(x0, x1)
    ax_avg.set_xticks([])
    ax_avg.set_xlabel("Head Average Target")
    ax_avg.grid(alpha=0.2)

    # shared legend
    legend_elements = [
        Line2D([0], [0], marker='o', color='C0', lw=0, markersize=5, label='obs'),
        #Line2D([0], [0], color='C0', ls="--", lw=1, label=f'obs ±1σ'),
        Line2D([0], [0], color='k', lw=2, label='base'),
        Line2D([0], [0], color='0.7', lw=1, label=f'ensembles (n={n_ens})')
    ]

    ax_diff.legend(legend_elements, ['obs', 'base', f'ensembles (n={n_ens})'],  # f'obs ±1σ'
                   loc="upper left", bbox_to_anchor=(0, 1.02), ncol=1)

    fig.autofmt_xdate()
    plt.tight_layout()

    out = hds_plot_dir / f"heads_{wid}_ensemble.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)

# ----------------------------------------------------------------------------------------------------------------------
# Final scatter: head obs vs sim (base realization), using reconstructed elevations (avg + diff)
# ----------------------------------------------------------------------------------------------------------------------

obs_all = np.concatenate(scat_obs)
sim_all = np.concatenate(scat_sim)

# R^2
r2 = r2_score(obs_all, sim_all)

fig, ax = plt.subplots(figsize=(6, 6))

if scat_obs_uw:
    obs_uw = np.concatenate(scat_obs_uw)
    sim_uw = np.concatenate(scat_sim_uw)
# ax.scatter(obs_uw, sim_uw, s=8, facecolors="none",
#            edgecolors="0.5", alpha=0.6, label="Zero-weight Observations")

ax.scatter(obs_all, sim_all, s=8, alpha=0.35, label='Head Observations')

# 1:1 line
lo = np.nanmin([obs_all.min(), sim_all.min()])
hi = np.nanmax([obs_all.max(), sim_all.max()])
ax.plot([lo, hi], [lo, hi], "k-", lw=1.0, zorder=0, label='1:1 line')

ax.set_aspect("equal", adjustable="box")
ax.set_xlim(lo, hi)
ax.set_ylim(lo, hi)
ax.margins(x=0, y=0)

ax.set_xlabel("Observed head elevation (m)")
ax.set_ylabel("Simulated head elevation (m)")
ax.set_title(f"Head Obs vs Sim (base)   $R^2$ = {r2:.3f}")

ax.legend(
   loc="upper left",
    frameon=False
)

plt.tight_layout()

#out = plt_dir / "heads_obs_vs_sim_scatter_base_wzeroweight.png"
out = plt_dir / "heads_obs_vs_sim_scatter_base.png"
fig.savefig(out, dpi=300)
plt.close(fig)
print(f"Saved {out}  (n={len(obs_all)} points)")

# ----------------------------------------------------------------------------------------------------------------------
# Residual statistics summary (for manuscript reporting)
# ----------------------------------------------------------------------------------------------------------------------

res = sim_all - obs_all
abs_res = np.abs(res)

summary = {
    "n": len(res),
    "mean_error": np.mean(res),
    "median_error": np.median(res),
    "rmse": np.sqrt(np.mean(res**2)),
    "mae": np.mean(abs_res),
    "std_error": np.std(res),
    "p05": np.percentile(res, 5),
    "p25": np.percentile(res, 25),
    "p50": np.percentile(res, 50),
    "p75": np.percentile(res, 75),
    "p95": np.percentile(res, 95),
    "max_abs_error": np.max(abs_res)
}

print("\nResidual Summary (Simulated - Observed Head Elevation)")
print("-----------------------------------------------------")
for k, v in summary.items():
    if k == "n":
        print(f"{k:>15}: {v}")
    else:
        print(f"{k:>15}: {v: .3f}")