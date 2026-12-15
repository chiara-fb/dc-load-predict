"""Statistical analysis of the hourly utilisation of the data centres selected in the config.

The raw data is 30-min; it is resampled to hourly means so that lags and
periods are expressed in hours, like the rest of the pipeline, and restricted to
the full calendar years in cfg.years. Plot styling comes from cfg.rc_params. Each analysis is
a "step" that writes one multi-panel figure (and CSVs) to --output; per-unit
metrics are collected in unit_summary.csv. Run from the repo root:

    python describe/statistical_analysis.py
"""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import PercentFormatter
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform
from statsmodels.tsa.stattools import acf, levinson_durbin
from shared.plot import build_palette, group_legend, heatmap_with_side_bars
from shared.select import load_sample_data



def partial_autocorr(s: pd.Series, max_lag: int) -> np.ndarray:
    """Partial autocorrelation (Yule-Walker, via Levinson-Durbin) at lags 0..max_lag; NaN for a constant series."""
    x = s.loc[s.first_valid_index(): s.last_valid_index()].interpolate(limit_area="inside").to_numpy()
    if np.ptp(x) == 0:
        return np.full(max_lag + 1, np.nan)
    return levinson_durbin(acf(x, nlags=max_lag, fft=True), nlags=max_lag, isacov=True).pacf


def distribution(df: pd.DataFrame, meta: pd.DataFrame, palette: dict, hue:str,
                 figsize: tuple[float, float] = (16, 12)) -> tuple[plt.Figure, pd.DataFrame]:
    """How much each data centre is used, ranked, plus histograms by hue (Type or Voltage)."""

    
    markers = {"Co-located": "s", "Enterprise": "d", 
               "Extra-High": "s", "High": "d", "Low": "o"} 
    mask_cat = "Voltage" if hue == "Type" else "Type"
    
    q = df.quantile([0, 0.05, 0.25, 0.5, 0.75, 0.95, 1]).T

    mean, std, n_obs = df.mean(), df.std(), df.notna().sum()
    stats = pd.DataFrame({
        "values": n_obs,
        "median": q[0.5],
        "std": std,
        "cv": std / mean,
        "min": q[0],
        "p05": q[0.05],
        "p95": q[0.95],
        "max": q[1],
        "load_factor": mean / q[1],
        "zero_share": (df == 0).sum() / n_obs,
        "over_one_share": (df > 1).sum() / n_obs,
    })
    
    # order = q[0.5].sort_values().index
    order = q[1].sort_values().index # change to sort by peak utilisation instead of median utilisation
    x = np.arange(len(order))
    
    mask_series = meta.loc[order, mask_cat]
    colors = meta.loc[order, hue].map(palette[hue])
    fig, ax = plt.subplots(1, figsize=figsize)
    # ax.fill_between(x, q.loc[order, 0.25], q.loc[order, 0.75], color="#666666", alpha=0.4, label="IQR (25-75%)")
    ax.vlines(x, mean.loc[order], q.loc[order, 1], color="#666666", alpha=0.4, label="Peak-to-average") # changed to represent peak-to-average range 

    cat_legend = [Patch(color="none", label=mask_cat)]
    
    for cat in mask_series.unique():
        mask = mask_series == cat
        ax.scatter(x[mask], q.loc[order, 1][mask], 
                    # x[mask], q.loc[order, 0.5][mask], 
                    c=colors[mask], marker=markers[cat], 
                    s=100, zorder=3, edgecolor="white", linewidth=0.4)
        # ax.scatter(x[mask], mean.loc[order][mask], 
        #            c="#666666", marker=markers[cat], 
        #            s=100, zorder=3, edgecolor="white", linewidth=0.4)
        cat_legend.append(Line2D([], [], color="black", marker=markers[cat], linestyle="none", label=cat))

    # max_val = q.loc[order[-1], 1]
    avg_val = q[1].mean()  # Calculate the average of the peak values
    ax.axhline(avg_val, color="black", linewidth=2, linestyle=":")
    ax.annotate(f"Average peak usage: {avg_val:.0%}",
                xy=(0.01, avg_val), xycoords=("axes fraction", "data"),
                xytext=(0, 4), textcoords="offset points",      # 4 pt above the line
                fontsize="small", ha="left", va="bottom")

    ax.set(ylabel="Share of connection capacity", ylim=(0, 1.05), yticks=np.arange(0, 1.1, 0.2),
           xlabel="Data centres (sorted by peak usage)", xticks=[])
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))   # 0.2 -> "20%"
    fig.suptitle(f"Data centres ranked by peak usage (2023-25)")
    rang = ax.get_legend_handles_labels()[0]
    handles = group_legend(palette, hue) + cat_legend + rang
    ax.legend(handles=handles, fontsize="small", ncol=2, loc="lower left", bbox_to_anchor=(0.01, 0.99), frameon=False)

    fig.tight_layout()

    return fig, stats


def overview(df: pd.DataFrame, meta: pd.DataFrame, palette: dict) -> tuple[plt.Figure, pd.DataFrame]:
    """01 - every data centre over time (weekly mean)."""
    stats = df.mean()
    order = stats.sort_values(ascending=False).index
    
    weekly = df.resample("W").mean()
    data = weekly[order].T.to_numpy()
    fig = plt.figure(figsize=(14, 14))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[40, 1], wspace=0.03)
    ax = heatmap_with_side_bars(fig, gs[0], meta, palette, order)
    x0, x1 = mdates.date2num(weekly.index[[0, -1]])
    cmap = plt.get_cmap("mako_r").copy()
    cmap.set_bad("#e6e6e6")
    im = ax.imshow(
        np.ma.masked_invalid(data), aspect="auto", cmap=cmap, interpolation="nearest",
        vmin=0, vmax=1, extent=[x0, x1, len(order), 0],
    )
    ax.xaxis_date()
    ax.set_yticks([])
    ax.grid(False)
    ax.set_title("Weekly mean utilisation factor")
    fig.colorbar(im, cax=fig.add_subplot(gs[1]), label="Utilisation factor")
    handles = group_legend(palette)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.02), fontsize="small", ncol=len(handles), frameon=False)
    
    return fig, stats



def correlation(df: pd.DataFrame, meta: pd.DataFrame, palette: dict) -> tuple[plt.Figure, pd.DataFrame]:
    """03 - pairwise (Pearson) correlation between hourly series."""
    corr = df.corr(min_periods=24 * 90)
    corr[np.eye(len(corr), dtype=bool)] = np.nan
    
    stats = pd.DataFrame({
        "mean_corr": corr.mean(),
        "highest_corr_unit":  corr.idxmax(),
        "lowest_corr_unit": corr.idxmin()
    })

    link = linkage(squareform(1 - corr.fillna(0).to_numpy(), checks=False), "average")
    colors = pd.DataFrame({c: meta.loc[corr.index, c].map(palette[c]) for c in ("Type", "Voltage")})
    g = sns.clustermap(
        corr, row_linkage=link, col_linkage=link, row_colors=colors, col_colors=colors,
        cmap="vlag", center=0, vmin=-1, vmax=1, figsize=(15, 15),
        xticklabels=True, yticklabels=True, cbar_pos=(0.03, 0.78, 0.02, 0.09),
    )
    g.ax_heatmap.set_facecolor("#868686")  # NaN cells (diagonal) are not drawn, so they show the background
    g.ax_heatmap.tick_params(labelsize="xx-small")
    g.ax_heatmap.grid(False)
    g.figure.suptitle("Correlation of hourly time series", y=1.0)
    g.figure.legend(handles=group_legend(palette), loc="upper left", fontsize="small", frameon=False)
    
    return g.figure, stats


def partial_autocorrelation(df: pd.DataFrame, meta: pd.DataFrame, palette: dict, hue:str) -> tuple[plt.Figure, pd.DataFrame]:
    """Partial autocorrelation of each data centre for up to 2 weeks."""

    pacf = pd.DataFrame(
        {u: partial_autocorr(s, 24*7*2) for u, s in df.items()},
        index=pd.RangeIndex(24*7*2 + 1, name="lag_hours"),
    )
    
    stats = pd.DataFrame({
        f"pacf_{lag}": pacf.loc[lag]
        for lag in (2, 24, 168)    
    })

    # fig, ax = plt.subplots(figsize=(16, 17))
    fig, ax = plt.subplots(figsize=(16, 12))
    lags = pacf.index[1:]
    for cat, color in palette[hue].items():
        mask = meta[hue] == cat
        block = pacf.loc[1:, mask]
        ax.fill_between(lags, block.quantile(0.25, axis=1), block.quantile(0.75, axis=1), color=color, alpha=0.2)
        ax.plot(lags, block.median(axis=1), color=color, linewidth=1.6)
    for lag in range(24, 24*7*2 + 1, 24):
        ax.axvline(lag, color="#888888", linewidth=1.2 if lag % 168 == 0 else 0.5, linestyle=":")
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_xticks(range(0, 24*7*2 + 1, 24))
    ax.set_xlim(0, 24*7*2)
    # ax.set_ylim(-0.4, 1.05)
    ax.set_xlabel("Hour lags")
    ax.set_ylabel("Partial autocorrelation")
    ax.set_title("Partial autocorrelation of utilisation factor")
    ax.legend(handles=group_legend(palette, hue))

    return fig, stats            
    


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=str, default="input/config.yaml")
    parser.add_argument("--data", type=str, default="input/raw/ukpn-data-centre-demand-profiles.parquet")
    parser.add_argument("--output-dir", type=str, default="output/statistics")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(Path(args.config), "r") as f:
        cfg = SimpleNamespace(**yaml.safe_load(f))
        
    data_path = Path(getattr(cfg, "data_path", args.data))
    df, meta = load_sample_data(data_path, cfg)
    print(f"Loaded {df.shape[1]} data centres, {len(df)} df timestamps ({df.index[0]:%Y-%m-%d} to {df.index[-1]:%Y-%m-%d}).")

    # create output directory and set plotting style
    save_path = Path(args.output_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="paper", rc=getattr(cfg, "rc_params", None))
    palette = build_palette(meta, cfg)
    hue = getattr(cfg, "hue", "Type")

    fig01, s01 = overview(df, meta, palette)
    fig01.savefig(save_path / "01_overview.svg")  
    fig02, s02 = correlation(df, meta, palette)
    fig02.savefig(save_path / "02_correlation.svg") 
    fig03, s03 = partial_autocorrelation(df, meta, palette, hue)
    fig03.savefig(save_path / "03_partial_autocorrelation.svg")  
    fig04, s04 = distribution(df, meta, palette, hue)
    fig04.savefig(save_path / "04_distribution.svg")  


    # one row per unit, the columns of every step side by side
    summary = s01.rename("mean").to_frame().join([s02, s03, s04, meta])
    summary.index.name = "unit"
    summary.to_csv(save_path / "summary.csv")



if __name__ == "__main__":
    main()
