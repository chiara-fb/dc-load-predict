"""Plausible aggregate load and headroom (MW) of the UKPN data centres, per voltage level.

#CLAUDE: rewritten into a runnable script with a 2 x 2 figure (columns: load, headroom).
  Row 1, informed by site capacities: each utilisation series of a voltage level is weighted
      by the Capacity (MW) of one site of the same voltage in input/sites.parquet (each site
      used once); the series left over get the lower or the upper bound of VOLTAGE_RANGES.
      The band spans all possible site-to-series assignments.
  Row 2, bounds only: sum of the series of a voltage level x lower / upper bound.
Voltage levels are stacked (Low, High, Extra-High): solid = lower bound, light = up to the upper bound.

All assignments are covered without enumerating them (49 High series and 30 High sites alone
give more than 10^40). At every hour the smallest total pairs the largest weights with the
smallest utilisation, the largest total pairs the largest weights with the largest utilisation
(rearrangement inequality), so the per-hour minimum and maximum over all assignments are exact.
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
from matplotlib.colors import to_rgb    #CLAUDE: lighter headroom colour in range_plot
from matplotlib.patches import Patch    #CLAUDE: legend of range_plot
from shared.plot import build_palette
from shared.select import load_sample_data

## This needs to be aligned with the voltage levels in input/sites.parquet, which are used to weight the utilisation series.
VOLTAGE_RANGES = {"Low":  (0.1, 1),
                  "High": (1, 50),
                  "Extra-High": (50, 150)}



def capacity_range(x: pd.DataFrame, capacities, low: float, high: float, sort_by: str = "hour") -> tuple[pd.Series, pd.Series]:
    """Row 1: per hour, minimum and maximum of sum_i w_i x_i over all assignments of the site
    capacities to the series (each site once; series without a site get `low` or `high`).
    Missing values count as 0, so an hour without a reading adds nothing."""
    caps = np.sort(np.asarray(capacities, dtype=float))
    w_min = np.sort(np.concatenate([caps, np.full(x.shape[1] - len(caps), low)]))
    w_max = np.sort(np.concatenate([caps, np.full(x.shape[1] - len(caps), high)]))

    values = x.fillna(0).to_numpy()
    if sort_by == "hour": 
        values = np.sort(values, axis=1)        # ascending per hour
    else: 
        # stat = getattr(x, sort_by)(axis=0, skipna=True)    # e.g. mean or median per series
        # stat = getattr(np, sort_by)(values, axis=0)         # e.g. mean or median per series
        sort = np.argsort(getattr(np, sort_by)(values, axis=0))  # e.g. mean or median per series
        values = values[:, sort]           # ascending over series
    
    lower = values @ w_min[::-1]                            # largest weight x smallest value
    upper = values @ w_max                                  # largest weight x largest value
    empty = x.isna().all(axis=1).to_numpy()
    lower[empty] = upper[empty] = np.nan
    return pd.Series(lower, index=x.index), pd.Series(upper, index=x.index)


# def stacked_bands(ax, ranges: dict[str, tuple[pd.Series, pd.Series]], palette: dict) -> None:
#     """Stack the voltage levels: solid from the base to the lower bound, light up to the upper bound."""
#     base = None
#     for volt, (lower, upper) in ranges.items():
#         base = pd.Series(0.0, index=lower.index) if base is None else base
#         color = palette[volt]
#         ax.fill_between(lower.index, base, base + lower, color=color, alpha=0.3)
#         ax.fill_between(lower.index, base + lower, base + upper, color=color, alpha=0.3, label=volt)
#         base = base + upper.fillna(0)   # an hour without readings does not break the stack above



def plausible_range(df: pd.DataFrame, meta: pd.DataFrame, sites: pd.DataFrame, palette: dict,
                    sort_by: str = "hour", 
                    vbounds: dict = VOLTAGE_RANGES) -> tuple[plt.Figure, pd.DataFrame]:

    fig, axes = plt.subplots(1, 2, figsize=(12, 7), sharex=True)
    out = {}
    s = pd.Series(0.0, index=df.index)
    for ax, metric in zip(axes, ["load", "headroom"]):
        for v, (low, high) in vbounds.items():
            u = meta.index[meta["Voltage"] == v]
            x = df[u] if metric == "load" else 1 - df[u]
            caps = sites.loc[sites["Voltage"] == v, "Capacity (MW)"]
            vmin, vmax = capacity_range(x, caps.to_numpy(), low, high, sort_by=sort_by)
            out[f"{metric}_{v.lower()}_min"] = vmin
            out[f"{metric}_{v.lower()}_max"] = vmax
            ax.fill_between(vmin.index, vmin, vmax, color=palette[v], alpha=0.3, label=v)
            

        out = pd.DataFrame(out)
        ax.set_title(f"{metric.capitalize()}")
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    
    axes[0].set_ylabel("MWh")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.02),
                ncol=len(vbounds), frameon=False)
    fig.tight_layout()
    return fig, out


#CLAUDE: new function, range plot of load and headroom per voltage level and in total
def range_plot(df: pd.DataFrame, meta: pd.DataFrame, sites: pd.DataFrame, palette: dict,
               sort_by: str = "hour",
               vbounds: dict = VOLTAGE_RANGES) -> tuple[plt.Figure, pd.DataFrame]:
    """Load (solid) and headroom (light) per voltage level and in total, in MW on a log axis.
    Thin line: minimum lower bound to maximum upper bound over the hours.
    Thick bar: mean lower bound to mean upper bound.
    Lower bounds only use hours in which all series of the row have a reading, because missing
    readings count as 0; upper bounds use all hours (missing readings can only lower them).
    Parameters:
        palette: colour per voltage level, i.e. build_palette(meta, cfg)["Voltage"]
    Returns:
        fig: the figure
        stats: one row per metric and voltage level with min, mean_low, mean_high, max
    """
    stats = []
    for metric in ("load", "headroom"):
        bounds, complete = {}, {}
        for v, (low, high) in vbounds.items():
            x = df[meta.index[meta["Voltage"] == v]]
            caps = sites.loc[sites["Voltage"] == v, "Capacity (MW)"].to_numpy()
            bounds[v] = capacity_range(x if metric == "load" else 1 - x, caps, low, high, sort_by=sort_by)
            complete[v] = x.notna().all(axis=1)
        bounds["Total"] = tuple(sum(bounds[v][i] for v in vbounds) for i in (0, 1))
        complete["Total"] = pd.concat([complete[v] for v in vbounds], axis=1).all(axis=1)
        for v, (lower, upper) in bounds.items():
            lower = lower[complete[v]]
            stats.append({"metric": metric, "voltage": v, "min": lower.min(), "mean_low": lower.mean(),
                          "mean_high": upper.mean(), "max": upper.max()})
    stats = pd.DataFrame(stats).set_index(["metric", "voltage"])

    rows = [*vbounds, "Total"]
    colors = {**palette, "Total": "#5f5e5a"}    # the total is not a voltage level: neutral grey
    style = {"load": {"offset": 0.19, "alpha": 1.0}, "headroom": {"offset": -0.19, "alpha": 0.4}}
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for i, v in enumerate(rows):
        for metric, st in style.items():
            y, s = len(rows) - 1 - i + st["offset"], stats.loc[(metric, v)]
            # solid mix with white instead of alpha, so that lines and grid do not show through
            color = tuple(1 - st["alpha"] * (1 - c) for c in to_rgb(colors[v]))
            ax.plot([s["min"], s["max"]], [y, y], color=color, lw=1.5, solid_capstyle="butt")
            ax.plot([s["mean_low"], s["mean_high"]], [y, y], color=color, lw=9, solid_capstyle="butt")
            fmt = ".1f" if s["max"] < 100 else ",.0f"
            ax.text(s["max"] * 1.1, y, f"{s['min']:{fmt}}–{s['max']:{fmt}}", va="center", fontsize="small")
    ax.axhline(0.5, color="#c9c8c2", lw=0.8)     # separates the total from the voltage levels
    ax.set_xscale("log")
    ax.set_xlim(stats["min"].min() / 1.5, stats["max"].max() * 5)   # room for the labels
    ax.xaxis.set_major_formatter(lambda value, _: f"{value:,.0f}" if value >= 1 else f"{value:g}")
    ax.set_yticks(range(len(rows)), rows[::-1])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("MW (log scale)")
    handles = [Patch(color=colors["Total"], alpha=st["alpha"], label=m.capitalize()) for m, st in style.items()]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False)
    fig.tight_layout()
    return fig, stats


#CLAUDE: new function, capacity statistics of the Ornaq sites per voltage level
def site_capacity_stats(sites: pd.DataFrame, vbounds: dict = VOLTAGE_RANGES) -> pd.DataFrame:
    """Capacity (MW) of the sites in input/sites.parquet per voltage level and in total: number of
    sites, of sites with a capacity figure and of those whose figure is estimated (Capacity
    description starts with "Estimated"), sum, min, median, mean and max, and the assumed bounds
    of the voltage level for comparison."""
    cap = sites["Capacity (MW)"]
    estimated = sites["Capacity description"].str.startswith("Estimated", na=False) & cap.notna()
    groups = {**{v: sites["Voltage"] == v for v in vbounds}, "Total": sites["Voltage"].isin(list(vbounds))}
    rows = {}
    for v, mask in groups.items():
        c = cap[mask]
        rows[v] = {"sites": int(mask.sum()), "with_capacity": int(c.notna().sum()),
                   "estimated": int(estimated[mask].sum()), "sum": c.sum(), "min": c.min(),
                   "median": c.median(), "mean": c.mean(), "max": c.max(),
                   "bound_low": vbounds[v][0] if v in vbounds else np.nan,
                   "bound_high": vbounds[v][1] if v in vbounds else np.nan}
    return pd.DataFrame(rows).T.rename_axis("voltage")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="input/config.yaml")
    parser.add_argument("--sites", default="input/sites.parquet")
    parser.add_argument("--output-dir", default="output/statistics")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = SimpleNamespace(**yaml.safe_load(f))
    df, meta = load_sample_data(Path(cfg.data_path), cfg)
    sites = pd.read_parquet(args.sites)

    sns.set_theme(style="whitegrid", context="paper", rc=getattr(cfg, "rc_params", None))
    save_path = Path(args.output_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    palette = build_palette(meta, cfg)["Voltage"]
    # SORT = "hour"  # "hour", "mean" or "median"
    # fig, ranges = plausible_range(df, meta, sites, palette, 
    #                               sort_by=SORT,
    #                               vbounds=VOLTAGE_RANGES)
    # fig.savefig(save_path / f"plausible_range_{SORT}.png", bbox_inches="tight")
    # ranges.to_csv(save_path / f"plausible_range_{SORT}.csv")
    # print(ranges.describe().T[["min", "mean", "max"]].round(1).to_string())

    # #CLAUDE: range plot, always over all assignments per hour (independent of SORT)
    fig, stats = range_plot(df, meta, sites, palette, sort_by="hour", vbounds=VOLTAGE_RANGES)
    fig.savefig(save_path / "headroom_ranges.pdf", bbox_inches="tight", dpi=200)
    stats.to_csv(save_path / "headroom_ranges.csv")
    print(stats.round(1).to_string())

    #CLAUDE: capacity statistics of the Ornaq sites; the KDE plot is in paper/paper_figures.py (site_capacity)
    capacity = site_capacity_stats(sites, VOLTAGE_RANGES)
    capacity.to_csv(save_path / "site_capacity.csv")
    print(capacity.round(2).to_string())


if __name__ == "__main__":
    main()
