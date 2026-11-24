"""Temporal analysis of the hourly utilisation of the data centres selected in the config:
fleet trend over time, trend and seasonal coefficients per unit and the fleet-wide calendar.

Data loading and plot styling follow statistical_analysis.py. Run from the repo root:

    python describe/seasonal_components.py
"""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import statsmodels.api as sm
import numpy as np
import pandas as pd
import seaborn as sns
import yaml
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch, Rectangle

from shared.plot import build_palette, group_legend, heatmap_with_side_bars
from shared.select import load_sample_data


# -------------------------------------------------------------------------- steps


def compute_trend(df: pd.DataFrame, meta: pd.DataFrame, palette: dict, hue:str, rolling_days:int=30*6) -> tuple[plt.Figure, pd.DataFrame]:
    """05 - fleet trend over time."""

    summary = {}

    fig, axes = plt.subplots(len(palette[hue]), 1, figsize=(17, 5*len(palette[hue])), sharex=True, sharey=True)
    for ax, (name, color) in zip(axes, palette[hue].items()):
        block = df[meta.index[meta[hue] == name]]
        # 6 months centred rolling mean of the daily median and quartiles across units
        rolling_hours = rolling_days * 24
        IQR = [0.25, 0.5, 0.75]
        bands = block.quantile(IQR, axis=1).T.rolling(rolling_hours, center=True, min_periods=rolling_hours//2).mean()
        summary[name] = bands[0.5]
        ax.fill_between(df.index, bands[0.25], bands[0.75], color=color, alpha=0.2)
        ax.plot(df.index, summary[name], color=color, linewidth=1.8, label=f"{name} (median, IQR band)")
        ax.set_ylabel(f"Utilisation factor - {rolling_days} days rolling mean)")
        ax.set_title(name.title())

    summary = pd.DataFrame(summary)

    fig.tight_layout()
    return fig, summary


def compute_seasonal_coefficients(df: pd.DataFrame, weather: pd.DataFrame | None,
                                  meta: pd.DataFrame, palette: dict, hue:str
                                  ) -> tuple[plt.Figure, pd.DataFrame]:
    """02 - per-unit OLS of hourly utilisation (with intercept) on

        trend (years) + sin/cos of hour of day + is_weekend + sin/cos of quarter of year
        [+ tavg_above_20 if weather is given]

    Each sin/cos pair a*sin + b*cos is one wave A*cos(theta - phi), summarised by its
    amplitude A = hypot(a, b) (half the peak-to-trough swing); the phase is not reported.
    Trend (per year), weekend and hot-day effects are the raw OLS coefficients.

    Except for "mean" (the unit's average utilisation factor), every effect is divided by
    that mean, i.e. expressed relative to the unit's own average utilisation.

    Parameters:
        weather: hourly frame with a 0/1 column "tavg_above_20" (daily average temperature
            above 20 degC), indexed like df; None skips the hot-day regressor
    Returns:
        heatmap figure (rows sorted by mean, colours clipped to [-1, 1]) and the per-unit summary
    """
    index = df.index

    hour_angle = 2 * np.pi * index.hour.to_numpy() / 24
    # Quarter of the year, each Q placed at its center
    quarter_angle = 2 * np.pi * ((index.quarter - 0.5) / 4).to_numpy()

    X = pd.DataFrame({
        "const": 1.0,
        "trend": ((index - index[0]) / pd.Timedelta(days=365.25)).to_numpy(),
        "hour_sin": np.sin(hour_angle),
        "hour_cos": np.cos(hour_angle),
        "is_weekend": (index.dayofweek >= 5).astype(float),
        "quart_sin": np.sin(quarter_angle),
        "quart_cos": np.cos(quarter_angle),
    }, index=index)

    components = ["mean", "trend", "day", "weekend", "quarter"]

    if weather is not None: 
        components += ["hot day"]
        X = X.join(weather["tavg_above_20"])


    summary = pd.DataFrame(columns=components, dtype=float)
    for unit, y in df.items():
        res = sm.OLS(y, X, missing="drop").fit()
        betas = res.params

        summary.loc[unit, components[0]] = y.mean()
        summary.loc[unit, components[1:]] = pd.Series({
        "trend": betas["trend"],
        "day": np.hypot(betas["hour_sin"], betas["hour_cos"]),
        "weekend": betas["is_weekend"],
        "quarter": np.hypot(betas["quart_sin"], betas["quart_cos"]),
        }) / summary.loc[unit, components[0]]

        if weather is not None: 
            summary.loc[unit, "hot day"] = (betas["tavg_above_20"] / 
                                            summary.loc[unit, components[0]])
    order = summary.sort_values("mean", ascending=False).index

    fig = plt.figure(figsize=(14, 10))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[7, 1], wspace=0.05)

    ax = heatmap_with_side_bars(fig, gs[0], meta, palette, order, width=len(components) * 2)
    im = sns.heatmap(summary.loc[order].to_numpy(), ax=ax,
                     cmap="vlag", vmin=-1, vmax=1, cbar=True)
    # seaborn draws cell i between i and i + 1, so labels go on the cell centres
    ax.set_xticks(np.arange(len(components)) + 0.5, components, fontsize="small")
    ax.xaxis.tick_top()
    ax.set_yticks([])
    ax.grid(False)
    fig.suptitle("Trend, seasonal and temperature effects per data centre")
    handles = group_legend(palette)
    # fig.legend(handles=handles, loc="lower left", ncol=len(handles), frameon=False, bbox_to_anchor=(0.125, 0.01))
    fig.legend(handles=handles, loc="lower left", ncol=len(handles), frameon=False, bbox_to_anchor=(0.01, 0.01))
    return fig, summary


def calendar(df: pd.DataFrame, weather: pd.DataFrame | None,
             figsize: tuple[float, float] | None = None) -> plt.Figure:
    """10 - fleet-wide utilisation per day relative to each unit's own average in that year.
    Days with average temperature above 20 degC are framed in yellow.
    #CLAUDE: figsize is a parameter (None keeps 16 x 3 per year) so evaluate/paper_figures.py can set the paper size."""
    # daily = df.resample("D").mean()
    # median = (daily / daily.mean()).median(axis=1)
    daily = df.resample("D").mean()
    # each unit's own mean within the same calendar year, so level shifts between years drop out
    daily_rel = daily / daily.groupby(daily.index.year).transform("mean")
    median = daily_rel.median(axis=1)
    if weather is not None:
        weather = weather.resample("D").first()
        hot = weather["tavg_above_20"]

    deviation = float(np.nanpercentile((median - 1).abs(), 98))
    print("Deviation:", deviation)
    years = df.index.year.unique()
    # fig, axes = plt.subplots(len(years), 1, figsize=(16, 2.8 * len(years)), squeeze=False)
    fig, axes = plt.subplots(len(years), 1, figsize=figsize or (16, 3 * len(years)), squeeze=False)  #CLAUDE: figsize parameter
    for ax, year in zip(axes[:, 0], years):
        days = median[median.index.year == year]
        jan1 = pd.Timestamp(year=year, month=1, day=1)
        rows = days.index.dayofweek
        cols = (days.index.dayofyear - 1 + jan1.dayofweek) // 7
        grid = np.full((7, 54), np.nan)
        grid[rows, cols] = days.to_numpy()
        sns.heatmap(grid, ax=ax, cmap="vlag", vmin=1 - deviation, vmax=1 + deviation, cbar=False)
        # seaborn draws cell (r, c) between c..c+1 and r..r+1
        if weather is not None: 
            # boolean mask: a 0/1 int array would be used as positional indices instead
            is_hot = hot.reindex(days.index).fillna(0).astype(bool).to_numpy()
            for r, c in zip(rows[is_hot], cols[is_hot]):
                ax.add_patch(Rectangle((c, r), 1, 1, fill=False, edgecolor="gold", linewidth=2))

        month_starts = pd.date_range(jan1, periods=12, freq="MS")
        ax.set_xticks((month_starts.dayofyear - 1 + jan1.dayofweek) // 7, month_starts.strftime("%b"))
        ax.set_yticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], fontsize="small")
        ax.set_ylabel(str(year), rotation=0, labelpad=22, fontweight="bold")
        ax.grid(False)
    fig.subplots_adjust(top=0.93, bottom=0.17, hspace=0.4)
    # one shared horizontal colorbar below the panels, the hot-day legend to its right
    # cax = fig.add_axes([0.25, 0.06, 0.4, 0.02])
    cax = fig.add_axes([0.4, 0.06, 0.4, 0.02])
    fig.colorbar(axes[0, 0].collections[0], cax=cax, orientation="horizontal",
                 label="Median relative utilisation rate (each unit scaled by its own early mean)")
    if weather is not None:
        hot_handle = Patch(facecolor="none", edgecolor="gold", linewidth=2,
                           label="Average daily temperature above 20 °C")
        # fig.legend(handles=[hot_handle], loc="center left", bbox_to_anchor=(0.68, 0.07), frameon=False)
        fig.legend(handles=[hot_handle], loc="center left", bbox_to_anchor=(0.125, 0.07), frameon=False)

    # fig.suptitle("Fleet-wide utilisation by day (red = busier than usual, blue = quieter)", y=0.97)
    fig.suptitle(f"Sample median utilisation rate ({years[0]}-{years[-1]})")
    return fig



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=str, default="input/config.yaml")
    parser.add_argument("--data", type=str, default="input/raw/ukpn-data-centre-demand-profiles.parquet")
    # here should use *real values* for the statistical analysis
    parser.add_argument("--weather", type=str, default="input/weather.parquet")
    parser.add_argument("--output", type=str, default="output/seasonal")
    parser.add_argument("--rolling_days", type=int, default=90)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(Path(args.config), "r") as f:
        cfg = SimpleNamespace(**yaml.safe_load(f))

    data_path = Path(getattr(cfg, "data_path", args.data))
    df, meta = load_sample_data(data_path, cfg)
    weather = pd.read_parquet(args.weather)
    print(f"Loaded {df.shape[1]} data centres, {len(df)} timestamps ({df.index[0]:%Y-%m-%d} to {df.index[-1]:%Y-%m-%d}).")

    # create output directory and set plotting style
    save_path = Path(args.output)
    save_path.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="paper", rc=getattr(cfg, "rc_params", None))

    palette = build_palette(meta, cfg)
    hue = getattr(cfg, "hue", "Type")

    fig01, _ = compute_trend(df, meta, palette, hue, rolling_days=args.rolling_days)
    fig01.savefig(save_path / "01_trend.svg")
    fig02, stats02 = compute_seasonal_coefficients(df, weather, meta, palette, hue)
    fig02.savefig(save_path / "02_seasonal_coefficients.svg")
    stats02.to_csv(save_path / "02_seasonal_coefficients.csv")
    fig03 = calendar(df, weather)
    fig03.savefig(save_path / "03_calendar.svg")


if __name__ == "__main__":
    main()
