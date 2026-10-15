"""Key metrics on how the data centres affect the electricity grid, per year in cfg.years.

- peakiness: daily load factor (daily mean / daily peak)
- episode_length: longest weekly run of hours more than cfg.peak_threshold above the weekly mean
- system_correlation: how each unit moves with national demand (NESO)
- forecastability: error of the "same hour the day before" forecast

Peakiness uses the load as it is, compared with each unit's mean in the year. The short-term
system correlation compares load with its own rolling 7-day median ("baseline"). Plot styling comes from cfg.rc_params. Per unit and year, the
metrics are collected in unit_year_metrics.csv. Run from the repo root:

    python describe/grid_impact.py
"""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml

from utils.plot_utils import build_palette, group_legend
from utils.select_utils import load_sample_data

BASELINE_WINDOW = "7D"   # rolling window of the baseline
ERROR_WINDOW_DAYS = 90    # rolling window of the forecast error


# ------------------------------------------------------------------------ helpers


def relative_to_baseline(df: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Divide every series by its rolling median over BASELINE_WINDOW (at least 3 days of data)."""
    per_day = int(pd.Timedelta("1D") / (df.index[1] - df.index[0]))  # readings per day
    baseline = df.rolling(BASELINE_WINDOW, min_periods=3 * per_day).median()
    return (df / baseline).replace([np.inf, -np.inf], np.nan)


# ------------------------------------------------------------------------ metrics


def daily_load_factor(hourly: pd.DataFrame) -> pd.DataFrame:
    """Height: load factor, daily mean / daily maximum, one value per day between 0 and 1 (1 = flat load)."""
    daily = hourly.resample("D")
    return (daily.mean() / daily.max()).replace([np.inf, -np.inf], np.nan)


def flag_outliers(val: pd.Series, freq:str="W", threshold:float=1) -> pd.Series:
    """
    Compares hourly observations to their period's mean (default: weekly, Mon to Sun).
    Flags outliers above (1 + threshold) x mean with 1, else 0.
    """
    mean = val.groupby(pd.Grouper(freq=freq)).transform("mean")
    return (val > (1 + threshold) * mean).astype(int)


def longest_weekly_episode(val: pd.Series, threshold:float=1) -> pd.Series:
    """Length in hours of the longest run of consecutive outliers in each week (Mon to Sun),
    more than threshold above that week's mean.
    Returns a time series indexed by week, 0 for weeks without outlier hours, NaN for weeks without data."""

    out = flag_outliers(val, freq="W", threshold=threshold)

    week = pd.Series(val.index.to_period("W"), index=val.index)
    run_id = (out.ne(out.shift()) | week.ne(week.shift())).cumsum()  # new run on a change or a new week
    run_len = out.groupby(run_id).transform("sum")  # length of the run each reading is in (0 outside runs)
    hours_per_step = (val.index[1] - val.index[0]) / pd.Timedelta("1h")
    longest = run_len.groupby(pd.Grouper(freq="W")).max() * hours_per_step

    return longest.where(val.groupby(pd.Grouper(freq="W")).count() > 0)  # NaN for weeks without data


def window_corr(load: pd.DataFrame, demand: pd.Series, freq: str) -> pd.DataFrame:
    """Correlation of each unit's load with national demand within each period of freq ("D" or "W"),
    one value per period; NaN for periods with less than half of the readings or a constant load."""
    r = load.groupby(pd.Grouper(freq=freq)).apply(lambda block: block.corrwith(demand.loc[block.index]))
    n = load.notna().mul(demand.notna(), axis=0).groupby(pd.Grouper(freq=freq)).sum()  # readings per period
    return r.where(n >= n.max().max() / 2)


def autocorr_24h(load: pd.DataFrame) -> pd.Series:
    """Regularity: correlation of the load with itself 24 hours later."""
    lag = int(pd.Timedelta("1D") / (load.index[1] - load.index[0]))  # readings per day
    return load.apply(lambda s: s.autocorr(lag))


def naive24_error(hourly: pd.DataFrame) -> pd.DataFrame:
    """Absolute error of the "same hour the day before" forecast, as a rolling mean over ERROR_WINDOW_DAYS, one value per day."""
    per_day = int(pd.Timedelta("1D") / (hourly.index[1] - hourly.index[0]))  # readings per day
    error = (hourly - hourly.shift(per_day)).abs()
    window = ERROR_WINDOW_DAYS * per_day
    return error.rolling(window, min_periods=window // 2).mean().resample("D").last()


# -------------------------------------------------------------------------- steps


def plot_daily_load_factors(df: pd.DataFrame, meta: pd.DataFrame, palette: dict, hue:str) -> tuple[plt.Figure, pd.DataFrame]:
    """Height of the daily peaks as the load factor (daily mean / daily peak),
    as a daily time series of the median and IQR per hue category. 1 = flat load, lower = peakier.
    """

    height = daily_load_factor(df)
    stats = pd.concat(
        {year: height[height.index.year == year].median().rename("daily_load_factor").to_frame()
         for year in sorted(df.index.year.unique())},
        names=["year", "unit"],
    )

    fig, ax = plt.subplots(figsize=(18, 6))
    for cat, color in palette[hue].items():
        block = height.loc[:, meta[hue] == cat]
        ax.fill_between(height.index, block.quantile(0.25, axis=1), block.quantile(0.75, axis=1), color=color, alpha=0.2)
        ax.plot(height.index, block.median(axis=1), color=color, linewidth=1.6)
    ax.axhline(1, color="black", linewidth=0.6)
    ax.set_ylabel("Avg. utilization / Peak utilization")
    ax.legend(handles=group_legend(palette, hue))
    ax.set_title("Daily load factor")
    fig.tight_layout()

    return fig, stats


def episode_length(df: pd.DataFrame, meta: pd.DataFrame, palette: dict, hue:str, threshold:float) -> tuple[plt.Figure, pd.DataFrame]:
    """Duration of the peaks: longest episode of outlier hours in each week,
    as a weekly time series of every unit (grey) and the mean per hue category (0 for weeks without outlier hours).
    Per unit and year, the CSV gets the mean over weeks and the 24 h autocorrelation."""
    duration = df.apply(lambda s: longest_weekly_episode(s, threshold=threshold))
    stats = pd.concat(
        {year: pd.DataFrame({
            "episode_hours": duration[duration.index.year == year].mean(),
            "acf_24h": autocorr_24h(df[df.index.year == year]),
        }) for year in sorted(df.index.year.unique())},
        names=["year", "unit"],
    )

    fig, ax = plt.subplots(figsize=(18, 6))
    ax.plot(duration.index, duration, color="#bbbbbb", linewidth=0.4, alpha=0.6)
    for cat, color in palette[hue].items():
        ax.plot(duration.index, duration.loc[:, meta[hue] == cat].mean(axis=1), color=color, linewidth=1.6)
    ax.set_ylabel("Hours")
    ax.yaxis.set_major_formatter("{x:g}")
    ax.legend(handles=group_legend(palette, hue))
    ax.set_title("Longest period of consecutive peak hours* within a week")
    ax.text(0.01, 0.97, f"* peak hours are more than {1 + threshold:g}x the weekly average",
            transform=ax.transAxes, ha="left", va="top", fontsize="small")
    fig.tight_layout()
    
    return fig, stats


def system_correlation(hourly: pd.DataFrame, demand: pd.Series | None, meta: pd.DataFrame, palette: dict, hue: str) -> tuple[plt.Figure | None, pd.DataFrame | None]:
    """Correlation of each unit's load with national demand within each week (Mon to Sun),
    as a weekly time series of the median and IQR per hue category. Per unit and year, the CSV gets the median over weeks.
    Returns (None, None) when there is no national demand for the period."""
    if demand is None:
        print("  system_correlation skipped: no national demand file (--demand or cfg.demand_file)")
        return None, None
    demand = demand.resample(hourly.index.freq).mean().reindex(hourly.index).interpolate(limit=4)
    if demand.isna().all():
        print("  system_correlation skipped: no national demand in cfg.years")
        return None, None
    r = window_corr(hourly, demand, "W")
    rows = {}
    for year in sorted(hourly.index.year.unique()):
        if demand[hourly.index.year == year].isna().all():
            print(f"  {year}: no national demand, skipped")
            continue
        rows[year] = r[r.index.year == year].median().rename("r_weekly").to_frame()
    stats = pd.concat(rows, names=["year", "unit"])

    fig, ax = plt.subplots(figsize=(18, 6))
    for cat, color in palette[hue].items():
        block = r.loc[:, meta[hue] == cat]
        ax.fill_between(r.index, block.quantile(0.25, axis=1), block.quantile(0.75, axis=1), color=color, alpha=0.2)
        ax.plot(r.index, block.median(axis=1), color=color, linewidth=1.6)
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_ylabel("Correlation of load with demand within each week")
    ax.legend(handles=group_legend(palette, hue))
    ax.set_title("Weekly correlation with national demand", loc="left")
    fig.tight_layout()

    return fig, stats


def load_factor_vs_correlation(hourly: pd.DataFrame, demand: pd.Series | None, meta: pd.DataFrame, palette: dict, hue: str) -> tuple[plt.Figure | None, pd.DataFrame | None]:
    """Scatter of each unit's yearly load factor (yearly mean / yearly peak) against its yearly correlation
    with national demand (all hours of the year), one panel per year; large dots are the medians per hue category.
    Returns (None, None) when there is no national demand for the period."""
    if demand is None:
        return None, None
    demand = demand.resample(hourly.index.freq).mean().reindex(hourly.index).interpolate(limit=4)
    rows = {}
    for year in sorted(hourly.index.year.unique()):
        in_year = hourly.index.year == year
        if demand[in_year].isna().all():
            continue
        rows[year] = pd.DataFrame({
            "yearly_load_factor": hourly[in_year].mean() / hourly[in_year].max(),
            "r_yearly": hourly[in_year].corrwith(demand[in_year]),
        })
    if not rows:
        return None, None
    stats = pd.concat(rows, names=["year", "unit"])
    data = stats.dropna().reset_index().join(meta, on="unit")
    years = sorted(data["year"].unique())
    fig, axes = plt.subplots(1, len(years), figsize=(6 * len(years), 6), sharex=True, sharey=True, squeeze=False)

    for ax, year in zip(axes[0], years):
        block = data[data["year"] == year]
        sns.scatterplot(block, x="yearly_load_factor", y="r_yearly", hue=hue, palette=palette[hue], ax=ax,
                        s=25, alpha=0.6, legend=False)
        medians = block.groupby(hue)[["yearly_load_factor", "r_yearly"]].median()
        for cat, row in medians.iterrows():
            ax.scatter(row["yearly_load_factor"], row["r_yearly"], color=palette[hue][cat], s=180, edgecolor="black", linewidth=1.2, zorder=3)
        ax.axhline(0, color="black", linewidth=0.6)
        ax.set_title(str(year), loc="left", fontweight="bold")
        ax.set_xlabel("Yearly load factor (yearly mean / yearly peak)")
        ax.set_ylabel("Yearly correlation with demand")
    axes[0][-1].legend(handles=group_legend(palette, hue))

    fig.suptitle("Load factor vs. correlation with national demand (large dots: medians)", x=0.01, ha="left")
    fig.tight_layout()

    return fig, stats


def forecastability(hourly: pd.DataFrame, meta: pd.DataFrame, palette: dict, hue:str) -> tuple[plt.Figure, pd.DataFrame]:
    """Error of the "same hour the day before" forecast (a baseline for the model), as a rolling mean over 3 months."""
    rolling = naive24_error(hourly)
    rows = {}
    for year in sorted(rolling.index.year.unique()):
        median = rolling[rolling.index.year == year].median()
        rows[year] = pd.DataFrame({
            "naive24_mae": median,
            "naive24_rel_mae": median / hourly[hourly.index.year == year].mean(),
        })
    stats = pd.concat(rows, names=["year", "unit"])

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(18, 7.5), gridspec_kw={"width_ratios": [1, 1.2]})
    error = stats.reset_index().join(meta, on="unit")
    sns.boxplot(data=error, x="year", y="naive24_mae", hue=hue, palette=palette[hue], ax=ax0, fliersize=0, width=0.6, legend=False, boxprops={"alpha": 0.4})
    sns.stripplot(data=error, x="year", y="naive24_mae", hue=hue, palette=palette[hue], ax=ax0, dodge=True, size=3, legend=False)
    ax0.set_xlabel("")
    ax0.set_ylabel(f"Median of the {ERROR_WINDOW_DAYS}-day rolling MAE")
    ax0.set_title("Error per data centre")

    for cat, color in palette[hue].items():
        block = rolling[meta.index[meta[hue] == cat]]
        ax1.fill_between(rolling.index, block.quantile(0.25, axis=1), block.quantile(0.75, axis=1), color=color, alpha=0.2)
        ax1.plot(rolling.index, block.median(axis=1), color=color, linewidth=1.8)
    ax1.set_ylabel(f"{ERROR_WINDOW_DAYS}-day rolling MAE")
    ax1.set_title("Error over time")
    fig.suptitle('"Same hour the day before" forecast', y=1.02)
    fig.tight_layout()
    return fig, stats



def load_demand(path: Path) -> pd.Series | None:
    """National demand in MW (UTC timestamps), from a parquet file with a `demand_mw` column; None if the file is missing."""
    if not path.exists():
        return None
    demand = pd.read_parquet(path)["demand_mw"].astype(float)
    demand.index = pd.to_datetime(demand.index, utc=True)
    return demand.sort_index()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=str, default="input/config.yaml")
    parser.add_argument("--data", type=str, default="input/raw/ukpn-data-centre-demand-profiles.parquet")
    parser.add_argument("--demand", type=str, default="input/demand.parquet", help="NESO national demand")
    parser.add_argument("--output", type=str, default="output/grid")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(Path(args.config), "r") as f:
        cfg = SimpleNamespace(**yaml.safe_load(f))

    df, meta = load_sample_data(Path(getattr(cfg, "data_file", args.data)), cfg)
    df = df.asfreq(df.index.to_series().diff().min())  # regular index, needed for the lags
    print(f"Loaded {df.shape[1]} data centres, {len(df)} timestamps ({df.index[0]:%Y-%m-%d} to {df.index[-1]:%Y-%m-%d}).")

    # create output directory and set plotting style
    save_path = Path(args.output)
    save_path.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="paper", rc=getattr(cfg, "rc_params", None))

    palette = build_palette(meta, cfg)
    hue = getattr(cfg, "hue", "Voltage")
    demand = load_demand(Path(getattr(cfg, "demand_file", args.demand)))

    fig01, s01 = plot_daily_load_factors(df, meta, palette, hue)
    fig01.savefig(save_path / "01_load_factor.png")
    fig02, s02 = episode_length(df, meta, palette, hue, threshold=getattr(cfg, "peak_threshold", 1))
    fig02.savefig(save_path / "02_episode_length.png")
    fig03, s03 = system_correlation(df, demand, meta, palette, hue)
    if fig03 is not None:
        fig03.savefig(save_path / "03_system_correlation.png")
    fig04, s04 = forecastability(df, meta, palette, hue)
    fig04.savefig(save_path / "04_forecastability.png")
    fig05, s05 = load_factor_vs_correlation(df, demand, meta, palette, hue)
    if fig05 is not None:
        fig05.savefig(save_path / "05_load_factor_vs_correlation.png")

    # one row per (year, unit), the columns of every step side by side
    metrics = pd.concat([s for s in (s01, s02, s03, s04, s05) if s is not None], axis=1)
    metrics.join(meta, on="unit").to_csv(save_path / "unit_year_metrics.csv")
    print(f"Results written to {save_path.resolve()}")


if __name__ == "__main__":
    main()
