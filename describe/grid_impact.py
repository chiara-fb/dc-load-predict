"""Key metrics on how the data centres affect the electricity grid, per year in cfg.years.

- peakiness: how high, how long and how regular the peaks of each unit are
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

from utils.plot_utils import build_palette
from utils.select_utils import load_sample_data

BASELINE_WINDOW = "7D"   # rolling window of the baseline
EPISODE_THRESHOLD = 1.10  # an episode is a run of readings more than 10 % above the unit's mean in the year
ERROR_WINDOW_DAYS = 90    # rolling window of the forecast error


# ------------------------------------------------------------------------ helpers


def relative_to_baseline(df: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Divide every series by its rolling median over BASELINE_WINDOW (at least 3 days of data)."""
    per_day = int(pd.Timedelta("1D") / (df.index[1] - df.index[0]))  # readings per day
    baseline = df.rolling(BASELINE_WINDOW, min_periods=3 * per_day).median()
    return (df / baseline).replace([np.inf, -np.inf], np.nan)


# ------------------------------------------------------------------------ metrics


def daily_peak_to_mean(hourly: pd.DataFrame) -> pd.Series:
    """Height: median over days of (daily maximum / daily mean)."""
    daily = hourly.resample("D")
    return (daily.max() / daily.mean()).median()


def episode_hours(load: pd.Series) -> float:
    """Duration: median length in hours of the runs of readings above EPISODE_THRESHOLD x the mean; 0 if there are none, NaN without data."""
    if load.isna().all():
        return np.nan
    above = (load > EPISODE_THRESHOLD * load.mean()).astype(int)
    run_id = above.diff().ne(0).cumsum()[above == 1]  # one id per run above the threshold
    if run_id.empty:
        return 0.0
    hours_per_step = (load.index[1] - load.index[0]) / pd.Timedelta("1h")
    return float(run_id.value_counts().median() * hours_per_step)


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


def peakiness(df: pd.DataFrame, meta: pd.DataFrame, palette: dict, hue:str) -> tuple[plt.Figure, pd.DataFrame]:
    """Height, duration and regularity of the peaks of each unit."""
    rows = {}
    for year in sorted(df.index.year.unique()):
        in_year = df.index.year == year
        rows[year] = pd.DataFrame({
            "daily_peak_to_mean": daily_peak_to_mean(df[in_year]),
            "episode_hours": df[in_year].apply(episode_hours),
            "acf_24h": autocorr_24h(df[in_year]),
        })
    stats = pd.concat(rows, names=["year", "unit"])
    data = stats.reset_index().join(meta, on="unit")  # adds Type and Voltage for the plot

    panels = [
        ("daily_peak_to_mean", "Height", "Daily peak / daily mean (median over days)"),
        ("acf_24h", "Regularity", "Autocorrelation of load at 24 h"),
        ("episode_hours", "Duration", f"Median episode length above {EPISODE_THRESHOLD:.0%} of yearly mean [h]"),
    ]
    
    fig, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 6), squeeze=False)

    for ax, (column, panel_title, ylabel) in zip(axes[0], panels):
        sns.boxplot(data, x="year", y=column, hue=hue, palette=palette[hue], ax=ax, 
                    fliersize=0, width=0.6, legend=False, boxprops={"alpha": 0.4})
        sns.stripplot(data, x="year", y=column, hue=hue, palette=palette[hue], ax=ax, 
                      dodge=True, size=3, alpha=0.8, legend=False, edgecolor="white", linewidth=0.3)
        ax.yaxis.set_major_formatter("{x:g}")
        ax.set_title(panel_title, loc="left", fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel(ylabel)
        
    fig.suptitle("Peakiness", x=0.01, ha="left")
    fig.tight_layout()
    
    return fig, stats


def system_correlation(hourly: pd.DataFrame, demand: pd.Series | None, meta: pd.DataFrame, palette: dict, hue: str) -> tuple[plt.Figure | None, pd.DataFrame | None]:
    """Correlation of each unit with national demand: short-term (both relative to their baselines) and raw.
    Returns (None, None) when there is no national demand for the period."""
    if demand is None:
        print("  system_correlation skipped: no national demand file (--demand or cfg.demand_file)")
        return None, None
    demand = demand.resample(hourly.index.freq).mean().reindex(hourly.index).interpolate(limit=4)
    if demand.isna().all():
        print("  system_correlation skipped: no national demand in cfg.years")
        return None, None
    relative, demand_relative = relative_to_baseline(hourly), relative_to_baseline(demand)
    rows = {}
    for year in sorted(hourly.index.year.unique()):
        in_year = hourly.index.year == year
        if demand[in_year].isna().all():
            print(f"  {year}: no national demand, skipped")
            continue
        rows[year] = pd.DataFrame({
            "r_short": relative[in_year].corrwith(demand_relative[in_year]),
            "r_raw": hourly[in_year].corrwith(demand[in_year]),
        })
    stats = pd.concat(rows, names=["year", "unit"])
    data = stats.reset_index().join(meta, on="unit")  # adds Type and Voltage for the plot

    panels = [
        ("r_short", "Short term", "Correlation of load / baseline with demand / baseline"),
        ("r_raw", "Raw", "Correlation of load with demand"),
    ]

    fig, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 6), squeeze=False)

    for ax, (column, panel_title, ylabel) in zip(axes[0], panels):
        sns.boxplot(data, x="year", y=column, hue=hue, palette=palette[hue], ax=ax,
                    fliersize=0, width=0.6, legend=False, boxprops={"alpha": 0.4})
        sns.stripplot(data, x="year", y=column, hue=hue, palette=palette[hue], ax=ax,
                      dodge=True, size=3, alpha=0.8, legend=False, edgecolor="white", linewidth=0.3)
        ax.axhline(0, color="black", linewidth=0.6)
        ax.set_title(panel_title, loc="left", fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel(ylabel)

    fig.suptitle("Correlation with national demand (NESO)", x=0.01, ha="left")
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

    fig01, s01 = peakiness(df, meta, palette, hue)
    fig01.savefig(save_path / "01_peakiness.png")
    fig02, s02 = system_correlation(df, demand, meta, palette, hue)
    if fig02 is not None:
        fig02.savefig(save_path / "02_system_correlation.png")
    fig03, s03 = forecastability(df, meta, palette, hue)
    fig03.savefig(save_path / "03_forecastability.png")

    # one row per (year, unit), the columns of every step side by side
    metrics = pd.concat([s for s in (s01, s02, s03) if s is not None], axis=1)
    metrics.join(meta, on="unit").to_csv(save_path / "unit_year_metrics.csv")
    print(f"Results written to {save_path.resolve()}")


if __name__ == "__main__":
    main()
