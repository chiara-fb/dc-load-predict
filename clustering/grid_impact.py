"""Key metrics on how the data centres affect the electricity grid, per year in cfg.years.

- peakiness: how high, how long and how regular the peaks of each unit are
- system_correlation: how each unit moves with national demand (NESO)
- forecastability: error of the "same hour the day before" forecast

Load is compared with its own rolling 7-day median ("baseline"), so that growth and level
shifts do not count as peaks. Plot styling comes from cfg.rc_params. Per unit and year, the
metrics are collected in unit_year_metrics.csv. Run from the repo root:

    python clustering/grid_impact.py
    python clustering/grid_impact.py --only peakiness system_correlation
"""

from __future__ import annotations

import argparse
import inspect
import time
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml

from cluster_utils import build_palette, load_sample_data

BASELINE_WINDOW = "7D"   # rolling window of the baseline
EPISODE_THRESHOLD = 1.10  # an episode is a run of readings more than 10 % above the baseline
ERROR_WINDOW_DAYS = 90    # rolling window of the forecast error


# ------------------------------------------------------------------------ helpers


def save(fig: plt.Figure, out: Path, name: str) -> None:
    fig.savefig(out / f"{name}.png")  # dpi and bbox come from cfg.rc_params
    plt.close(fig)


def steps_per_day(index: pd.DatetimeIndex) -> int:
    """Number of readings per day (24 for hourly, 48 for half-hourly data)."""
    return int(pd.Timedelta("1D") / (index[1] - index[0]))


def relative_to_baseline(df: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Divide every series by its rolling median over BASELINE_WINDOW (at least 3 days of data)."""
    baseline = df.rolling(BASELINE_WINDOW, min_periods=3 * steps_per_day(df.index)).median()
    return (df / baseline).replace([np.inf, -np.inf], np.nan)


def set_year(metrics: pd.DataFrame, year: int, column: str, values: pd.Series) -> None:
    """Write one value per unit into `column` of the rows of `year`."""
    metrics.loc[(year, slice(None)), column] = values.reindex(metrics.loc[year].index).to_numpy()


def by_year(df: pd.DataFrame | pd.Series):
    """Yield (year, part of df in that year) for every year present in the index."""
    for year in sorted(df.index.year.unique()):
        yield year, df[df.index.year == year]


def boxplots_by_year(metrics: pd.DataFrame, panels: list[tuple], palette: dict, title: str) -> plt.Figure:
    """One panel per metric: boxes per year and data-centre type, one dot per unit.
    `panels` holds (column, title, y label, y scale)."""
    fig, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 6), squeeze=False)
    for ax, (column, panel_title, ylabel, yscale) in zip(axes[0], panels):
        data = metrics[metrics[column] > 0] if yscale == "log" else metrics.dropna(subset=[column])  # log axis: drop zeros
        kwargs = dict(data=data, x="year", y=column, hue="Type", palette=palette["Type"], ax=ax)
        sns.boxplot(**kwargs, fliersize=0, width=0.6, boxprops={"alpha": 0.4})
        sns.stripplot(**kwargs, dodge=True, size=3, alpha=0.8, legend=False, edgecolor="white", linewidth=0.3)
        ax.set_yscale(yscale)
        ax.yaxis.set_major_formatter("{x:g}")
        ax.set_title(panel_title, loc="left", fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel(ylabel)
    for ax in axes[0][1:]:
        ax.get_legend().remove()
    fig.suptitle(title, x=0.01, ha="left")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------------ metrics


def daily_peak_to_mean(hourly: pd.DataFrame) -> pd.Series:
    """Height: median over days of (daily maximum / daily mean)."""
    daily = hourly.resample("D")
    return (daily.max() / daily.mean()).median()


def episode_hours(relative: pd.Series) -> float:
    """Duration: median length in hours of the runs of readings above EPISODE_THRESHOLD; 0 if there are none, NaN without data."""
    if relative.isna().all():
        return np.nan
    above = (relative > EPISODE_THRESHOLD).astype(int)
    run_id = above.diff().ne(0).cumsum()[above == 1]  # one id per run above the threshold
    if run_id.empty:
        return 0.0
    hours_per_step = 24 / steps_per_day(relative.index)
    return float(run_id.value_counts().median() * hours_per_step)


def autocorr_24h(relative: pd.DataFrame) -> pd.Series:
    """Regularity: correlation of the load relative to its baseline with itself 24 hours later."""
    lag = steps_per_day(relative.index)
    return relative.apply(lambda s: s.autocorr(lag))


def naive24_error(hourly: pd.DataFrame) -> pd.DataFrame:
    """Absolute error of the "same hour the day before" forecast, as a rolling mean over ERROR_WINDOW_DAYS, one value per day."""
    per_day = steps_per_day(hourly.index)
    error = (hourly - hourly.shift(per_day)).abs()
    window = ERROR_WINDOW_DAYS * per_day
    return error.rolling(window, min_periods=window // 2).mean().resample("D").last()


# -------------------------------------------------------------------------- steps


def peakiness(hourly: pd.DataFrame, meta: pd.DataFrame, palette: dict, out: Path, metrics: pd.DataFrame) -> None:
    """Height, duration and regularity of the peaks of each unit."""
    relative = relative_to_baseline(hourly)
    for year, part in by_year(hourly):
        rel = relative.loc[part.index]
        set_year(metrics, year, "daily_peak_to_mean", daily_peak_to_mean(part))
        set_year(metrics, year, "episode_hours", rel.apply(episode_hours))
        set_year(metrics, year, "acf_24h", autocorr_24h(rel))

    panels = [
        ("daily_peak_to_mean", "Height", "Daily peak / daily mean (median over days)", "linear"),
        ("episode_hours", "Duration", f"Median episode length above {EPISODE_THRESHOLD:.0%} of baseline [h]", "log"),
        ("acf_24h", "Regularity", "Autocorrelation at 24 h (load / baseline)", "linear"),
    ]
    fig = boxplots_by_year(metrics.reset_index().join(meta, on="unit"), panels, palette, "Peakiness per data centre")
    save(fig, out, "peakiness")


def system_correlation(hourly: pd.DataFrame, demand: pd.Series | None, meta: pd.DataFrame, palette: dict, out: Path, metrics: pd.DataFrame) -> None:
    """Correlation of each unit with national demand: short-term (both relative to their baselines) and raw."""
    if demand is None:
        print("  skipped: no national demand file (--demand or cfg.demand_file)")
        return
    demand = demand.resample(hourly.index.freq).mean().reindex(hourly.index).interpolate(limit=4)
    if demand.isna().all():
        print("  skipped: no national demand in cfg.years")
        return
    relative, demand_relative = relative_to_baseline(hourly), relative_to_baseline(demand)
    for year, part in by_year(hourly):
        if demand[part.index].isna().all():
            print(f"  {year}: no national demand, skipped")
            continue
        set_year(metrics, year, "r_short", relative.loc[part.index].corrwith(demand_relative[part.index]))
        set_year(metrics, year, "r_raw", part.corrwith(demand[part.index]))

    panels = [
        ("r_short", "Short term", "Correlation of load / baseline with demand / baseline", "linear"),
        ("r_raw", "Raw", "Correlation of load with demand", "linear"),
    ]
    fig = boxplots_by_year(metrics.reset_index().join(meta, on="unit"), panels, palette, "Correlation with national demand (NESO)")
    for ax in fig.axes:
        ax.axhline(0, color="black", linewidth=0.6)
    save(fig, out, "system_correlation")


def forecastability(hourly: pd.DataFrame, meta: pd.DataFrame, palette: dict, out: Path, metrics: pd.DataFrame) -> None:
    """Error of the "same hour the day before" forecast (a baseline for the model), as a rolling mean over 3 months."""
    rolling = naive24_error(hourly)
    rolling.to_csv(out / "rolling_naive24_mae.csv")
    for year, part in by_year(rolling):
        set_year(metrics, year, "naive24_mae", part.median())
        set_year(metrics, year, "naive24_rel_mae", part.median() / hourly[hourly.index.year == year].mean())

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(18, 7.5), gridspec_kw={"width_ratios": [1, 1.2]})
    error = metrics.reset_index().join(meta, on="unit")
    sns.boxplot(data=error, x="year", y="naive24_mae", hue="Type", palette=palette["Type"], ax=ax0, fliersize=0, width=0.6, boxprops={"alpha": 0.4})
    sns.stripplot(data=error, x="year", y="naive24_mae", hue="Type", palette=palette["Type"], ax=ax0, dodge=True, size=3, legend=False)
    ax0.set_xlabel("")
    ax0.set_ylabel(f"Median of the {ERROR_WINDOW_DAYS}-day rolling MAE")
    ax0.set_title("Error per data centre")

    for dc_type, color in palette["Type"].items():
        block = rolling[meta.index[meta["Type"] == dc_type]]
        ax1.fill_between(rolling.index, block.quantile(0.25, axis=1), block.quantile(0.75, axis=1), color=color, alpha=0.2)
        ax1.plot(rolling.index, block.median(axis=1), color=color, linewidth=1.8, label=f"{dc_type} (median, IQR band)")
    ax1.set_ylabel(f"{ERROR_WINDOW_DAYS}-day rolling MAE")
    ax1.set_title("Error over time")
    ax1.legend()
    fig.suptitle('"Same hour the day before" forecast', y=1.02)
    fig.tight_layout()
    save(fig, out, "forecastability")


# --------------------------------------------------------------------------- main


# step name -> function, in the order the steps run; main() fills in each function's parameters by name
STEPS = {
    "peakiness": peakiness,
    "system_correlation": system_correlation,
    "forecastability": forecastability,
}


def load_demand(path: Path) -> pd.Series | None:
    """National demand in MW (UTC timestamps), from a parquet file with a `demand_mw` column; None if the file is missing."""
    if not path.exists():
        return None
    demand = pd.read_parquet(path)["demand_mw"].astype(float)
    demand.index = pd.to_datetime(demand.index, utc=True)
    return demand.sort_index()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=str, default="data/config.yaml")
    parser.add_argument("--data", type=str, default="data/ukpn-data-centre-demand-profiles.parquet")
    parser.add_argument("--demand", type=str, default="data/neso-demand.parquet", help="NESO national demand")
    parser.add_argument("--output", type=str, default="output/grid_impact")
    parser.add_argument("--only", nargs="+", choices=list(STEPS), help="Run only these steps (default: all)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(Path(args.config), "r") as f:
        cfg = SimpleNamespace(**yaml.safe_load(f))

    df, meta = load_sample_data(Path(getattr(cfg, "data_file", args.data)), cfg)
    df = df.asfreq(df.index.to_series().diff().min())  # regular index, needed for the lags
    print(f"Loaded {df.shape[1]} data centres, {len(df)} timestamps ({df.index[0]:%Y-%m-%d} to {df.index[-1]:%Y-%m-%d}).")

    save_path = Path(args.output)
    save_path.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="paper", rc=cfg.rc_params)

    years = sorted(df.index.year.unique())
    metrics = pd.DataFrame(index=pd.MultiIndex.from_product([years, df.columns], names=["year", "unit"]))
    inputs = {
        "hourly": df, "meta": meta, "palette": build_palette(meta, cfg.colors), "out": save_path, "metrics": metrics,
        "demand": load_demand(Path(getattr(cfg, "demand_file", args.demand))),
    }
    for name, step in STEPS.items():
        if args.only and name not in args.only:
            continue
        start = time.time()
        print(f"[{name}] {step.__doc__}")
        step(**{parameter: inputs[parameter] for parameter in inspect.signature(step).parameters})
        print(f"  done in {time.time() - start:.0f}s")

    metrics_path = save_path / "unit_year_metrics.csv"
    if args.only and metrics_path.exists():  # keep the columns of steps that did not run this time
        previous = pd.read_csv(metrics_path, index_col=["year", "unit"]).drop(columns=["Type", "Voltage"], errors="ignore")
        metrics = previous.drop(columns=metrics.columns, errors="ignore").join(metrics, how="outer")
    metrics.join(meta, on="unit").to_csv(metrics_path)
    print(f"Results written to {save_path.resolve()}")


if __name__ == "__main__":
    main()
