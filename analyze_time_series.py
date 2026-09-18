"""Statistical analysis of hourly data-centre utilisation time series."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns



DEFAULT_DATA = Path("data/ukpn-data-centre-demand-profiles.parquet")
DEFAULT_OUTPUT = Path("output/time_series_analysis")
TIME_CANDIDATES = ("utc_timestamp", "timestamp", "datetime")


def load_series(path: Path) -> pd.DataFrame:
    data = pd.read_parquet(path)
    required = {"anonymised_data_centre_name", "hh_utilisation_ratio"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    time_column = next((name for name in TIME_CANDIDATES if name in data), None)
    if time_column is None:
        raise ValueError(f"Could not find a timestamp column. Tried: {TIME_CANDIDATES}")

    series = data[[time_column, "anonymised_data_centre_name", "hh_utilisation_ratio"]].copy()
    series["timestamp"] = pd.to_datetime(series.pop(time_column), utc=True, errors="coerce")
    series["hh_utilisation_ratio"] = pd.to_numeric(
        series["hh_utilisation_ratio"], errors="coerce"
    )
    series = series.dropna(subset=["timestamp", "hh_utilisation_ratio"])
    series = series.rename(columns={"anonymised_data_centre_name": "data_centre"})
    series = (
        series.groupby(["timestamp", "data_centre"], as_index=False)["hh_utilisation_ratio"]
        .mean()
        .sort_values(["data_centre", "timestamp"])
    )
    return series.pivot(index="timestamp", columns="data_centre", values="hh_utilisation_ratio")


def write_basic_statistics(series: pd.DataFrame, output: Path) -> None:
    statistics = series.describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).T
    statistics["variance"] = series.var()
    statistics["skewness"] = series.skew()
    statistics["kurtosis"] = series.kurtosis()
    statistics["missing"] = series.isna().sum()
    statistics["missing_fraction"] = series.isna().mean()
    statistics["first_timestamp"] = series.apply(lambda column: column.first_valid_index())
    statistics["last_timestamp"] = series.apply(lambda column: column.last_valid_index())
    statistics.index.name = "data_centre"
    statistics.to_csv(output / "basic_statistics.csv")

    plt.figure(figsize=(max(12, len(series.columns) * 0.35), 7))
    sns.boxplot(data=series, showfliers=False)
    plt.xticks(rotation=90)
    plt.ylabel("hh_utilisation_ratio")
    plt.title("Utilisation distribution by data centre")
    plt.tight_layout()
    plt.savefig(output / "basic_statistics.png", dpi=160)
    plt.close()


def write_correlation(series: pd.DataFrame, output: Path) -> None:
    correlation = series.corr(method="pearson")
    correlation.to_csv(output / "correlation.csv")

    plt.figure(figsize=(max(10, len(correlation.columns) * 0.35), 8))
    sns.heatmap(correlation, cmap="vlag", center=0, square=True, xticklabels=False, yticklabels=False)
    plt.title("Pearson correlation between utilisation series")
    plt.tight_layout()
    plt.savefig(output / "correlation.png", dpi=160)
    plt.close()


def write_autocorrelation(series: pd.DataFrame, output: Path) -> None:
    lags = (1, 2, 3, 6, 12, 24, 48, 72, 168, 336, 720)
    rows = []
    for data_centre, values in series.items():
        values = values.dropna()
        for lag in lags:
            rows.append(
                {
                    "data_centre": data_centre,
                    "lag_hours": lag,
                    "autocorrelation": values.autocorr(lag=lag) if len(values) > lag else np.nan,
                }
            )
    result = pd.DataFrame(rows)
    result.to_csv(output / "autocorrelation.csv", index=False)

    heatmap = result.pivot(index="data_centre", columns="lag_hours", values="autocorrelation")
    plt.figure(figsize=(12, max(7, len(heatmap) * 0.25)))
    sns.heatmap(heatmap, cmap="vlag", center=0, vmin=-1, vmax=1)
    plt.title("Autocorrelation by lag")
    plt.xlabel("Lag (hours)")
    plt.ylabel("Data centre")
    plt.tight_layout()
    plt.savefig(output / "autocorrelation.png", dpi=160)
    plt.close()


def write_seasonality(series: pd.DataFrame, output: Path) -> None:
    seasonal_lags = {"daily_autocorrelation": 24, "weekly_autocorrelation": 168, "monthly_autocorrelation": 720}
    rows = []
    for data_centre, values in series.items():
        values = values.dropna()
        centered = values.to_numpy(dtype=float) - values.mean()
        if len(centered) < 4 or np.allclose(centered, 0):
            continue

        spectrum = np.abs(np.fft.rfft(centered)) ** 2
        frequencies = np.fft.rfftfreq(len(centered), d=1.0)
        valid = frequencies > 0
        periods = 1 / frequencies[valid]
        powers = spectrum[valid]
        candidate = (periods >= 2) & (periods <= len(centered))
        ranked = np.argsort(powers[candidate])[::-1][:5]
        candidate_periods = periods[candidate][ranked]
        candidate_powers = powers[candidate][ranked]
        seasonal_values = {
            name: values.autocorr(lag=lag) if len(values) > lag else np.nan
            for name, lag in seasonal_lags.items()
        }
        for rank, (period, power) in enumerate(zip(candidate_periods, candidate_powers), start=1):
            rows.append(
                {
                    "data_centre": data_centre,
                    "rank": rank,
                    "dominant_period_hours": period,
                    "dominant_period_days": period / 24,
                    "spectral_power": power,
                    **seasonal_values,
                }
            )

    result = pd.DataFrame(rows)
    result.to_csv(output / "seasonality_periodicity.csv", index=False)

    top_periods = result[result["rank"] == 1].sort_values("dominant_period_hours")
    plt.figure(figsize=(12, 7))
    if not top_periods.empty:
        sns.histplot(top_periods["dominant_period_days"], bins=30)
    plt.xlabel("Dominant period (days)")
    plt.ylabel("Number of data centres")
    plt.title("Dominant spectral periods")
    plt.tight_layout()
    plt.savefig(output / "seasonality_periodicity.png", dpi=160)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    series = load_series(args.data)
    write_basic_statistics(series, args.output)
    write_correlation(series, args.output)
    write_autocorrelation(series, args.output)
    write_seasonality(series, args.output)
    print(f"Analysed {len(series.columns)} data centres and {len(series)} timestamps.")
    print(f"Results written to {args.output.resolve()}")


if __name__ == "__main__":
    main()