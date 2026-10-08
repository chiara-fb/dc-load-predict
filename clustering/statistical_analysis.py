"""Statistical analysis of the hourly utilisation of the data centres selected in the config.

The raw data is half-hourly; it is resampled to hourly means so that lags and
periods are expressed in hours, like the rest of the pipeline, and restricted to
the full calendar years in cfg.years. Plot styling comes from cfg.rc_params. Each analysis is
a "step" that writes one multi-panel figure (and CSVs) to --output; per-unit
metrics are collected in unit_summary.csv. Run from the repo root:

    python clustering/statistical_analysis.py
    python clustering/statistical_analysis.py --only overview partial_autocorrelation
"""

from __future__ import annotations

import argparse
import inspect
import time
from pathlib import Path
from types import SimpleNamespace

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml
from matplotlib.colors import to_rgb
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from scipy.stats import norm
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf, levinson_durbin
from tqdm import tqdm

from cluster_utils import build_palette, load_sample_data

PACF_TABLE_LAGS = (1, 2, 3, 6, 12, 24, 48, 72, 168, 336)
ERROR_WINDOW_DAYS = 90  # rolling window of the forecast error in step 08
FINGERPRINT_FEATURES = (
    "mean", "cv", "zero_share", "peak_to_avg", "daily_amp", "weekend_ratio",
    "trend_change_rel", "pacf_24", "pacf_168", "strength_daily", "strength_weekly",
    "strength_annual", "naive24_rel_mae",
)


# ------------------------------------------------------------------------ helpers


def save(fig: plt.Figure, out: Path, name: str) -> None:
    fig.savefig(out / f"{name}.png")  # dpi and bbox come from cfg.rc_params
    plt.close(fig)


def unit_colors(meta: pd.DataFrame, palette: dict, column: str = "Type", units=None) -> list[str]:
    units = meta.index if units is None else units
    return [palette[column][meta.loc[u, column]] for u in units]


def units_of_type(meta: pd.DataFrame, dc_type: str) -> pd.Index:
    return meta.index[meta["Type"] == dc_type]


def group_legend(palette: dict) -> list[Patch]:
    return [Patch(color=c, label=label) for column in ("Type", "Voltage") for label, c in palette[column].items()]


def side_bars(axes, meta: pd.DataFrame, palette: dict, order) -> None:
    """Draw Type / Voltage colour strips next to a heatmap whose rows follow `order`,
    with the unit ids as row labels on the left."""
    for ax, column in zip(axes, ("Type", "Voltage")):
        rgb = np.array([to_rgb(c) for c in unit_colors(meta, palette, column, order)])
        ax.imshow(rgb[:, None, :], aspect="auto")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(column, fontsize="x-small", rotation=90, va="bottom")
        ax.grid(False)
    axes[0].set_yticks(range(len(order)), order, fontsize="xx-small")
    axes[0].tick_params(axis="y", length=0, pad=1)


def heatmap_with_side_bars(fig: plt.Figure, spec, meta: pd.DataFrame, palette: dict, order, width: float = 40) -> plt.Axes:
    """Split `spec` into the Type / Voltage strips and an axis for the heatmap, which is returned."""
    sub = GridSpecFromSubplotSpec(1, 3, subplot_spec=spec, width_ratios=[0.6, 0.6, width], wspace=0.02)
    side_bars([fig.add_subplot(sub[0, i]) for i in (0, 1)], meta, palette, order)
    return fig.add_subplot(sub[0, 2])


def annotate_units(ax, x, y, units, fontsize: str = "small") -> None:
    for xi, yi, unit in zip(x, y, units):
        ax.annotate(str(unit), (xi, yi), xytext=(3, 3), textcoords="offset points", fontsize=fontsize)


def scale_01(profile: pd.DataFrame) -> pd.DataFrame:
    """Min-max scale every column to 0-1; a constant column becomes NaN."""
    return (profile - profile.min()) / (profile.max() - profile.min()).replace(0, np.nan)


def observed_span(s: pd.Series) -> pd.Series:
    """The series from its first to its last reading, with gaps inside filled by linear interpolation."""
    return s.loc[s.first_valid_index(): s.last_valid_index()].interpolate(limit_area="inside")


def partial_autocorr(s: pd.Series, max_lag: int) -> np.ndarray:
    """Partial autocorrelation (Yule-Walker, via Levinson-Durbin) at lags 0..max_lag; NaN for a constant series."""
    x = observed_span(s).to_numpy(dtype=float)
    if np.ptp(x) == 0:
        return np.full(max_lag + 1, np.nan)
    return levinson_durbin(acf(x, nlags=max_lag, fft=True), nlags=max_lag, isacov=True).pacf


def stl_strength(values: pd.Series, period: int) -> float:
    """Strength of the seasonal component (Wang et al.): 1 - Var(R) / Var(S + R)."""
    try:
        res = STL(values.to_numpy(), period=period, robust=False).fit()
    except ValueError:
        return np.nan
    total = np.var(res.seasonal + res.resid)
    return max(0.0, 1 - np.var(res.resid) / total) if total > 0 else np.nan


# -------------------------------------------------------------------------- steps


def distribution(hourly: pd.DataFrame, meta: pd.DataFrame, palette: dict, out: Path, summary: pd.DataFrame) -> None:
    """04 - how much each data centre is used, ranked, plus pooled distributions."""
    q = hourly.quantile([0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).T
    summary["median"] = q[0.5]
    summary["std"] = hourly.std()
    summary["cv"] = summary["std"] / summary["mean"]
    summary["p05"], summary["p95"], summary["p99"] = q[0.05], q[0.95], q[0.99]
    summary["peak_to_avg"] = q[0.99] / summary["mean"]
    summary["zero_share"] = (hourly == 0).sum() / hourly.notna().sum()
    summary["over_one_share"] = (hourly > 1).sum() / hourly.notna().sum()

    order = q[0.5].sort_values().index
    x = np.arange(len(order))
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(16, 6.5), gridspec_kw={"width_ratios": [2, 1]})
    ax0.fill_between(x, q.loc[order, 0.25], q.loc[order, 0.75], color="#666666", alpha=0.4, label="IQR (25-75%)")
    ax0.scatter(x, q.loc[order, 0.5], c=unit_colors(meta, palette, units=order), s=28, zorder=3, edgecolor="white", linewidth=0.4)
    annotate_units(ax0, x[-4:], q.loc[order[-4:], 0.5], order[-4:])
    ax0.set_xticks([])
    ax0.set_xlabel("Data centres ranked by median utilisation")
    ax0.set_ylabel("Utilisation ratio")
    ax0.set_title("Utilisation range per data centre (dots = median)")
    ax0.legend(handles=ax0.get_legend_handles_labels()[0] + group_legend(palette), fontsize="small", ncol=2, loc="upper left")

    bins = np.linspace(0, 1.2, 97)
    for dc_type, color in palette["Type"].items():
        values = hourly[units_of_type(meta, dc_type)].to_numpy().ravel()
        density, _ = np.histogram(values[~np.isnan(values)], bins=bins, density=True)
        ax1.stairs(density, bins, color=color, linewidth=1.6, label=dc_type)
    ax1.set_xlabel("Hourly utilisation ratio (readings above 1.2 not shown)")
    ax1.set_ylabel("Density")
    ax1.set_title("Pooled distribution by data-centre type")
    ax1.legend()
    fig.tight_layout()
    save(fig, out, "04_distribution")


def overview(hourly: pd.DataFrame, meta: pd.DataFrame, palette: dict, out: Path) -> None:
    """01 - every data centre over time (weekly mean)."""
    weekly = hourly.resample("W").mean()
    order = hourly.mean().sort_values(ascending=False).index
    data = weekly[order].T.to_numpy()

    fig = plt.figure(figsize=(14, 14))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[40, 1], wspace=0.03)
    ax = heatmap_with_side_bars(fig, gs[0], meta, palette, order)
    x0, x1 = mdates.date2num(weekly.index[[0, -1]])
    cmap = plt.get_cmap("mako_r").copy()
    cmap.set_bad("#e6e6e6")
    im = ax.imshow(
        np.ma.masked_invalid(data), aspect="auto", cmap=cmap, interpolation="nearest",
        vmin=0, vmax=min(1.0, np.nanpercentile(data, 99)), extent=[x0, x1, len(order), 0],
    )
    ax.xaxis_date()
    ax.set_yticks([])
    ax.grid(False)
    ax.set_title("Weekly mean utilisation per data centre (grey = no data), sorted by overall mean")
    fig.colorbar(im, cax=fig.add_subplot(gs[1]), label="Utilisation ratio")
    fig.legend(handles=group_legend(palette), loc="lower center", bbox_to_anchor=(0.5, 0.02), fontsize="small", ncol=5, frameon=False)
    save(fig, out, "01_overview")


def typical_week(hourly: pd.DataFrame, meta: pd.DataFrame, palette: dict, out: Path, summary: pd.DataFrame) -> None:
    """02 - typical week by data-centre type, and each unit's weekly shape."""
    local = hourly.index.tz_convert("Europe/London")
    profile = hourly.groupby(local.dayofweek * 24 + local.hour).mean()  # mean per hour of the (local) week: 168 rows x units
    profile.index.name = "hour_of_week"
    profile.to_csv(out / "weekly_profiles.csv")

    local_hours = hourly.groupby(local.hour).mean()
    summary["daily_amp"] = (local_hours.max() - local_hours.min()) / summary["mean"]
    summary["weekend_ratio"] = profile.iloc[5 * 24:].mean() / profile.iloc[: 5 * 24].mean()

    types = sorted(meta["Type"].unique())
    grids = {t: profile[units_of_type(meta, t)].mean(axis=1).to_numpy().reshape(7, 24) for t in types}
    vmin, vmax = min(g.min() for g in grids.values()), max(g.max() for g in grids.values())

    fig = plt.figure(figsize=(16, 16))
    gs = GridSpec(2, len(types), figure=fig, height_ratios=[1, 2.6], hspace=0.28)
    for j, t in enumerate(types):
        ax = fig.add_subplot(gs[0, j])
        im = ax.imshow(grids[t], aspect="auto", cmap="rocket_r", vmin=vmin, vmax=vmax)
        ax.set_yticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
        ax.set_xticks(range(0, 24, 3))
        ax.set_xlabel("Hour of day (UK local time)")
        ax.set_title(f"{t}: mean utilisation\n({len(units_of_type(meta, t))} units)")
        ax.grid(False)
    fig.colorbar(im, ax=fig.axes[: len(types)], fraction=0.02, pad=0.02, label="Utilisation ratio")

    scaled = scale_01(profile)
    order = scaled.columns[leaves_list(linkage(scaled.fillna(0.5).T.to_numpy(), "ward"))]
    ax = heatmap_with_side_bars(fig, gs[1, :], meta, palette, order)
    cmap = plt.get_cmap("rocket_r").copy()
    cmap.set_bad("#e6e6e6")
    im = ax.imshow(np.ma.masked_invalid(scaled[order].T.to_numpy()), aspect="auto", cmap=cmap, interpolation="nearest")
    ax.set_yticks([])
    ax.set_xticks(np.arange(7) * 24 + 12, ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    for d in range(1, 7):
        ax.axvline(d * 24 - 0.5, color="white", linewidth=0.8)
    ax.grid(False)
    ax.set_title("Weekly shape of each data centre\n(scaled 0-1 per unit, clustered by shape; grey = constant)")
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01, label="Scaled utilisation")
    fig.legend(handles=group_legend(palette), loc="lower center", fontsize="small", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.04))
    save(fig, out, "02_typical_week")


def correlation(hourly: pd.DataFrame, meta: pd.DataFrame, palette: dict, out: Path, summary: pd.DataFrame) -> None:
    """03 - pairwise (Pearson) correlation between hourly series."""
    corr = hourly.corr(min_periods=24 * 90)
    corr.to_csv(out / "correlation.csv")
    summary["mean_corr"] = corr.where(~np.eye(len(corr), dtype=bool)).mean()

    constant = corr.index[corr.isna().all()]
    if len(constant):
        print(f"  excluded from the plot (no variation): {list(constant)}")
    corr = corr.drop(index=constant, columns=constant)
    link = linkage(squareform(1 - corr.fillna(0).to_numpy(), checks=False), "average")

    colors = pd.DataFrame({c: unit_colors(meta, palette, c, corr.index) for c in ("Type", "Voltage")}, index=corr.index)
    g = sns.clustermap(
        corr, row_linkage=link, col_linkage=link, row_colors=colors, col_colors=colors,
        cmap="vlag", center=0, vmin=-1, vmax=1, figsize=(15, 15),
        xticklabels=True, yticklabels=True, cbar_pos=(0.03, 0.78, 0.02, 0.09),
    )
    g.ax_heatmap.tick_params(labelsize="xx-small")
    g.figure.suptitle("Correlation of hourly utilisation", y=1.0)
    g.figure.legend(handles=group_legend(palette), loc="upper left", fontsize="small", frameon=False)
    save(g.figure, out, "03_correlation")


def partial_autocorrelation(hourly: pd.DataFrame, meta: pd.DataFrame, palette: dict, out: Path, summary: pd.DataFrame, max_lag: int) -> None:
    """11 - partial autocorrelation of each data centre up to --max-lag hours."""
    pacf = pd.DataFrame(
        {u: partial_autocorr(s, max_lag) for u, s in hourly.items()},
        index=pd.RangeIndex(max_lag + 1, name="lag_hours"),
    )
    pacf.to_csv(out / "partial_autocorrelation.csv")
    for lag in (2, 24, 168):
        summary[f"pacf_{lag}"] = pacf.loc[lag]

    fig = plt.figure(figsize=(16, 17))
    gs = GridSpec(2, 1, figure=fig, height_ratios=[1, 3], hspace=0.22)
    ax = fig.add_subplot(gs[0])
    lags = pacf.index[1:]
    for dc_type, color in palette["Type"].items():
        block = pacf.loc[1:, units_of_type(meta, dc_type)]
        ax.fill_between(lags, block.quantile(0.25, axis=1), block.quantile(0.75, axis=1), color=color, alpha=0.2)
        ax.plot(lags, block.median(axis=1), color=color, linewidth=1.6, label=f"{dc_type} (median, IQR band)")
    for lag in range(24, max_lag + 1, 24):
        ax.axvline(lag, color="#888888", linewidth=1.2 if lag % 168 == 0 else 0.5, linestyle=":")
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_xticks(range(0, max_lag + 1, 24))
    ax.set_xlim(0, max_lag)
    ax.set_ylim(-0.6, 1.05)
    ax.set_xlabel("Lag (hours; dotted lines = whole days, bold = whole weeks)")
    ax.set_ylabel("Partial autocorrelation")
    ax.set_title("Partial autocorrelation of hourly utilisation")
    ax.legend()

    table_lags = [lag for lag in PACF_TABLE_LAGS if lag <= max_lag]
    order = summary["pacf_2"].sort_values(ascending=False, na_position="last").index
    ax = heatmap_with_side_bars(fig, gs[1], meta, palette, order)
    sns.heatmap(
        pacf.loc[table_lags, order].T, ax=ax, cmap="vlag", center=0, vmin=-0.5, vmax=0.5,
        yticklabels=False, cbar_kws={"label": "Partial autocorrelation (clipped to +-0.5)", "fraction": 0.03, "pad": 0.01},
    )
    ax.grid(False)
    ax.set_xlabel("Lag (hours)")
    ax.set_ylabel("")
    ax.set_title("Partial autocorrelation at selected lags, sorted by lag-2 value")
    fig.legend(handles=group_legend(palette), loc="lower center", fontsize="small", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.04))
    save(fig, out, "11_partial_autocorrelation")


def compute_trend(hourly: pd.DataFrame, meta: pd.DataFrame, palette: dict, out: Path, summary: pd.DataFrame) -> None:
    """05 - fleet level over time and how each unit changed between its first and last 90 days."""
    daily = hourly.resample("D").mean()
    observed = {u: s.dropna() for u, s in daily.items()}
    long_enough = pd.Series({u: (s.index[-1] - s.index[0]).days >= 180 for u, s in observed.items()})
    summary["mean_first90"] = pd.Series({u: s.iloc[:90].mean() for u, s in observed.items()}).where(long_enough)
    summary["mean_last90"] = pd.Series({u: s.iloc[-90:].mean() for u, s in observed.items()}).where(long_enough)
    summary["trend_change"] = summary["mean_last90"] - summary["mean_first90"]
    summary["trend_change_rel"] = summary["trend_change"] / summary["mean"]

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(17, 11), gridspec_kw={"width_ratios": [1.6, 1]})
    smooth = lambda s: s.rolling(30, center=True, min_periods=15).mean()
    for dc_type, color in palette["Type"].items():
        block = daily[units_of_type(meta, dc_type)]
        ax0.fill_between(daily.index, smooth(block.quantile(0.25, axis=1)), smooth(block.quantile(0.75, axis=1)), color=color, alpha=0.2)
        ax0.plot(daily.index, smooth(block.median(axis=1)), color=color, linewidth=1.8, label=f"{dc_type} (median, IQR band)")
    ax0.set_ylabel("Utilisation ratio (30-day rolling mean of daily means)")
    ax0.set_title("Fleet utilisation over time")
    ax0.legend()

    change = summary.loc[long_enough, ["mean_first90", "mean_last90", "trend_change"]].sort_values("trend_change")
    y = np.arange(len(change))
    ax1.hlines(y, change["mean_first90"], change["mean_last90"], color="#bbbbbb", linewidth=1.2)
    ax1.scatter(change["mean_first90"], y, facecolor="white", edgecolor="#555555", s=22, zorder=3, label="first 90 days")
    ax1.scatter(change["mean_last90"], y, c=unit_colors(meta, palette, units=change.index), s=26, zorder=3, label="last 90 days")
    ax1.set_yticks(y, change.index, fontsize="xx-small")
    ax1.grid(axis="y", visible=False)
    ax1.set_xlabel("Mean utilisation")
    ax1.set_title("First vs last 90 days\n(units with 180+ days; not seasonally adjusted)")
    ax1.legend(
        handles=ax1.get_legend_handles_labels()[0][:1] + [Patch(color=c, label=l) for l, c in palette["Type"].items()],
        fontsize="small", loc="lower right",
    )
    fig.tight_layout()
    save(fig, out, "05_trend")


def compute_seasonal_strength(hourly: pd.DataFrame, meta: pd.DataFrame, palette: dict, out: Path, summary: pd.DataFrame) -> None:
    """06 - how strongly each unit follows a daily, weekly and annual cycle (STL)."""
    rows = {}
    for unit, s in tqdm(hourly.items(), total=hourly.shape[1], desc="STL"):
        s = observed_span(s)
        daily = s.resample("D").mean().interpolate(limit_area="inside")
        rows[unit] = {
            "strength_daily": stl_strength(s, 24),
            "strength_weekly": stl_strength(daily, 7),
            "strength_annual": stl_strength(daily, 365) if len(daily) >= 730 else np.nan,
        }
    strength = pd.DataFrame(rows).T
    summary[strength.columns] = strength

    order = strength["strength_daily"].sort_values(ascending=False, na_position="last").index
    fig = plt.figure(figsize=(16, 14))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1, 1.4], wspace=0.25)
    ax = heatmap_with_side_bars(fig, gs[0], meta, palette, order, width=10)
    sns.heatmap(
        strength.loc[order].rename(columns=lambda c: c.replace("strength_", "")), ax=ax, cmap="rocket_r",
        vmin=0, vmax=1, yticklabels=False, cbar_kws={"label": "Seasonal strength", "fraction": 0.08, "pad": 0.03},
    )
    ax.grid(False)
    ax.set_title("Seasonal strength per unit\n(sorted by daily)", pad=60)

    ax = fig.add_subplot(gs[1])
    long = strength.reset_index(names="unit").melt(id_vars="unit", var_name="cycle", value_name="strength")
    long["cycle"] = long["cycle"].str.replace("strength_", "")
    long["Type"] = long["unit"].map(meta["Type"])
    sns.boxplot(data=long, x="cycle", y="strength", hue="Type", palette=palette["Type"], ax=ax, fliersize=0, width=0.6)
    sns.stripplot(data=long, x="cycle", y="strength", hue="Type", palette=palette["Type"], ax=ax, dodge=True, size=2.5, alpha=0.6, legend=False, edgecolor="black", linewidth=0.2)
    ax.set_ylim(0, 1)
    ax.set_title("Seasonal strength by cycle and type")
    ax.set_xlabel("")
    ax.set_ylabel("1 - Var(remainder) / Var(seasonal + remainder)")
    ax.text(0.99, 0.01, "annual needs 2+ years of data", transform=ax.transAxes, ha="right", fontsize="small", color="#555555")

    fig.suptitle("STL seasonal strength: daily (24 h), weekly (7 d), annual (365 d)", y=1.0)
    save(fig, out, "06_seasonal_strength")


def forecastability(hourly: pd.DataFrame, meta: pd.DataFrame, palette: dict, out: Path, summary: pd.DataFrame) -> None:
    """08 - error of the "same hour the day before" forecast (a baseline for the model), as a rolling mean over 3 months."""
    error = (hourly - hourly.shift(24)).abs()
    window = ERROR_WINDOW_DAYS * 24
    rolling = error.rolling(window, min_periods=window // 2).mean().resample("D").last()  # one value per day
    rolling.to_csv(out / "rolling_naive24_mae.csv")
    summary["naive24_mae"] = rolling.median()
    summary["naive24_rel_mae"] = summary["naive24_mae"] / summary["mean"]

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(18, 7.5), gridspec_kw={"width_ratios": [1, 1.2]})
    ranked = summary["naive24_mae"].dropna().sort_values()
    x = np.arange(len(ranked))
    spread = rolling[ranked.index].quantile([0.25, 0.75])
    ax0.bar(x, ranked, color=unit_colors(meta, palette, units=ranked.index), width=0.8)
    ax0.vlines(x, spread.iloc[0], spread.iloc[1], color="black", linewidth=0.8, label="IQR over time")
    ax0.axhline(ranked.median(), color="black", linestyle="--", linewidth=1, label=f"median {ranked.median():.3f}")
    annotate_units(ax0, x[-4:], ranked.iloc[-4:], ranked.index[-4:])
    ax0.set_xticks([])
    ax0.set_xlabel("Data centres ranked by error")
    ax0.set_ylabel(f"Median of the {ERROR_WINDOW_DAYS}-day rolling MAE")
    ax0.set_title("Error per data centre")
    ax0.legend(handles=ax0.get_legend_handles_labels()[0] + group_legend(palette), fontsize="small", ncol=2, loc="upper left")

    for dc_type, color in palette["Type"].items():
        block = rolling[units_of_type(meta, dc_type)]
        ax1.fill_between(rolling.index, block.quantile(0.25, axis=1), block.quantile(0.75, axis=1), color=color, alpha=0.2)
        ax1.plot(rolling.index, block.median(axis=1), color=color, linewidth=1.8, label=f"{dc_type} (median, IQR band)")
    ax1.set_ylabel(f"{ERROR_WINDOW_DAYS}-day rolling MAE")
    ax1.set_title("Error over time")
    ax1.legend()
    fig.suptitle('"Same hour the day before" forecast', y=1.02)
    fig.tight_layout()
    save(fig, out, "08_forecastability")
    print(f"  median over units of the {ERROR_WINDOW_DAYS}-day rolling MAE: {ranked.median():.4f}")


def calendar(hourly: pd.DataFrame, out: Path) -> None:
    """10 - fleet-wide utilisation per day relative to each unit's own average."""
    daily = hourly.resample("D").mean()
    fleet = (daily / daily.mean()).median(axis=1).where(daily.notna().sum(axis=1) >= 20)
    fleet.rename("fleet_relative_utilisation").to_csv(out / "fleet_daily_index.csv")

    deviation = float(np.nanpercentile((fleet - 1).abs(), 98))
    years = sorted(fleet.index.year.unique())
    fig, axes = plt.subplots(len(years), 1, figsize=(16, 2.8 * len(years)), squeeze=False)
    for ax, year in zip(axes[:, 0], years):
        days = fleet[fleet.index.year == year]
        jan1 = pd.Timestamp(year=year, month=1, day=1)
        grid = np.full((7, 54), np.nan)
        grid[days.index.dayofweek, (days.index.dayofyear - 1 + jan1.dayofweek) // 7] = days.to_numpy()
        im = ax.imshow(grid, aspect="auto", cmap="vlag", vmin=1 - deviation, vmax=1 + deviation)
        month_starts = pd.date_range(jan1, periods=12, freq="MS")
        ax.set_xticks((month_starts.dayofyear - 1 + jan1.dayofweek) // 7, month_starts.strftime("%b"))
        ax.set_yticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], fontsize="small")
        ax.set_ylabel(str(year), rotation=0, labelpad=22, fontweight="bold")
        ax.grid(False)
    fig.colorbar(im, ax=axes[:, 0], fraction=0.015, pad=0.01, label="Fleet median of utilisation / unit's own mean")
    fig.subplots_adjust(top=0.93, hspace=0.4)
    fig.suptitle("Fleet-wide utilisation by day (red = busier than usual, blue = quieter)", y=0.97)
    save(fig, out, "10_fleet_calendar")


def fingerprints(hourly: pd.DataFrame, meta: pd.DataFrame, out: Path, summary: pd.DataFrame) -> None:
    """07 - group units by their behaviour. Uses the metrics of the steps that ran before."""
    features = [f for f in FINGERPRINT_FEATURES if f in summary]
    if len(features) < 3:
        print("  skipped: fewer than 3 metrics available (run the other steps first)")
        return
    idle = hourly.columns[~(hourly.std() > 0)]
    if len(idle):
        print(f"  excluded (constant readings): {list(idle)}")
    x = summary.drop(index=idle)[features]
    x = x.fillna(x.median()).loc[:, lambda d: d.std() > 0]
    # rank-based normal scores keep heavy-tailed metrics from being decided by a few outliers
    x = ((x.rank() - 0.5) / len(x)).apply(norm.ppf)
    z, units = x.to_numpy(), x.index

    u, s, vt = np.linalg.svd(z, full_matrices=False)
    pcs = u * s
    explained = s**2 / np.sum(s**2)

    fits = {k: KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(z) for k in range(2, 7)}
    scores = {k: silhouette_score(z, labels) for k, labels in fits.items()}
    k = max(scores, key=scores.get)
    # number clusters from low to high mean utilisation
    rank = summary.loc[units, "mean"].groupby(fits[k]).mean().rank().astype(int) - 1
    labels = rank.loc[fits[k]].to_numpy()
    print(f"  {k} clusters (silhouette {scores[k]:.2f}; tried {', '.join(f'{a}: {b:.2f}' for a, b in scores.items())})")

    cluster_colors = sns.color_palette("colorblind", k)
    result = summary.loc[units].assign(cluster=labels + 1, pc1=pcs[:, 0], pc2=pcs[:, 1])
    result.to_csv(out / "fingerprints.csv")

    fig = plt.figure(figsize=(21, 8))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.2, 1, 1.1], wspace=0.28)
    ax = fig.add_subplot(gs[0])
    markers = dict(zip(sorted(meta["Type"].unique()), "os^D"))
    for dc_type, marker in markers.items():
        mask = (meta.loc[units, "Type"] == dc_type).to_numpy()
        ax.scatter(pcs[mask, 0], pcs[mask, 1], c=[cluster_colors[c] for c in labels[mask]], marker=marker, s=42, edgecolor="white", linewidth=0.5)
    far = np.argsort(-np.hypot(pcs[:, 0], pcs[:, 1]))[:8]
    annotate_units(ax, pcs[far, 0], pcs[far, 1], units[far])
    scale = np.abs(pcs[:, :2]).max() / np.abs(vt[:2]).max() * 0.6
    for name, (dx, dy) in zip(x.columns, vt[:2].T * scale):
        ax.annotate("", (dx, dy), (0, 0), arrowprops={"arrowstyle": "->", "color": "#888888", "lw": 0.8})
        ax.text(dx * 1.06, dy * 1.06, name, fontsize="x-small", color="#555555", ha="center")
    ax.margins(0.15)
    ax.set_xlabel(f"PC1 ({explained[0]:.0%} of variance)")
    ax.set_ylabel(f"PC2 ({explained[1]:.0%} of variance)")
    ax.set_title("Data centres in behaviour space\n(colour = cluster, shape = type)")
    handles = [Patch(color=cluster_colors[c], label=f"cluster {c + 1}") for c in range(k)]
    handles += [Line2D([], [], color="#555555", marker=m, linestyle="", label=t) for t, m in markers.items()]
    ax.legend(handles=handles, fontsize="small", loc="best")

    ax = fig.add_subplot(gs[1])
    local = hourly.index.tz_convert("Europe/London")
    scaled = scale_01(hourly.groupby(local.dayofweek * 24 + local.hour).mean()[units])  # typical week, 168 x units
    for c in range(k):
        members = units[labels == c]
        ax.plot(scaled[members].mean(axis=1).to_numpy(), color=cluster_colors[c], linewidth=1.5, label=f"cluster {c + 1} (n={len(members)})")
    ax.set_xticks(np.arange(7) * 24 + 12, ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    for d in range(1, 7):
        ax.axvline(d * 24, color="#cccccc", linewidth=0.6)
    ax.set_xlim(0, 167)
    ax.set_ylabel("Utilisation scaled 0-1 per unit")
    ax.set_title("Average weekly shape per cluster")
    ax.legend(fontsize="small")

    ax = fig.add_subplot(gs[2])
    centroids = x.groupby(labels).mean()
    centroids.index = [f"cluster {c + 1}" for c in centroids.index]
    sns.heatmap(centroids, ax=ax, cmap="vlag", center=0, annot=True, fmt=".1f", annot_kws={"fontsize": "x-small"}, cbar_kws={"label": "normal score", "fraction": 0.04})
    ax.grid(False)
    ax.tick_params(axis="x", labelsize="small", rotation=90)
    ax.set_title("What defines each cluster\n(mean normal score of each metric)")
    save(fig, out, "07_fingerprints")


# --------------------------------------------------------------------------- main


# step name -> function, in the order the steps run; main() fills in each function's parameters by name
STEPS = {
    "distribution": distribution,
    "overview": overview,
    "typical_week": typical_week,
    "correlation": correlation,
    "partial_autocorrelation": partial_autocorrelation,
    "trend": compute_trend,
    "seasonal_strength": compute_seasonal_strength,
    "forecastability": forecastability,
    "calendar": calendar,
    "fingerprints": fingerprints,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=str, default="data/config.yaml")
    parser.add_argument("--data", type=str, default="data/ukpn-data-centre-demand-profiles.parquet")
    parser.add_argument("--output", type=str, default="output/statistics")
    parser.add_argument("--only", nargs="+", choices=list(STEPS), help="Run only these steps (default: all)")
    parser.add_argument("--max-lag", type=int, default=336, help="Longest partial autocorrelation lag in hours")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(Path(args.config), "r") as f:
        cfg = SimpleNamespace(**yaml.safe_load(f))
    
    data_file = Path(getattr(cfg, "data_file", args.data))
    df, meta = load_sample_data(data_file, cfg)
    print(f"Loaded {df.shape[1]} data centres, {len(df)} hourly timestamps ({df.index[0]:%Y-%m-%d} to {df.index[-1]:%Y-%m-%d}).")

    # create output directory and set plotting style
    save_path = Path(args.output)
    save_path.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="paper", rc=cfg.rc_params)

    summary = pd.DataFrame({"mean": df.mean()})  # per-unit metrics, filled in by the steps
    summary.index.name = "unit"
    inputs = {"hourly": df, "meta": meta, "palette": build_palette(meta, cfg.colors), "out": save_path, "summary": summary, "max_lag": args.max_lag}
    for name, step in STEPS.items():
        if args.only and name not in args.only:
            continue
        start = time.time()
        print(f"[{name}] {step.__doc__}")
        step(**{parameter: inputs[parameter] for parameter in inspect.signature(step).parameters})
        print(f"  done in {time.time() - start:.0f}s")

    summary_path = save_path / "unit_summary.csv"
    if args.only and summary_path.exists():  # keep the columns of steps that did not run this time
        previous = pd.read_csv(summary_path, index_col="unit").drop(columns=["Type", "Voltage"], errors="ignore")
        summary = previous.drop(columns=summary.columns, errors="ignore").join(summary, how="outer")
    summary.join(meta).to_csv(summary_path)
    print(f"Results written to {save_path.resolve()}")


if __name__ == "__main__":
    main()
