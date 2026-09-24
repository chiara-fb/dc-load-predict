"""Statistical analysis of the hourly utilisation of the data centres in cfg.units.

The raw data is half-hourly; it is resampled to hourly means so that lags and
periods are expressed in hours, like the rest of the pipeline. Each analysis is
a "step" that writes one multi-panel figure (and CSVs) to --output; per-unit
metrics are collected in unit_summary.csv. Run from the repo root:

    python clustering/statistical_analysis.py
    python clustering/statistical_analysis.py --only overview partial_autocorrelation
"""

from __future__ import annotations

import argparse
import inspect
import time
import warnings
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import to_rgb
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.signal import find_peaks
from scipy.cluster.vq import kmeans2
from scipy.spatial.distance import pdist, squareform
from scipy.stats import norm
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf
from tqdm import tqdm

from cluster_utils import DAYS, DEFAULT_CONFIG, DEFAULT_DATA, build_palette, load_config, load_hourly, local_index, weekly_profiles

PACF_TABLE_LAGS = (1, 2, 3, 6, 12, 24, 48, 72, 168, 336)
MIN_CLUSTER_SIZE = 5
FINGERPRINT_FEATURES = (
    "mean", "cv", "zero_share", "peak_to_avg", "daily_amp", "weekend_ratio",
    "trend_change_rel", "pacf_24", "pacf_168", "strength_daily", "strength_weekly",
    "strength_annual", "naive168_rel_mae",
)


# ------------------------------------------------------------------------ plotting


def save(fig: plt.Figure, out: Path, name: str) -> None:
    fig.savefig(out / f"{name}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def unit_colors(meta: pd.DataFrame, palette: dict, column: str = "Type", units=None) -> list[str]:
    units = meta.index if units is None else units
    return [palette[column][meta.loc[u, column]] for u in units]


def group_legend(palette: dict) -> list[Patch]:
    handles = []
    for column in ("Type", "Voltage"):
        handles += [Patch(color=c, label=label) for label, c in palette[column].items()]
    return handles


def side_bars(axes, meta: pd.DataFrame, palette: dict, order) -> None:
    """Draw Type / Voltage colour strips next to a heatmap whose rows follow `order`,
    with the unit ids as row labels on the left."""
    for ax, column in zip(axes, ("Type", "Voltage")):
        rgb = np.array([to_rgb(c) for c in unit_colors(meta, palette, column, order)])
        ax.imshow(rgb[:, None, :], aspect="auto")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(column, fontsize=6, rotation=90, va="bottom")
        ax.grid(False)
    axes[0].set_yticks(range(len(order)), order, fontsize=5.5)
    axes[0].tick_params(axis="y", length=0, pad=1)


def annotate_units(ax, x, y, units, fontsize: int = 7) -> None:
    for xi, yi, unit in zip(x, y, units):
        ax.annotate(str(unit), (xi, yi), xytext=(3, 3), textcoords="offset points", fontsize=fontsize)


def durbin_levinson(r: np.ndarray) -> np.ndarray:
    """Partial autocorrelations at lags 0..K from the autocorrelations r[0..K] (Durbin-Levinson recursion)."""
    partial = np.zeros(len(r))
    partial[0] = 1.0
    phi = np.zeros(len(r))  # autoregressive coefficients of the current order, phi[1..k]
    variance = 1.0
    for k in range(1, len(r)):
        new = (r[k] - phi[1:k] @ r[k - 1:0:-1]) / variance
        phi[1:k] = phi[1:k] - new * phi[k - 1:0:-1]
        phi[k] = new
        variance *= 1 - new**2
        partial[k] = new
    return partial


def partial_autocorr(values: pd.Series, max_lag: int) -> np.ndarray:
    """Partial autocorrelation (Yule-Walker) of an hourly series at lags 0..max_lag. Gaps inside the
    series are filled by linear interpolation; a constant series gives NaN."""
    x = values.loc[values.first_valid_index(): values.last_valid_index()].interpolate(limit_area="inside").to_numpy(dtype=float)
    if np.ptp(x) == 0:
        return np.full(max_lag + 1, np.nan)
    return durbin_levinson(acf(x, nlags=max_lag, fft=True))


def longest_run(mask: pd.Series) -> int:
    """Length of the longest run of consecutive True values."""
    m = mask.to_numpy(dtype=bool)
    if not m.any():
        return 0
    edges = np.diff(np.r_[0, m.astype(int), 0])
    return int((np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)).max())


def stl_strength(values: pd.Series, period: int) -> float:
    """Strength of the seasonal component (Wang et al.): 1 - Var(R) / Var(S + R)."""
    try:
        res = STL(values.to_numpy(), period=period, robust=False).fit()
    except ValueError:
        return np.nan
    total = np.var(res.seasonal + res.resid)
    return max(0.0, 1 - np.var(res.resid) / total) if total > 0 else np.nan


def dominant_periods(values: pd.Series, top: int = 5, max_period: int = 720) -> pd.DataFrame:
    """Strongest periodogram peaks of an hourly series, for periods from 2 hours to `max_period` hours."""
    x = values.to_numpy(dtype=float)
    x = x - x.mean()
    if len(x) < 4 or np.allclose(x, 0):
        return pd.DataFrame(columns=["rank", "period_hours", "spectral_power"])
    power = np.abs(np.fft.rfft(x))[1:] ** 2
    period = 1 / np.fft.rfftfreq(len(x), d=1.0)[1:]
    keep = (period >= 2) & (period <= max_period)
    power, period = power[keep], period[keep]
    peaks = find_peaks(power)[0]
    peaks = peaks[np.argsort(power[peaks])[::-1][:top]]
    return pd.DataFrame({"rank": np.arange(1, len(peaks) + 1), "period_hours": period[peaks], "spectral_power": power[peaks]})


def silhouette(z: np.ndarray, labels: np.ndarray) -> float:
    """Mean silhouette score of a clustering (higher = better separated)."""
    dist = squareform(pdist(z))
    scores = []
    for i, label in enumerate(labels):
        same = labels == label
        same[i] = False
        if not same.any():
            scores.append(0.0)
            continue
        a = dist[i, same].mean()
        b = min(dist[i, labels == c].mean() for c in set(labels) if c != label)
        scores.append((b - a) / max(a, b))
    return float(np.mean(scores))


def distribution(hourly: pd.DataFrame, meta: pd.DataFrame, palette: dict, out: Path, summary: pd.DataFrame) -> None:
    """04 - how much each data centre is used, ranked, plus pooled distributions."""
    h = hourly
    q = h.quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).T
    summary["mean"] = h.mean()
    summary["median"] = q[0.5]
    summary["std"] = h.std()
    summary["cv"] = h.std() / h.mean()
    summary["p01"], summary["p05"] = q[0.01], q[0.05]
    summary["p95"], summary["p99"] = q[0.95], q[0.99]
    summary["skew"] = h.skew()
    summary["kurtosis"] = h.kurtosis()
    summary["missing_hours"] = h.isna().sum()
    summary["first_timestamp"] = h.apply(lambda column: column.first_valid_index())
    summary["last_timestamp"] = h.apply(lambda column: column.last_valid_index())
    summary["peak_to_avg"] = h.quantile(0.99) / h.mean()
    summary["zero_share"] = (h == 0).sum() / h.notna().sum()
    summary["over_one_share"] = (h > 1).sum() / h.notna().sum()

    order = q[0.5].sort_values().index
    x = np.arange(len(order))
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [2, 1]})
    ax0.fill_between(x, q.loc[order, 0.05], q.loc[order, 0.95], color="#999999", alpha=0.25, label="5-95%")
    ax0.fill_between(x, q.loc[order, 0.25], q.loc[order, 0.75], color="#666666", alpha=0.4, label="25-75%")
    ax0.scatter(x, q.loc[order, 0.5], c=unit_colors(meta, palette, units=order), s=28, zorder=3, edgecolor="white", linewidth=0.4)
    extremes = list(range(len(order) - 4, len(order)))
    annotate_units(ax0, x[extremes], q.loc[order, 0.5].to_numpy()[extremes], order[extremes])
    ax0.set_xticks([])
    ax0.set_xlabel("Data centres ranked by median utilisation")
    ax0.set_ylabel("Utilisation ratio")
    ax0.set_title("Utilisation range per data centre (dots = median)")
    ax0.legend(handles=ax0.get_legend_handles_labels()[0] + group_legend(palette), fontsize=7, ncol=2, loc="upper left")

    bins = np.linspace(0, 1.2, 97)
    for dc_type, color in palette["Type"].items():
        values = h[meta.index[meta["Type"] == dc_type]].to_numpy().ravel()
        density, _ = np.histogram(values[~np.isnan(values)], bins=bins, density=True)
        ax1.stairs(density, bins, color=color, linewidth=1.6, label=dc_type)
    ax1.set_xlabel("Hourly utilisation ratio (readings above 1.2 not shown)")
    ax1.set_ylabel("Density")
    ax1.set_title("Pooled distribution by data-centre type")
    ax1.legend(fontsize=8)
    fig.tight_layout()
    save(fig, out, "04_distribution")


def overview(hourly: pd.DataFrame, meta: pd.DataFrame, palette: dict, out: Path) -> None:
    """01 - every data centre over time (weekly mean) and how many report data."""
    weekly = hourly.resample("W").mean()
    order = hourly.mean().sort_values(ascending=False).index
    data = weekly[order].T.to_numpy()

    fig = plt.figure(figsize=(14, 15))
    gs = GridSpec(2, 4, figure=fig, width_ratios=[0.6, 0.6, 40, 1], height_ratios=[7, 1], wspace=0.03, hspace=0.08)
    bars = [fig.add_subplot(gs[0, i]) for i in (0, 1)]
    ax, cax = fig.add_subplot(gs[0, 2]), fig.add_subplot(gs[0, 3])
    # ax_count = fig.add_subplot(gs[1, 2], sharex=ax)

    x0, x1 = mdates.date2num(weekly.index[[0, -1]])
    cmap = plt.get_cmap("mako_r").copy()
    cmap.set_bad("#e6e6e6")
    im = ax.imshow(
        np.ma.masked_invalid(data), aspect="auto", cmap=cmap, interpolation="nearest",
        vmin=0, vmax=min(1.0, np.nanpercentile(data, 99)), extent=[x0, x1, len(order), 0],
    )
    ax.xaxis_date()
    ax.set_yticks([])
    ax.tick_params(axis="x", labelbottom=False)
    ax.grid(False)
    ax.set_title("Weekly mean utilisation per data centre (grey = no data), sorted by overall mean", fontsize=11)
    side_bars(bars, meta, palette, order)
    fig.colorbar(im, cax=cax, label="Utilisation ratio")

    # ax_count.fill_between(weekly.index, weekly.notna().sum(axis=1), step="mid", color="#777777")
    # ax_count.set_ylabel("Units\nwith data")
    # ax_count.set_xlim(x0, x1)
    fig.legend(handles=group_legend(palette), loc="lower center", bbox_to_anchor=(0.5, 0.075), fontsize=7, ncol=5, frameon=False)
    save(fig, out, "01_overview")


def typical_week(hourly: pd.DataFrame, meta: pd.DataFrame, palette: dict, out: Path, summary: pd.DataFrame) -> None:
    """02 - typical week by data-centre type, and each unit's weekly shape."""
    profile = weekly_profiles(hourly)
    profile.index.name = "hour_of_week"
    profile.to_csv(out / "weekly_profiles.csv")

    local_hours = hourly.groupby(local_index(hourly.index).hour).mean()
    summary["daily_amp"] = (local_hours.max() - local_hours.min()) / hourly.mean()
    weekend = profile.iloc[5 * 24:].mean() / profile.iloc[: 5 * 24].mean()
    summary["weekend_ratio"] = weekend

    types = sorted(meta["Type"].unique())
    grids = {t: profile[meta.index[meta["Type"] == t]].mean(axis=1).to_numpy().reshape(7, 24) for t in types}
    vmin, vmax = min(g.min() for g in grids.values()), max(g.max() for g in grids.values())

    fig = plt.figure(figsize=(14, 13))
    gs = GridSpec(2, len(types), figure=fig, height_ratios=[1, 2.6], hspace=0.28)
    for j, t in enumerate(types):
        ax = fig.add_subplot(gs[0, j])
        im = ax.imshow(grids[t], aspect="auto", cmap="rocket_r", vmin=vmin, vmax=vmax)
        ax.set_yticks(range(7), DAYS)
        ax.set_xticks(range(0, 24, 3))
        ax.set_xlabel("Hour of day (UK local time)")
        ax.set_title(f"{t}: mean utilisation ({(meta["Type"] == t).sum()} units)")
        ax.grid(False)
    fig.colorbar(im, ax=fig.axes[: len(types)], fraction=0.02, pad=0.02, label="Utilisation ratio")

    scaled = (profile - profile.min()) / (profile.max() - profile.min()).replace(0, np.nan)
    order = scaled.columns[leaves_list(linkage(scaled.fillna(0.5).T.to_numpy(), "ward"))]
    sub = GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[1, :], width_ratios=[0.6, 0.6, 40], wspace=0.02)
    bars = [fig.add_subplot(sub[0, i]) for i in (0, 1)]
    ax = fig.add_subplot(sub[0, 2])
    cmap = plt.get_cmap("rocket_r").copy()
    cmap.set_bad("#e6e6e6")
    im = ax.imshow(np.ma.masked_invalid(scaled[order].T.to_numpy()), aspect="auto", cmap=cmap, interpolation="nearest")
    ax.set_yticks([])
    ax.set_xticks(np.arange(7) * 24 + 12, DAYS)
    for d in range(1, 7):
        ax.axvline(d * 24 - 0.5, color="white", linewidth=0.8)
    ax.grid(False)
    ax.set_title("Weekly shape of each data centre (scaled 0-1 per unit, clustered by shape; grey = constant)")
    side_bars(bars, meta, palette, order)
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01, label="Scaled utilisation")
    fig.legend(handles=group_legend(palette), loc="lower center", fontsize=7, ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.05))
    save(fig, out, "02_typical_week")


def correlation(hourly: pd.DataFrame, meta: pd.DataFrame, palette: dict, out: Path, summary: pd.DataFrame) -> None:
    """03 - Pearson correlation between the hourly series of every pair of data centres."""
    corr = hourly.corr(min_periods=24 * 90)
    corr.to_csv(out / "correlation.csv")
    summary["mean_corr"] = corr.where(~np.eye(len(corr), dtype=bool)).mean()

    constant = corr.index[corr.isna().all()]
    if len(constant):
        print(f"  excluded from the plot (no variation): {list(constant)}")
        corr = corr.drop(index=constant, columns=constant)

    dist = (1 - corr.fillna(0)).to_numpy()
    dist = (dist + dist.T) / 2
    np.fill_diagonal(dist, 0)
    link = linkage(squareform(dist, checks=False), "average")

    colors = pd.DataFrame({c: unit_colors(meta, palette, c, corr.index) for c in ("Type", "Voltage")}, index=corr.index)
    g = sns.clustermap(
        corr, row_linkage=link, col_linkage=link, row_colors=colors, col_colors=colors,
        cmap="vlag", center=0, vmin=-1, vmax=1, figsize=(11, 11),
        xticklabels=True, yticklabels=True, cbar_pos=(0.03, 0.84, 0.02, 0.1),
    )
    g.ax_heatmap.tick_params(labelsize=5)
    g.figure.suptitle("Pearson correlation of hourly utilisation", y=1.0, fontsize=11)
    g.figure.legend(handles=group_legend(palette), loc="upper left", fontsize=7, frameon=False)
    g.savefig(out / "03_correlation.png", dpi=160, bbox_inches="tight")
    plt.close(g.figure)


def partial_autocorrelation(hourly: pd.DataFrame, meta: pd.DataFrame, palette: dict, out: Path, summary: pd.DataFrame, max_lag: int) -> None:
    """11 - partial autocorrelation of each data centre up to --max-lag hours."""
    pacf = pd.DataFrame(
        {u: partial_autocorr(s, max_lag) for u, s in hourly.items()},
        index=pd.RangeIndex(max_lag + 1, name="lag_hours"),
    )
    pacf.to_csv(out / "partial_autocorrelation.csv")
    summary["pacf_24"] = pacf.loc[24]
    summary["pacf_168"] = pacf.loc[168]

    fig = plt.figure(figsize=(14, 15))
    gs = GridSpec(2, 1, figure=fig, height_ratios=[1, 3], hspace=0.22)
    ax = fig.add_subplot(gs[0])
    lags = pacf.index[1:]
    for dc_type, color in palette["Type"].items():
        block = pacf.loc[1:, meta.index[meta["Type"] == dc_type]]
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
    ax.legend(fontsize=8)

    table_lags = [lag for lag in PACF_TABLE_LAGS if lag <= max_lag]
    order = summary["pacf_24"].sort_values(ascending=False, na_position="last").index
    sub = GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[1], width_ratios=[0.6, 0.6, 40], wspace=0.02)
    bars = [fig.add_subplot(sub[0, i]) for i in (0, 1)]
    ax = fig.add_subplot(sub[0, 2])
    sns.heatmap(
        pacf.loc[table_lags, order].T, ax=ax, cmap="vlag", center=0, vmin=-0.5, vmax=0.5,
        yticklabels=False, cbar_kws={"label": "Partial autocorrelation (clipped to +-0.5)", "fraction": 0.03, "pad": 0.01},
    )
    ax.grid(False)
    ax.set_xlabel("Lag (hours)")
    ax.set_ylabel("")
    ax.set_title("Partial autocorrelation at selected lags, sorted by lag-24 value")
    side_bars(bars, meta, palette, order)
    fig.legend(handles=group_legend(palette), loc="lower center", fontsize=7, ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.04))
    save(fig, out, "11_partial_autocorrelation")


def compute_trend(hourly: pd.DataFrame, meta: pd.DataFrame, palette: dict, out: Path, summary: pd.DataFrame) -> None:
    """05 - fleet level over time and how each unit changed between its first and last 90 days."""
    daily = hourly.resample("D").mean()

    first, last, span = {}, {}, {}
    for unit, s in daily.items():
        s = s.dropna()
        first[unit] = s.iloc[:90].mean()
        last[unit] = s.iloc[-90:].mean()
        span[unit] = (s.index[-1] - s.index[0]).days
    summary["mean_first90"] = pd.Series(first)
    summary["mean_last90"] = pd.Series(last)
    long_enough = pd.Series(span) >= 180
    summary.loc[~long_enough, ["mean_first90", "mean_last90"]] = np.nan
    summary["trend_change"] = summary["mean_last90"] - summary["mean_first90"]
    summary["trend_change_rel"] = summary["trend_change"] / summary["mean"]

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(15, 7), gridspec_kw={"width_ratios": [1.6, 1]})
    smooth = lambda s: s.rolling(30, center=True, min_periods=15).mean()
    for dc_type, color in palette["Type"].items():
        block = daily[meta.index[meta["Type"] == dc_type]]
        ax0.fill_between(daily.index, smooth(block.quantile(0.25, axis=1)), smooth(block.quantile(0.75, axis=1)), color=color, alpha=0.2)
        ax0.plot(daily.index, smooth(block.median(axis=1)), color=color, linewidth=1.8, label=f"{dc_type} (median, IQR band)")
    ax0.set_ylabel("Utilisation ratio (30-day rolling mean of daily means)")
    ax0.set_title("Fleet utilisation over time")
    ax0.legend(fontsize=8)

    change = summary.loc[long_enough, ["mean_first90", "mean_last90", "trend_change"]].sort_values("trend_change")
    y = np.arange(len(change))
    ax1.hlines(y, change["mean_first90"], change["mean_last90"], color="#bbbbbb", linewidth=1.2)
    ax1.scatter(change["mean_first90"], y, facecolor="white", edgecolor="#555555", s=22, zorder=3, label="first 90 days")
    ax1.scatter(change["mean_last90"], y, c=unit_colors(meta, palette, units=change.index), s=26, zorder=3, label="last 90 days")
    ax1.set_yticks(y, change.index, fontsize=5.5)
    ax1.grid(axis="y", visible=False)
    ax1.set_xlabel("Mean utilisation")
    ax1.set_title("First vs last 90 days (units with 180+ days; not seasonally adjusted)")
    ax1.legend(
        handles=ax1.get_legend_handles_labels()[0][:1] + [Patch(color=c, label=l) for l, c in palette["Type"].items()],
        fontsize=7, loc="lower right",
    )
    fig.tight_layout()
    save(fig, out, "05_trend")


def compute_seasonal_strength(hourly: pd.DataFrame, meta: pd.DataFrame, palette: dict, out: Path, summary: pd.DataFrame) -> None:
    """06 - how strongly each unit follows a daily, weekly and annual cycle (STL)."""
    rows, periods = {}, []
    for unit, s in tqdm(hourly.items(), total=hourly.shape[1], desc="STL"):
        s = s.loc[s.first_valid_index(): s.last_valid_index()].interpolate(limit_area="inside")
        daily = s.resample("D").mean().interpolate(limit_area="inside")
        periods.append(dominant_periods(s).assign(unit=unit))
        rows[unit] = {
            "strength_daily": stl_strength(s, 24),
            "strength_weekly": stl_strength(daily, 7),
            "strength_annual": stl_strength(daily, 365) if len(daily) >= 730 else np.nan,
        }
    strength = pd.DataFrame(rows).T
    for column in strength:
        summary[column] = strength[column]

    periods = pd.concat(periods, ignore_index=True)
    periods["period_days"] = periods["period_hours"] / 24
    periods[["unit", "rank", "period_hours", "period_days", "spectral_power"]].to_csv(out / "dominant_periods.csv", index=False)
    top_period = periods[periods["rank"] == 1].set_index("unit")["period_hours"]
    summary["dominant_period_h"] = top_period

    order = strength["strength_daily"].sort_values(ascending=False, na_position="last").index
    fig = plt.figure(figsize=(18, 13))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1, 1.2, 0.8], wspace=0.25)
    sub = GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[0], width_ratios=[0.6, 0.6, 10], wspace=0.02)
    bars = [fig.add_subplot(sub[0, i]) for i in (0, 1)]
    ax = fig.add_subplot(sub[0, 2])
    sns.heatmap(
        strength.loc[order].rename(columns=lambda c: c.replace("strength_", "")), ax=ax, cmap="rocket_r",
        vmin=0, vmax=1, yticklabels=False, cbar_kws={"label": "Seasonal strength", "orientation": "horizontal", "fraction": 0.03, "pad": 0.06},
    )
    ax.grid(False)
    ax.set_title("Seasonal strength per unit (sorted by daily)")
    side_bars(bars, meta, palette, order)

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
    ax.text(0.99, 0.01, "annual needs 2+ years of data", transform=ax.transAxes, ha="right", fontsize=7, color="#555555")

    sub = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[2], height_ratios=[1, 2.5], hspace=0.3)
    ax = fig.add_subplot(sub[0])
    sns.histplot(x=top_period, log_scale=True, bins=30, ax=ax, color="#555555")
    for hours in (12, 24, 168):
        ax.axvline(hours, color="#c00000", linewidth=0.8, linestyle=":")
    ax.set_xticks([2, 6, 12, 24, 72, 168, 720], ["2", "6", "12", "24", "72", "168", "720"])
    ax.set_xlabel("Strongest periodogram peak (hours; dotted = 12 h, day, week)")
    ax.set_ylabel("Data centres")
    ax.set_title("Dominant period")
    fig.suptitle("STL seasonal strength: daily (24 h), weekly (7 d), annual (365 d)", y=0.92, fontsize=11)
    save(fig, out, "06_seasonal_strength")


def data_quality(hourly: pd.DataFrame, meta: pd.DataFrame, palette: dict, out: Path, summary: pd.DataFrame, shift_threshold: float) -> None:
    """09 - zeros, readings above 1, gaps, flat lines and level shifts."""
    h = hourly
    stats = pd.DataFrame(index=h.columns)
    stats["zero_share"] = summary["zero_share"] if "zero_share" in summary else (h == 0).sum() / h.notna().sum()
    stats["over_one_share"] = (h > 1).sum() / h.notna().sum()
    stats["coverage"] = h.notna().mean()
    stats["longest_gap_h"] = [longest_run(s.loc[s.first_valid_index(): s.last_valid_index()].isna()) for _, s in h.items()]
    stats["longest_zero_run_h"] = [longest_run(s == 0) for _, s in h.items()]
    stats["longest_flatline_h"] = [longest_run((s == s.shift()) & (s != 0)) for _, s in h.items()]

    events = []
    for unit, s in h.items():
        weekly = s.resample("W").median()
        before = weekly.rolling(4, min_periods=4).median()
        after = weekly[::-1].rolling(4, min_periods=4).median()[::-1].shift(-1)
        jump = after - before
        absolute = jump.abs()
        is_peak = absolute == absolute.rolling(9, center=True, min_periods=1).max()
        found = jump[(absolute >= shift_threshold) & is_peak]
        events += [{"unit": unit, "week": week, "jump": value} for week, value in found.items()]
    events = pd.DataFrame(events, columns=["unit", "week", "jump"])
    events.to_csv(out / "level_shifts.csv", index=False)
    stats["level_shifts"] = events.groupby("unit").size().reindex(h.columns).fillna(0).astype(int)
    for column in stats:
        summary[column] = stats[column]

    panels = [
        ("zero_share", "Share of\nzero readings"),
        ("over_one_share", "Share of\nreadings > 1"),
        ("coverage", "Coverage of\nfull period"),
        ("longest_flatline_h", "Longest flat line\n(hours)"),
    ]
    fig = plt.figure(figsize=(14, 20))
    gs = GridSpec(len(panels) + 1, 1, figure=fig, height_ratios=[1] * len(panels) + [7], hspace=0.35)
    x = np.arange(len(h.columns))
    colors = unit_colors(meta, palette)
    axes = []
    for i, (column, label) in enumerate(panels):
        ax = fig.add_subplot(gs[i], sharex=axes[0] if axes else None)
        ax.bar(x, stats[column], color=colors, width=0.8)
        ax.set_ylabel(label, fontsize=8)
        ax.grid(axis="x", visible=False)
        ax.set_xticks(x, h.columns, fontsize=5.5, rotation=90) if i == len(panels) - 1 else ax.tick_params(labelbottom=False)
        axes.append(ax)
    axes[0].set_title("Data quality per data centre (colour = type)")
    axes[0].legend(handles=[Patch(color=c, label=l) for l, c in palette["Type"].items()], fontsize=7, loc="upper right")

    ax = fig.add_subplot(gs[-1])
    rows = {u: i for i, u in enumerate(h.columns)}
    lim = max(0.2, events["jump"].abs().max()) if len(events) else 0.2
    sc = ax.scatter(
        events["week"], events["unit"].map(rows), c=events["jump"], cmap="vlag", vmin=-lim, vmax=lim,
        s=25 + 500 * events["jump"].abs(), edgecolor="black", linewidth=0.4,
    )
    ax.set_yticks(range(len(rows)), list(rows), fontsize=6)
    ax.grid(axis="y", visible=False)
    ax.set_ylim(len(rows), -1)
    ax.set_title(f"Level shifts: change in 4-week median of at least {shift_threshold:g} (red = up, blue = down)")
    fig.colorbar(sc, ax=ax, fraction=0.02, pad=0.01, label="Change in utilisation")
    save(fig, out, "09_data_quality")


def forecastability(hourly: pd.DataFrame, meta: pd.DataFrame, palette: dict, out: Path, summary: pd.DataFrame, cfg) -> None:
    """08 - how well "same hour yesterday / last week" predicts each unit (a baseline for the model)."""
    test_from = cfg.train_split + cfg.val_split
    result = {}
    for unit, s in hourly.items():
        valid = s.dropna().index
        cut = valid[int(len(valid) * test_from)]
        row = {}
        for lag in (24, 168):
            error = (s - s.shift(lag)).abs()
            row[f"naive{lag}_mae"] = error.mean()
            row[f"naive{lag}_mae_test"] = error.loc[cut:].mean()
        result[unit] = row
    result = pd.DataFrame(result).T
    result["naive168_rel_mae"] = result["naive168_mae"] / summary["mean"] if "mean" in summary else np.nan
    for column in result:
        summary[column] = result[column]

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [1.4, 1]})
    ranked = result["naive168_mae_test"].sort_values()
    x = np.arange(len(ranked))
    ax0.bar(x, ranked, color=unit_colors(meta, palette, units=ranked.index), width=0.8)
    ax0.axhline(ranked.median(), color="black", linestyle="--", linewidth=1, label=f"median {ranked.median():.3f}")
    worst = range(len(ranked) - 4, len(ranked))
    annotate_units(ax0, x[list(worst)], ranked.to_numpy()[list(worst)], ranked.index[list(worst)])
    ax0.set_xticks([])
    ax0.set_xlabel("Data centres ranked by error")
    ax0.set_ylabel("MAE of the seasonal-naive forecast (test period)")
    ax0.set_title('"Same hour last week" error per data centre')
    ax0.legend(handles=ax0.get_legend_handles_labels()[0] + group_legend(palette), fontsize=7, ncol=2, loc="upper left")

    ax1.scatter(result["naive24_mae_test"], result["naive168_mae_test"], c=unit_colors(meta, palette, units=result.index), s=30, edgecolor="white", linewidth=0.4)
    top = max(result["naive24_mae_test"].max(), result["naive168_mae_test"].max())
    ax1.plot([0, top], [0, top], color="#888888", linestyle="--", linewidth=1)
    biggest = result["naive168_mae_test"].nlargest(5)
    annotate_units(ax1, result.loc[biggest.index, "naive24_mae_test"], biggest, biggest.index)
    ax1.set_xlabel("MAE of 'same hour yesterday' (lag 24)")
    ax1.set_ylabel("MAE of 'same hour last week' (lag 168)")
    ax1.set_title("Which past day predicts better? (below line: last week)")
    fig.tight_layout()
    save(fig, out, "08_forecastability")
    print(
        f"  seasonal-naive MAE, test period, median over units: "
        f"lag 24 = {result['naive24_mae_test'].median():.4f}, lag 168 = {result['naive168_mae_test'].median():.4f}"
    )



def calendar(hourly: pd.DataFrame, out: Path) -> None:
    """10 - fleet-wide utilisation per day relative to each unit's own average."""
    daily = hourly.resample("D").mean()
    relative = daily / daily.mean()
    fleet = relative.median(axis=1).where(daily.notna().sum(axis=1) >= 20)
    fleet.rename("fleet_relative_utilisation").to_csv(out / "fleet_daily_index.csv")

    deviation = float(np.nanpercentile((fleet - 1).abs(), 98))
    years = sorted(fleet.index.year.unique())
    fig, axes = plt.subplots(len(years), 1, figsize=(15, 2.3 * len(years)), squeeze=False)
    for ax, year in zip(axes[:, 0], years):
        days = fleet[fleet.index.year == year]
        jan1 = pd.Timestamp(year=year, month=1, day=1)
        grid = np.full((7, 54), np.nan)
        columns = (days.index.dayofyear - 1 + jan1.dayofweek) // 7
        grid[days.index.dayofweek, columns] = days.to_numpy()
        im = ax.imshow(grid, aspect="auto", cmap="vlag", vmin=1 - deviation, vmax=1 + deviation)
        month_starts = pd.date_range(jan1, periods=12, freq="MS")
        ax.set_xticks((month_starts.dayofyear - 1 + jan1.dayofweek) // 7, month_starts.strftime("%b"))
        ax.set_yticks(range(7), DAYS, fontsize=7)
        ax.set_ylabel(str(year), rotation=0, labelpad=22, fontweight="bold")
        ax.grid(False)
    fig.colorbar(im, ax=axes[:, 0], fraction=0.015, pad=0.01, label="Fleet median of utilisation / unit's own mean")
    fig.subplots_adjust(top=0.93, hspace=0.4)
    fig.suptitle("Fleet-wide utilisation by day (red = busier than usual, blue = quieter)", y=0.97, fontsize=11)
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
    x = x.fillna(x.median())
    x = x.loc[:, x.std() > 0]
    # rank-based normal scores keep heavy-tailed metrics from being decided by a few outliers
    z = norm.ppf((x.rank() - 0.5) / len(x)).astype(float)
    x = pd.DataFrame(z, index=x.index, columns=x.columns)
    z = x.to_numpy()
    units = x.index

    u, s, vt = np.linalg.svd(z, full_matrices=False)
    pcs = u * s
    explained = s**2 / np.sum(s**2)

    scores = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for k in range(2, min(7, len(units))):
            _, labels = kmeans2(z, k, minit="++", rng=0)
            if np.bincount(labels).min() >= MIN_CLUSTER_SIZE:
                scores[k] = silhouette(z, labels)
    if not scores:
        print("  skipped: no clustering with clusters of at least 5 units")
        return
    k = max(scores, key=scores.get)
    _, labels = kmeans2(z, k, minit="++", rng=0)
    # number clusters from low to high mean utilisation
    rank = pd.Series(summary.loc[units, "mean"].to_numpy()).groupby(labels).mean().rank().astype(int) - 1
    labels = rank.loc[labels].to_numpy()
    print(f"  {k} clusters (silhouette {scores[k]:.2f}; tried {', '.join(f'{a}: {b:.2f}' for a, b in scores.items())})")

    cluster_colors = sns.color_palette("colorblind", k)
    result = summary.loc[units].copy()
    result["cluster"] = labels + 1
    result["pc1"], result["pc2"] = pcs[:, 0], pcs[:, 1]
    result.to_csv(out / "fingerprints.csv")

    fig = plt.figure(figsize=(17, 6.5))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.2, 1, 1.1], wspace=0.28)
    ax = fig.add_subplot(gs[0])
    markers = dict(zip(sorted(meta["Type"].unique()), "os^D"))
    for dc_type, marker in markers.items():
        mask = (meta.loc[units, "Type"] == dc_type).to_numpy()
        ax.scatter(pcs[mask, 0], pcs[mask, 1], c=[cluster_colors[c] for c in labels[mask]], marker=marker, s=42, edgecolor="white", linewidth=0.5, label=dc_type)
    far = np.argsort(-np.hypot(pcs[:, 0], pcs[:, 1]))[:8]
    annotate_units(ax, pcs[far, 0], pcs[far, 1], units[far])
    scale = np.abs(pcs[:, :2]).max() / np.abs(vt[:2]).max() * 0.6
    for name, (dx, dy) in zip(x.columns, vt[:2].T * scale):
        ax.annotate("", (dx, dy), (0, 0), arrowprops={"arrowstyle": "->", "color": "#888888", "lw": 0.8})
        ax.text(dx * 1.06, dy * 1.06, name, fontsize=6, color="#555555", ha="center")
    ax.margins(0.15)
    ax.set_xlabel(f"PC1 ({explained[0]:.0%} of variance)")
    ax.set_ylabel(f"PC2 ({explained[1]:.0%} of variance)")
    ax.set_title("Data centres in behaviour space (colour = cluster, shape = type)")
    handles = [Patch(color=cluster_colors[c], label=f"cluster {c + 1}") for c in range(k)]
    handles += [Line2D([], [], color="#555555", marker=m, linestyle="", label=t) for t, m in markers.items()]
    ax.legend(handles=handles, fontsize=7, loc="best")

    ax = fig.add_subplot(gs[1])
    profile = weekly_profiles(hourly)[units]
    scaled = (profile - profile.min()) / (profile.max() - profile.min()).replace(0, np.nan)
    for c in range(k):
        members = units[labels == c]
        ax.plot(scaled[members].mean(axis=1).to_numpy(), color=cluster_colors[c], linewidth=1.5, label=f"cluster {c + 1} (n={len(members)})")
    ax.set_xticks(np.arange(7) * 24 + 12, DAYS)
    for d in range(1, 7):
        ax.axvline(d * 24, color="#cccccc", linewidth=0.6)
    ax.set_xlim(0, 167)
    ax.set_ylabel("Utilisation scaled 0-1 per unit")
    ax.set_title("Average weekly shape per cluster")
    ax.legend(fontsize=7)

    ax = fig.add_subplot(gs[2])
    centroids = pd.DataFrame(z, columns=x.columns).groupby(labels).mean()
    centroids.index = [f"cluster {c + 1}" for c in centroids.index]
    sns.heatmap(centroids, ax=ax, cmap="vlag", center=0, annot=True, fmt=".1f", annot_kws={"fontsize": 6}, cbar_kws={"label": "normal score", "fraction": 0.04})
    ax.grid(False)
    ax.tick_params(axis="x", labelsize=6, rotation=60)
    ax.set_title("What defines each cluster (mean normal score of each metric)")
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
    "data_quality": data_quality,
    "forecastability": forecastability,
    "calendar": calendar,
    "fingerprints": fingerprints,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="YAML config providing units, colors and split sizes")
    parser.add_argument("--output", type=Path, default=Path("output/statistics"))
    parser.add_argument("--only", nargs="+", choices=list(STEPS), help="Run only these steps (default: all)")
    parser.add_argument("--max-lag", type=int, default=336, help="Longest partial autocorrelation lag in hours")
    parser.add_argument("--shift-threshold", type=float, default=0.1, help="Minimum change in utilisation to flag a level shift")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    args.output.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="paper")

    hourly, meta = load_hourly(args.data, cfg)
    print(f"Loaded {hourly.shape[1]} data centres, {len(hourly)} hourly timestamps ({hourly.index[0]:%Y-%m-%d} to {hourly.index[-1]:%Y-%m-%d}).")

    summary = pd.DataFrame({"mean": hourly.mean()})  # per-unit metrics, filled in by the steps
    summary.index.name = "unit"
    inputs = {
        "hourly": hourly, "meta": meta, "palette": build_palette(meta, cfg.colors), "out": args.output, "summary": summary,
        "cfg": cfg, "shift_threshold": args.shift_threshold, "max_lag": args.max_lag,
    }
    for name, step in STEPS.items():
        if args.only and name not in args.only:
            continue
        start = time.time()
        print(f"[{name}] {step.__doc__}")
        step(**{parameter: inputs[parameter] for parameter in inspect.signature(step).parameters})
        print(f"  done in {time.time() - start:.0f}s")

    summary_path = args.output / "unit_summary.csv"
    if args.only and summary_path.exists():  # keep the columns of steps that did not run this time
        previous = pd.read_csv(summary_path, index_col="unit").drop(columns=["Type", "Voltage"], errors="ignore")
        summary = previous.drop(columns=summary.columns, errors="ignore").join(summary, how="outer")
    summary.join(meta).to_csv(summary_path)
    print(f"Results written to {args.output.resolve()}")


if __name__ == "__main__":
    main()
