"""Exploratory analysis of the hourly utilisation of the data centres in cfg.units.

The raw data is half-hourly; it is resampled to hourly means so that lags and
periods are expressed in hours, like the rest of the pipeline. Each analysis is
a "step" that writes one multi-panel figure (and CSVs) to --output; per-unit
metrics are collected in unit_summary.csv. Run from the repo root:

    python analyze_utilisation.py
    python analyze_utilisation.py --only overview autocorrelation
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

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
from scipy.cluster.vq import kmeans2
from scipy.spatial.distance import pdist, squareform
from scipy.stats import norm, spearmanr
from statsmodels.tsa.seasonal import STL
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent / "src"))
from utils.data_utils import load_config  # noqa: E402

DEFAULT_DATA = Path("data/ukpn-data-centre-demand-profiles.parquet")
DEFAULT_CONFIG = Path("data/config.yaml")
DEFAULT_OUTPUT = Path("output/utilisation_analysis")

VOLTAGE_SHORT = {
    "Extra-High Voltage Import": "EHV",
    "High Voltage Import": "HV",
    "Low Voltage Import": "LV",
}
# indices into cfg.colors used for each categorical variable
PALETTE_INDEX = {"dc_type": (0, 4, 6, 8), "voltage": (3, 2, 1, 7)}
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
ACF_TABLE_LAGS = (1, 2, 3, 6, 12, 24, 48, 72, 168, 336)
MIN_CLUSTER_SIZE = 5
FINGERPRINT_FEATURES = (
    "mean", "cv", "zero_share", "peak_to_avg", "daily_amp", "weekend_ratio",
    "trend_change_rel", "acf_24", "acf_168", "strength_daily", "strength_weekly",
    "strength_annual", "naive168_rel_mae",
)


@dataclass
class Context:
    """Everything a step needs: data, metadata, colours and shared results.
    Attributes:
        hourly: hourly mean utilisation, timestamps x units (ordered as cfg.units)
        meta: per-unit "dc_type" and "voltage", indexed by unit
        cfg: configuration from data/config.yaml
        out: output directory
        palette: {"dc_type"|"voltage": {label: colour}}
        summary: per-unit metrics, filled in by the steps (-> unit_summary.csv)
        args: parsed command-line arguments
        cache: values shared between steps
    """

    hourly: pd.DataFrame
    meta: pd.DataFrame
    cfg: object
    out: Path
    palette: dict
    args: argparse.Namespace
    summary: pd.DataFrame = field(init=False)
    cache: dict = field(default_factory=dict)

    def __post_init__(self):
        self.summary = pd.DataFrame(index=self.hourly.columns)
        self.summary.index.name = "unit"
        self.summary["mean"] = self.hourly.mean()


STEPS: dict[str, Callable[[Context], None]] = {}


def step(name: str):
    """Register a function as an analysis step, in definition order."""

    def register(fn):
        STEPS[name] = fn
        return fn

    return register


# --------------------------------------------------------------------------- data


def load_hourly(path: Path, cfg) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the parquet file and build the hourly utilisation table.
    Parameters:
        path: parquet file with half-hourly `hh_utilisation_ratio` per data centre
        cfg: configuration providing `units`
    Returns:
        hourly: hourly mean utilisation (UTC timestamps x units), columns ordered
            as cfg.units, values above 1 kept as they are
        meta: "dc_type" and "voltage" per unit
    """
    raw = pd.read_parquet(path)
    raw["unit"] = raw["anonymised_data_centre_name"].str.split("#").str[1].astype(int)
    raw["timestamp"] = pd.to_datetime(raw["utc_timestamp"])

    meta = (
        raw.drop_duplicates("unit")
        .set_index("unit")[["dc_type", "cleansed_voltage_level"]]
        .rename(columns={"cleansed_voltage_level": "voltage"})
    )
    meta["voltage"] = meta["voltage"].map(VOLTAGE_SHORT).fillna(meta["voltage"])

    half_hourly = raw.pivot_table(index="timestamp", columns="unit", values="hh_utilisation_ratio")
    hourly = half_hourly.resample("h").mean()

    units = [u for u in cfg.units if u in hourly.columns]
    missing = sorted(set(cfg.units) - set(units))
    if missing:
        print(f"Warning: units {missing} from the config are not in the data file.")
    return hourly[units], meta.loc[units]


def build_palette(meta: pd.DataFrame, colors: list[str]) -> dict:
    """Assign a colour from cfg.colors to every label of dc_type and voltage."""
    palette = {}
    for column, indices in PALETTE_INDEX.items():
        labels = sorted(meta[column].unique())
        palette[column] = {
            label: colors[indices[i % len(indices)] % len(colors)] for i, label in enumerate(labels)
        }
    return palette


def local_index(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """UTC timestamps -> UK local time, which is what daily routines follow."""
    return index.tz_localize("UTC").tz_convert("Europe/London")


def hour_of_week(index: pd.DatetimeIndex) -> np.ndarray:
    """0..167 position in the (local) week, Monday 00:00 = 0."""
    local = local_index(index)
    return (local.dayofweek * 24 + local.hour).to_numpy()


def weekly_profiles(ctx: Context) -> pd.DataFrame:
    """Mean utilisation per hour of the week (168 x units), cached."""
    if "profile" not in ctx.cache:
        ctx.cache["profile"] = ctx.hourly.groupby(hour_of_week(ctx.hourly.index)).mean()
    return ctx.cache["profile"]


# ------------------------------------------------------------------------ plotting


def save(fig: plt.Figure, ctx: Context, name: str) -> None:
    fig.savefig(ctx.out / f"{name}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def unit_colors(ctx: Context, column: str = "dc_type", units=None) -> list[str]:
    units = ctx.hourly.columns if units is None else units
    return [ctx.palette[column][ctx.meta.loc[u, column]] for u in units]


def group_legend(ctx: Context) -> list[Patch]:
    handles = []
    for column in ("dc_type", "voltage"):
        handles += [Patch(color=c, label=label) for label, c in ctx.palette[column].items()]
    return handles


def side_bars(axes, ctx: Context, order) -> None:
    """Draw dc_type / voltage colour strips next to a heatmap whose rows follow `order`,
    with the unit ids as row labels on the left."""
    for ax, column in zip(axes, ("dc_type", "voltage")):
        rgb = np.array([to_rgb(c) for c in unit_colors(ctx, column, order)])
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


def pairwise_autocorr(x: np.ndarray, max_lag: int) -> np.ndarray:
    """Autocorrelation of a series with gaps, using only pairs (t, t+lag) where
    both values exist. Returns lags 0..max_lag."""
    valid = ~np.isnan(x)
    v = valid.astype(float)
    x0 = np.where(valid, x - np.nanmean(x), 0.0)
    x0sq = x0 * x0
    out = np.full(max_lag + 1, np.nan)
    out[0] = 1.0
    for k in range(1, max_lag + 1):
        a, b, ma, mb = x0[:-k], x0[k:], v[:-k], v[k:]
        n = ma @ mb
        if n < 2:
            continue
        sa, sb, sab = a @ mb, ma @ b, a @ b
        var_a = (x0sq[:-k] @ mb) / n - (sa / n) ** 2
        var_b = (ma @ x0sq[k:]) / n - (sb / n) ** 2
        denom = np.sqrt(var_a * var_b)
        out[k] = (sab / n - sa * sb / n**2) / denom if denom > 0 else np.nan
    return out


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


# -------------------------------------------------------------------------- steps


@step("distribution")
def distribution(ctx: Context) -> None:
    """04 - how much each data centre is used, ranked, plus pooled distributions."""
    h = ctx.hourly
    q = h.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).T
    ctx.summary["mean"] = h.mean()
    ctx.summary["median"] = q[0.5]
    ctx.summary["std"] = h.std()
    ctx.summary["cv"] = h.std() / h.mean()
    ctx.summary["p05"], ctx.summary["p95"] = q[0.05], q[0.95]
    ctx.summary["peak_to_avg"] = h.quantile(0.99) / h.mean()
    ctx.summary["zero_share"] = (h == 0).sum() / h.notna().sum()
    ctx.summary["over_one_share"] = (h > 1).sum() / h.notna().sum()

    order = q[0.5].sort_values().index
    x = np.arange(len(order))
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [2, 1]})
    ax0.fill_between(x, q.loc[order, 0.05], q.loc[order, 0.95], color="#999999", alpha=0.25, label="5-95%")
    ax0.fill_between(x, q.loc[order, 0.25], q.loc[order, 0.75], color="#666666", alpha=0.4, label="25-75%")
    ax0.scatter(x, q.loc[order, 0.5], c=unit_colors(ctx, units=order), s=28, zorder=3, edgecolor="white", linewidth=0.4)
    extremes = list(range(len(order) - 4, len(order)))
    annotate_units(ax0, x[extremes], q.loc[order, 0.5].to_numpy()[extremes], order[extremes])
    ax0.set_xticks([])
    ax0.set_xlabel("Data centres ranked by median utilisation")
    ax0.set_ylabel("Utilisation ratio")
    ax0.set_title("Utilisation range per data centre (dots = median)")
    ax0.legend(handles=ax0.get_legend_handles_labels()[0] + group_legend(ctx), fontsize=7, ncol=2, loc="upper left")

    bins = np.linspace(0, 1.2, 97)
    for dc_type, color in ctx.palette["dc_type"].items():
        values = h[ctx.meta.index[ctx.meta["dc_type"] == dc_type]].to_numpy().ravel()
        density, _ = np.histogram(values[~np.isnan(values)], bins=bins, density=True)
        ax1.stairs(density, bins, color=color, linewidth=1.6, label=dc_type)
    ax1.set_xlabel("Hourly utilisation ratio (readings above 1.2 not shown)")
    ax1.set_ylabel("Density")
    ax1.set_title("Pooled distribution by data-centre type")
    ax1.legend(fontsize=8)
    fig.tight_layout()
    save(fig, ctx, "04_distribution")


@step("overview")
def overview(ctx: Context) -> None:
    """01 - every data centre over time (weekly mean) and how many report data."""
    weekly = ctx.hourly.resample("W").mean()
    order = ctx.hourly.mean().sort_values(ascending=False).index
    data = weekly[order].T.to_numpy()

    fig = plt.figure(figsize=(14, 15))
    gs = GridSpec(2, 4, figure=fig, width_ratios=[0.6, 0.6, 40, 1], height_ratios=[7, 1], wspace=0.03, hspace=0.08)
    bars = [fig.add_subplot(gs[0, i]) for i in (0, 1)]
    ax, cax = fig.add_subplot(gs[0, 2]), fig.add_subplot(gs[0, 3])
    ax_count = fig.add_subplot(gs[1, 2], sharex=ax)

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
    side_bars(bars, ctx, order)
    fig.colorbar(im, cax=cax, label="Utilisation ratio")

    ax_count.fill_between(weekly.index, weekly.notna().sum(axis=1), step="mid", color="#777777")
    ax_count.set_ylabel("Units\nwith data")
    ax_count.set_xlim(x0, x1)
    fig.legend(handles=group_legend(ctx), loc="lower center", bbox_to_anchor=(0.5, 0.075), fontsize=7, ncol=5, frameon=False)
    save(fig, ctx, "01_overview")


@step("typical_week")
def typical_week(ctx: Context) -> None:
    """02 - typical week by data-centre type, and each unit's weekly shape."""
    profile = weekly_profiles(ctx)
    profile.index.name = "hour_of_week"
    profile.to_csv(ctx.out / "weekly_profiles.csv")

    local_hours = ctx.hourly.groupby(local_index(ctx.hourly.index).hour).mean()
    ctx.summary["daily_amp"] = (local_hours.max() - local_hours.min()) / ctx.hourly.mean()
    weekend = profile.iloc[5 * 24:].mean() / profile.iloc[: 5 * 24].mean()
    ctx.summary["weekend_ratio"] = weekend

    types = sorted(ctx.meta["dc_type"].unique())
    grids = {t: profile[ctx.meta.index[ctx.meta["dc_type"] == t]].mean(axis=1).to_numpy().reshape(7, 24) for t in types}
    vmin, vmax = min(g.min() for g in grids.values()), max(g.max() for g in grids.values())

    fig = plt.figure(figsize=(14, 13))
    gs = GridSpec(2, len(types), figure=fig, height_ratios=[1, 2.6], hspace=0.28)
    for j, t in enumerate(types):
        ax = fig.add_subplot(gs[0, j])
        im = ax.imshow(grids[t], aspect="auto", cmap="rocket_r", vmin=vmin, vmax=vmax)
        ax.set_yticks(range(7), DAYS)
        ax.set_xticks(range(0, 24, 3))
        ax.set_xlabel("Hour of day (UK local time)")
        ax.set_title(f"{t}: mean utilisation ({(ctx.meta['dc_type'] == t).sum()} units)")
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
    side_bars(bars, ctx, order)
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01, label="Scaled utilisation")
    fig.legend(handles=group_legend(ctx), loc="lower center", fontsize=7, ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.05))
    save(fig, ctx, "02_typical_week")


@step("comovement")
def comovement(ctx: Context) -> None:
    """03 - which data centres move together, once weekly rhythm and slow trends are removed."""
    how = hour_of_week(ctx.hourly.index)
    residual = ctx.hourly - ctx.hourly.groupby(how).transform("mean")
    daily = residual.resample("D").mean()
    short_term = daily - daily.rolling(28, center=True, min_periods=14).mean()
    corr = short_term.corr(min_periods=90)
    corr.to_csv(ctx.out / "comovement_correlation.csv")
    constant = corr.index[corr.isna().all()]
    if len(constant):
        print(f"  excluded from the plot (no variation): {list(constant)}")
        corr = corr.drop(index=constant, columns=constant)

    dist = (1 - corr.fillna(0)).to_numpy()
    dist = (dist + dist.T) / 2
    np.fill_diagonal(dist, 0)
    link = linkage(squareform(dist, checks=False), "average")

    colors = pd.DataFrame({c: unit_colors(ctx, c, corr.index) for c in ("dc_type", "voltage")}, index=corr.index)
    off_diagonal = np.abs(corr.to_numpy()[~np.eye(len(corr), dtype=bool)])
    lim = max(0.3, float(np.nanpercentile(off_diagonal, 99)))
    g = sns.clustermap(
        corr, row_linkage=link, col_linkage=link, row_colors=colors, col_colors=colors,
        cmap="vlag", center=0, vmin=-lim, vmax=lim, figsize=(11, 11),
        xticklabels=True, yticklabels=True, cbar_pos=(0.03, 0.84, 0.02, 0.1),
    )
    g.ax_heatmap.tick_params(labelsize=5)
    g.fig.suptitle("Co-movement of daily utilisation (weekly profile and 28-day trend removed)", y=1.0, fontsize=11)
    g.fig.legend(handles=group_legend(ctx), loc="lower left", fontsize=7, frameon=False)
    ctx.summary["mean_comovement"] = (corr.sum() - 1) / (corr.notna().sum() - 1)
    ctx.cache["corr_order"] = corr.index[g.dendrogram_row.reordered_ind]
    g.savefig(ctx.out / "03_comovement.png", dpi=160, bbox_inches="tight")
    plt.close(g.fig)


@step("autocorrelation")
def autocorrelation(ctx: Context) -> None:
    """11 - autocorrelation of each data centre up to --max-lag hours."""
    max_lag = ctx.args.max_lag
    acf = pd.DataFrame(
        {u: pairwise_autocorr(s.to_numpy(dtype=float), max_lag) for u, s in ctx.hourly.items()},
        index=pd.RangeIndex(max_lag + 1, name="lag_hours"),
    )
    acf.to_csv(ctx.out / "autocorrelation.csv")
    ctx.summary["acf_24"] = acf.loc[24]
    ctx.summary["acf_168"] = acf.loc[168]

    fig = plt.figure(figsize=(14, 15))
    gs = GridSpec(2, 1, figure=fig, height_ratios=[1, 3], hspace=0.22)
    ax = fig.add_subplot(gs[0])
    lags = acf.index[1:]
    for dc_type, color in ctx.palette["dc_type"].items():
        block = acf.loc[1:, ctx.meta.index[ctx.meta["dc_type"] == dc_type]]
        ax.fill_between(lags, block.quantile(0.25, axis=1), block.quantile(0.75, axis=1), color=color, alpha=0.2)
        ax.plot(lags, block.median(axis=1), color=color, linewidth=1.6, label=f"{dc_type} (median, IQR band)")
    for lag in range(24, max_lag + 1, 24):
        ax.axvline(lag, color="#888888", linewidth=1.2 if lag % 168 == 0 else 0.5, linestyle=":")
    ax.set_xticks(range(0, max_lag + 1, 24))
    ax.set_xlim(0, max_lag)
    ax.set_xlabel("Lag (hours; dotted lines = whole days, bold = whole weeks)")
    ax.set_ylabel("Autocorrelation")
    ax.set_title("Autocorrelation of hourly utilisation")
    ax.legend(fontsize=8)

    table_lags = [lag for lag in ACF_TABLE_LAGS if lag <= max_lag]
    order = ctx.summary["acf_24"].sort_values(ascending=False).index
    sub = GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[1], width_ratios=[0.6, 0.6, 40], wspace=0.02)
    bars = [fig.add_subplot(sub[0, i]) for i in (0, 1)]
    ax = fig.add_subplot(sub[0, 2])
    sns.heatmap(
        acf.loc[table_lags, order].T, ax=ax, cmap="mako_r", vmin=0, vmax=1,
        yticklabels=False, cbar_kws={"label": "Autocorrelation (negative shown as 0)", "fraction": 0.03, "pad": 0.01},
    )
    ax.grid(False)
    ax.set_xlabel("Lag (hours)")
    ax.set_ylabel("")
    ax.set_title("Autocorrelation at selected lags, sorted by lag-24 value")
    side_bars(bars, ctx, order)
    fig.legend(handles=group_legend(ctx), loc="lower center", fontsize=7, ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.04))
    save(fig, ctx, "11_autocorrelation")


@step("trend")
def trend(ctx: Context) -> None:
    """05 - fleet level over time and how each unit changed between its first and last 90 days."""
    daily = ctx.hourly.resample("D").mean()

    first, last, span = {}, {}, {}
    for unit, s in daily.items():
        s = s.dropna()
        first[unit] = s.iloc[:90].mean()
        last[unit] = s.iloc[-90:].mean()
        span[unit] = (s.index[-1] - s.index[0]).days
    ctx.summary["mean_first90"] = pd.Series(first)
    ctx.summary["mean_last90"] = pd.Series(last)
    long_enough = pd.Series(span) >= 180
    ctx.summary.loc[~long_enough, ["mean_first90", "mean_last90"]] = np.nan
    ctx.summary["trend_change"] = ctx.summary["mean_last90"] - ctx.summary["mean_first90"]
    ctx.summary["trend_change_rel"] = ctx.summary["trend_change"] / ctx.summary["mean"]

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(15, 7), gridspec_kw={"width_ratios": [1.6, 1]})
    smooth = lambda s: s.rolling(30, center=True, min_periods=15).mean()
    for dc_type, color in ctx.palette["dc_type"].items():
        block = daily[ctx.meta.index[ctx.meta["dc_type"] == dc_type]]
        ax0.fill_between(daily.index, smooth(block.quantile(0.25, axis=1)), smooth(block.quantile(0.75, axis=1)), color=color, alpha=0.2)
        ax0.plot(daily.index, smooth(block.median(axis=1)), color=color, linewidth=1.8, label=f"{dc_type} (median, IQR band)")
    ax0.set_ylabel("Utilisation ratio (30-day rolling mean of daily means)")
    ax0.set_title("Fleet utilisation over time")
    ax0.legend(fontsize=8)

    change = ctx.summary.loc[long_enough, ["mean_first90", "mean_last90", "trend_change"]].sort_values("trend_change")
    y = np.arange(len(change))
    ax1.hlines(y, change["mean_first90"], change["mean_last90"], color="#bbbbbb", linewidth=1.2)
    ax1.scatter(change["mean_first90"], y, facecolor="white", edgecolor="#555555", s=22, zorder=3, label="first 90 days")
    ax1.scatter(change["mean_last90"], y, c=unit_colors(ctx, units=change.index), s=26, zorder=3, label="last 90 days")
    ax1.set_yticks(y, change.index, fontsize=5.5)
    ax1.grid(axis="y", visible=False)
    ax1.set_xlabel("Mean utilisation")
    ax1.set_title("First vs last 90 days (units with 180+ days; not seasonally adjusted)")
    ax1.legend(
        handles=ax1.get_legend_handles_labels()[0][:1] + [Patch(color=c, label=l) for l, c in ctx.palette["dc_type"].items()],
        fontsize=7, loc="lower right",
    )
    fig.tight_layout()
    save(fig, ctx, "05_trend")


@step("seasonal_strength")
def seasonal_strength(ctx: Context) -> None:
    """06 - how strongly each unit follows a daily, weekly and annual cycle (STL)."""
    rows = {}
    for unit, s in tqdm(ctx.hourly.items(), total=ctx.hourly.shape[1], desc="STL"):
        s = s.loc[s.first_valid_index(): s.last_valid_index()].interpolate(limit_area="inside")
        daily = s.resample("D").mean().interpolate(limit_area="inside")
        rows[unit] = {
            "strength_daily": stl_strength(s, 24),
            "strength_weekly": stl_strength(daily, 7),
            "strength_annual": stl_strength(daily, 365) if len(daily) >= 730 else np.nan,
        }
    strength = pd.DataFrame(rows).T
    for column in strength:
        ctx.summary[column] = strength[column]

    order = strength["strength_daily"].sort_values(ascending=False, na_position="last").index
    fig = plt.figure(figsize=(13, 13))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1, 1.2], wspace=0.18)
    sub = GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[0], width_ratios=[0.6, 0.6, 10], wspace=0.02)
    bars = [fig.add_subplot(sub[0, i]) for i in (0, 1)]
    ax = fig.add_subplot(sub[0, 2])
    sns.heatmap(
        strength.loc[order].rename(columns=lambda c: c.replace("strength_", "")), ax=ax, cmap="rocket_r",
        vmin=0, vmax=1, yticklabels=False, cbar_kws={"label": "Seasonal strength", "orientation": "horizontal", "fraction": 0.03, "pad": 0.06},
    )
    ax.grid(False)
    ax.set_title("Seasonal strength per unit (sorted by daily)")
    side_bars(bars, ctx, order)

    ax = fig.add_subplot(gs[1])
    long = strength.reset_index(names="unit").melt(id_vars="unit", var_name="cycle", value_name="strength")
    long["cycle"] = long["cycle"].str.replace("strength_", "")
    long["dc_type"] = long["unit"].map(ctx.meta["dc_type"])
    sns.boxplot(data=long, x="cycle", y="strength", hue="dc_type", palette=ctx.palette["dc_type"], ax=ax, fliersize=0, width=0.6)
    sns.stripplot(data=long, x="cycle", y="strength", hue="dc_type", palette=ctx.palette["dc_type"], ax=ax, dodge=True, size=2.5, alpha=0.6, legend=False, edgecolor="black", linewidth=0.2)
    ax.set_ylim(0, 1)
    ax.set_title("Seasonal strength by cycle and type")
    ax.set_xlabel("")
    ax.set_ylabel("1 - Var(remainder) / Var(seasonal + remainder)")
    ax.text(0.99, 0.01, "annual needs 2+ years of data", transform=ax.transAxes, ha="right", fontsize=7, color="#555555")
    fig.suptitle("STL seasonal strength: daily (24 h), weekly (7 d), annual (365 d)", y=0.92, fontsize=11)
    save(fig, ctx, "06_seasonal_strength")


@step("data_quality")
def data_quality(ctx: Context) -> None:
    """09 - zeros, readings above 1, gaps, flat lines and level shifts."""
    h = ctx.hourly
    stats = pd.DataFrame(index=h.columns)
    stats["zero_share"] = ctx.summary["zero_share"] if "zero_share" in ctx.summary else (h == 0).sum() / h.notna().sum()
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
        found = jump[(absolute >= ctx.args.shift_threshold) & is_peak]
        events += [{"unit": unit, "week": week, "jump": value} for week, value in found.items()]
    events = pd.DataFrame(events, columns=["unit", "week", "jump"])
    events.to_csv(ctx.out / "level_shifts.csv", index=False)
    stats["level_shifts"] = events.groupby("unit").size().reindex(h.columns).fillna(0).astype(int)
    for column in stats:
        ctx.summary[column] = stats[column]

    panels = [
        ("zero_share", "Share of\nzero readings"),
        ("over_one_share", "Share of\nreadings > 1"),
        ("coverage", "Coverage of\nfull period"),
        ("longest_flatline_h", "Longest flat line\n(hours)"),
    ]
    fig = plt.figure(figsize=(14, 20))
    gs = GridSpec(len(panels) + 1, 1, figure=fig, height_ratios=[1] * len(panels) + [7], hspace=0.35)
    x = np.arange(len(h.columns))
    colors = unit_colors(ctx)
    axes = []
    for i, (column, label) in enumerate(panels):
        ax = fig.add_subplot(gs[i], sharex=axes[0] if axes else None)
        ax.bar(x, stats[column], color=colors, width=0.8)
        ax.set_ylabel(label, fontsize=8)
        ax.grid(axis="x", visible=False)
        ax.set_xticks(x, h.columns, fontsize=5.5, rotation=90) if i == len(panels) - 1 else ax.tick_params(labelbottom=False)
        axes.append(ax)
    axes[0].set_title("Data quality per data centre (colour = type)")
    axes[0].legend(handles=[Patch(color=c, label=l) for l, c in ctx.palette["dc_type"].items()], fontsize=7, loc="upper right")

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
    ax.set_title(f"Level shifts: change in 4-week median of at least {ctx.args.shift_threshold:g} (red = up, blue = down)")
    fig.colorbar(sc, ax=ax, fraction=0.02, pad=0.01, label="Change in utilisation")
    save(fig, ctx, "09_data_quality")


@step("forecastability")
def forecastability(ctx: Context) -> None:
    """08 - how well "same hour yesterday / last week" predicts each unit (a baseline for the model)."""
    cfg = ctx.cfg
    test_from = cfg.train_split + cfg.val_split
    result = {}
    for unit, s in ctx.hourly.items():
        valid = s.dropna().index
        cut = valid[int(len(valid) * test_from)]
        row = {}
        for lag in (24, 168):
            error = (s - s.shift(lag)).abs()
            row[f"naive{lag}_mae"] = error.mean()
            row[f"naive{lag}_mae_test"] = error.loc[cut:].mean()
        result[unit] = row
    result = pd.DataFrame(result).T
    result["naive168_rel_mae"] = result["naive168_mae"] / ctx.summary["mean"] if "mean" in ctx.summary else np.nan
    for column in result:
        ctx.summary[column] = result[column]

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [1.4, 1]})
    ranked = result["naive168_mae_test"].sort_values()
    x = np.arange(len(ranked))
    ax0.bar(x, ranked, color=unit_colors(ctx, units=ranked.index), width=0.8)
    ax0.axhline(ranked.median(), color="black", linestyle="--", linewidth=1, label=f"median {ranked.median():.3f}")
    worst = range(len(ranked) - 4, len(ranked))
    annotate_units(ax0, x[list(worst)], ranked.to_numpy()[list(worst)], ranked.index[list(worst)])
    ax0.set_xticks([])
    ax0.set_xlabel("Data centres ranked by error")
    ax0.set_ylabel("MAE of the seasonal-naive forecast (test period)")
    ax0.set_title('"Same hour last week" error per data centre')
    ax0.legend(handles=ax0.get_legend_handles_labels()[0] + group_legend(ctx), fontsize=7, ncol=2, loc="upper left")

    ax1.scatter(result["naive24_mae_test"], result["naive168_mae_test"], c=unit_colors(ctx, units=result.index), s=30, edgecolor="white", linewidth=0.4)
    top = max(result["naive24_mae_test"].max(), result["naive168_mae_test"].max())
    ax1.plot([0, top], [0, top], color="#888888", linestyle="--", linewidth=1)
    biggest = result["naive168_mae_test"].nlargest(5)
    annotate_units(ax1, result.loc[biggest.index, "naive24_mae_test"], biggest, biggest.index)
    ax1.set_xlabel("MAE of 'same hour yesterday' (lag 24)")
    ax1.set_ylabel("MAE of 'same hour last week' (lag 168)")
    ax1.set_title("Which past day predicts better? (below line: last week)")
    fig.tight_layout()
    save(fig, ctx, "08_forecastability")
    print(
        f"  seasonal-naive MAE, test period, median over units: "
        f"lag 24 = {result['naive24_mae_test'].median():.4f}, lag 168 = {result['naive168_mae_test'].median():.4f}"
    )


@step("calendar")
def calendar(ctx: Context) -> None:
    """10 - fleet-wide utilisation per day relative to each unit's own average."""
    daily = ctx.hourly.resample("D").mean()
    relative = daily / daily.mean()
    fleet = relative.median(axis=1).where(daily.notna().sum(axis=1) >= 20)
    fleet.rename("fleet_relative_utilisation").to_csv(ctx.out / "fleet_daily_index.csv")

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
    save(fig, ctx, "10_fleet_calendar")


@step("fingerprints")
def fingerprints(ctx: Context) -> None:
    """07 - group units by their behaviour. Uses the metrics of the steps that ran before."""
    features = [f for f in FINGERPRINT_FEATURES if f in ctx.summary]
    if len(features) < 3:
        print("  skipped: fewer than 3 metrics available (run the other steps first)")
        return
    idle = ctx.hourly.columns[~(ctx.hourly.std() > 0)]
    if len(idle):
        print(f"  excluded (constant readings): {list(idle)}")
    x = ctx.summary.drop(index=idle)[features]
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
    rank = pd.Series(ctx.summary.loc[units, "mean"].to_numpy()).groupby(labels).mean().rank().astype(int) - 1
    labels = rank.loc[labels].to_numpy()
    print(f"  {k} clusters (silhouette {scores[k]:.2f}; tried {', '.join(f'{a}: {b:.2f}' for a, b in scores.items())})")

    cluster_colors = sns.color_palette("colorblind", k)
    result = ctx.summary.loc[units].copy()
    result["cluster"] = labels + 1
    result["pc1"], result["pc2"] = pcs[:, 0], pcs[:, 1]
    result.to_csv(ctx.out / "fingerprints.csv")

    fig = plt.figure(figsize=(17, 6.5))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.2, 1, 1.1], wspace=0.28)
    ax = fig.add_subplot(gs[0])
    markers = dict(zip(sorted(ctx.meta["dc_type"].unique()), "os^D"))
    for dc_type, marker in markers.items():
        mask = (ctx.meta.loc[units, "dc_type"] == dc_type).to_numpy()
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
    profile = weekly_profiles(ctx)[units]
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
    save(fig, ctx, "07_fingerprints")

    if ctx.args.embeddings:
        embeddings_vs_fingerprints(ctx, z, units, labels, cluster_colors)


def embeddings_vs_fingerprints(ctx: Context, z: np.ndarray, units, labels, cluster_colors) -> None:
    """Compare the learned unit embeddings (embeddings.pkl) with the behavioural fingerprints."""
    emb = pd.read_pickle(ctx.args.embeddings).T.reindex(units)  # units x emb_size
    if emb.isna().any().any():
        print("  embeddings skipped: they do not cover all units")
        return
    e = emb.to_numpy()
    e = e - e.mean(axis=0)
    u, s, _ = np.linalg.svd(e, full_matrices=False)
    pcs = u * s
    d_fingerprint, d_embedding = pdist(z), pdist(emb.to_numpy())
    rho = spearmanr(d_fingerprint, d_embedding).statistic

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13, 5.5))
    ax0.scatter(pcs[:, 0], pcs[:, 1], c=[cluster_colors[c] for c in labels], s=40, edgecolor="white", linewidth=0.5)
    annotate_units(ax0, pcs[:, 0], pcs[:, 1], units, fontsize=5.5)
    ax0.set_xlabel("Embedding PC1")
    ax0.set_ylabel("Embedding PC2")
    ax0.set_title("Learned embeddings, coloured by behavioural cluster")
    ax1.hexbin(d_fingerprint, d_embedding, gridsize=35, cmap="mako_r", mincnt=1)
    ax1.set_xlabel("Distance between fingerprints")
    ax1.set_ylabel("Distance between embeddings")
    ax1.set_title(f"Pairwise distances (Spearman rho = {rho:.2f})")
    fig.tight_layout()
    save(fig, ctx, "07b_embeddings_vs_fingerprints")


# --------------------------------------------------------------------------- main


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="YAML config providing units, colors and split sizes")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--only", nargs="+", choices=list(STEPS), help="Run only these steps (default: all)")
    parser.add_argument("--max-lag", type=int, default=336, help="Longest autocorrelation lag in hours")
    parser.add_argument("--shift-threshold", type=float, default=0.1, help="Minimum change in utilisation to flag a level shift")
    parser.add_argument("--embeddings", type=Path, default=None, help="embeddings.pkl from optimize_hyperparameters.py, to compare with the fingerprints")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    args.output.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="paper")

    hourly, meta = load_hourly(args.data, cfg)
    ctx = Context(hourly=hourly, meta=meta, cfg=cfg, out=args.output, palette=build_palette(meta, cfg.colors), args=args)
    print(f"Loaded {hourly.shape[1]} data centres, {len(hourly)} hourly timestamps ({hourly.index[0]:%Y-%m-%d} to {hourly.index[-1]:%Y-%m-%d}).")

    for name, fn in STEPS.items():
        if args.only and name not in args.only:
            continue
        start = time.time()
        print(f"[{name}] {fn.__doc__}")
        fn(ctx)
        print(f"  done in {time.time() - start:.0f}s")

    summary_path = args.output / "unit_summary.csv"
    summary = ctx.summary
    if args.only and summary_path.exists():  # keep the columns of steps that did not run this time
        previous = pd.read_csv(summary_path, index_col="unit").drop(columns=["dc_type", "voltage"], errors="ignore")
        summary = previous.drop(columns=summary.columns, errors="ignore").join(summary, how="outer")
    summary.join(ctx.meta).to_csv(summary_path)
    print(f"Results written to {args.output.resolve()}")


if __name__ == "__main__":
    main()
