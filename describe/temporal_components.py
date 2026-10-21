"""Temporal analysis of the hourly utilisation of the data centres selected in the config:
fleet trend over time, trend and seasonal coefficients per unit and the fleet-wide calendar.

Data loading and plot styling follow statistical_analysis.py. Run from the repo root:

    python describe/temporal_components.py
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
from matplotlib.gridspec import GridSpec
from scipy.cluster.hierarchy import leaves_list, linkage

from shared.plot import build_palette, group_legend, heatmap_with_side_bars
from shared.select import load_sample_data


# -------------------------------------------------------------------------- steps


def compute_trend(df: pd.DataFrame, meta: pd.DataFrame, palette: dict, hue:str) -> tuple[plt.Figure, pd.DataFrame]:
    """05 - fleet trend over time."""

    #TODO: experiment with different rolling length and one subplot per hue category

    summary = {}

    fig, axes = plt.subplots(len(palette[hue]), 1, figsize=(17, 5*len(palette[hue])), sharex=True, sharey=True)
    for ax, (name, color) in zip(axes, palette[hue].items()):
        block = df[meta.index[meta[hue] == name]]
        # 6 months centred rolling mean of the daily median and quartiles across units
        bands = block.quantile([0.25, 0.5, 0.75], axis=1).T.rolling(30*6*24, center=True, min_periods=30*3*24).mean()
        summary[name] = bands[0.5]
        ax.fill_between(df.index, bands[0.25], bands[0.75], color=color, alpha=0.2)
        ax.plot(df.index, summary[name], color=color, linewidth=1.8, label=f"{name} (median, IQR band)")
    summary = pd.DataFrame(summary)
    ax.set_ylabel("Utilisation factor (6-months rolling mean)")
    ax.set_title("Fleet utilisation over time")
    ax.set_ylim(0,1)
    # ax.legend()

    fig.tight_layout()
    return fig, summary


def compute_seasonal_coefficients(df: pd.DataFrame, meta: pd.DataFrame, palette: dict, hue:str) -> tuple[plt.Figure, pd.DataFrame]:
    """06 - per-unit OLS of hourly utilisation on a linear trend and hour / weekday / month dummies.

    Each unit's load is divided by its mean before the fit, so coefficients are fractions of
    the unit's own level (0.1 = 10 % above its mean) and comparable across units. Dummy
    coefficients are centred within each block (sum-to-zero), so they read as the deviation
    of that hour, weekday or month from the unit's average one. The trend is the relative
    slope per year; the mean itself is reported (in utilisation) as the first column.
    """

    #TODO: simplify this plot and make it human-readable
    blocks = {
        "hour": (df.index.hour, [str(h) for h in range(24)]),
        "weekday": (df.index.dayofweek, ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]),
        "month": (df.index.month - 1, ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]),
    }
    # full one-hot per block; the first level of each is dropped in the fit and set to 0 afterwards
    dummies = [np.eye(len(labels))[codes] for codes, labels in blocks.values()]
    years = ((df.index - df.index[0]) / pd.Timedelta(days=365.25)).to_numpy()
    X_full = np.column_stack([np.ones(len(df)), years] + [d[:, 1:] for d in dummies])

    rows = {}
    for unit, s in df.items():
        valid = s.notna().to_numpy()
        X, y = X_full[valid], s.to_numpy()[valid]
        mean = y.mean()
        present = X.any(axis=0)  # e.g. months a unit has no data for
        beta = np.full(X.shape[1], np.nan)
        beta[present] = np.linalg.lstsq(X[:, present], y / mean, rcond=None)[0]

        coefs, start = {"mean": mean, "trend": beta[1]}, 2
        for (name, (_, labels)), d in zip(blocks.items(), dummies):
            # baseline level gets 0, then centre so the block sums to zero
            effects = np.concatenate([[0.0], beta[start: start + len(labels) - 1]])
            effects -= np.nanmean(effects)
            coefs.update({f"{name}_{label}": e for label, e in zip(labels, effects)})
            start += len(labels) - 1
        rows[unit] = coefs
    summary = pd.DataFrame(rows).T

    relative = summary.drop(columns="mean")
    seasonal = relative.drop(columns="trend")
    order = summary.index[leaves_list(linkage(seasonal.fillna(0).to_numpy(), "ward"))]
    limit = float(np.nanpercentile(relative.abs().to_numpy(), 98))

    fig = plt.figure(figsize=(19, 17))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[3, 44], wspace=0.01)

    # mean level: own sequential scale, values written in the cells
    ax_mean = heatmap_with_side_bars(fig, gs[0], meta, palette, order, width=1.2)
    ax_mean.imshow(summary.loc[order, ["mean"]].to_numpy(), aspect="auto", cmap="rocket_r", vmin=0, vmax=1)
    for i, value in enumerate(summary.loc[order, "mean"]):
        ax_mean.text(0, i, f"{value:.2f}", ha="center", va="center", fontsize=6, color="white" if value > 0.5 else "black")
    ax_mean.set_xticks([0], ["mean"], rotation=90, fontsize="small")
    ax_mean.set_yticks([])
    ax_mean.grid(False)

    ax = fig.add_subplot(gs[1])
    cmap = plt.get_cmap("vlag").copy()
    cmap.set_bad("#e6e6e6")
    im = ax.imshow(np.ma.masked_invalid(relative.loc[order].to_numpy()), aspect="auto", cmap=cmap,
                   vmin=-limit, vmax=limit, interpolation="nearest")

    # white separators between the trend column and each dummy block, block names on top
    edges = np.cumsum([1] + [len(labels) for _, labels in blocks.values()])
    for edge in edges[:-1]:
        ax.axvline(edge - 0.5, color="white", linewidth=2)
    for name, left, right in zip(["trend", *blocks], np.r_[0, edges[:-1]], edges):
        ax.text((left + right - 1) / 2, -1, name, ha="center", va="bottom", fontweight="bold")
    labels = ["slope/yr"] + [label for _, block_labels in blocks.values() for label in block_labels]
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize="small")
    ax.set_yticks([])
    ax.grid(False)
    fig.suptitle("Trend and seasonal coefficients per data centre\n"
                 "(OLS on hourly utilisation / unit mean; dummies centred per block; clustered by seasonal profile; grey = no data)", y=0.95)
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01, label="Coefficient (fraction of unit mean; trend per year)")
    handles = group_legend(palette)
    fig.legend(handles=handles, loc="lower center", fontsize="small", ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, 0.02))
    return fig, summary


def calendar(df: pd.DataFrame, out: Path) -> plt.Figure:
    #TODO: add weather for the week to highlight the correlation with temperatures
    """10 - fleet-wide utilisation per day relative to each unit's own average."""
    daily = df.resample("D").mean()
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
    return fig


# def typical_week(df: pd.DataFrame, meta: pd.DataFrame, palette: dict, hue:str) -> tuple[plt.Figure, pd.DataFrame]:
#     """02 - typical week by data-centre type, and each unit's weekly shape."""
    
#     profile = df.groupby(df.index.dayofweek * 24 + df.index.hour).mean()  # mean per hour of the week: 168 rows x units
#     profile.index.name = "hour_of_week"

#     local_hours = df.groupby(df.index.hour).mean()
#     stats = pd.DataFrame({
#     "daily_amp": (local_hours.max() - local_hours.min()) / df.mean(),
#     "weekend_ratio": profile.iloc[5 * 24:].mean() / profile.iloc[: 5 * 24].mean(),
#     })

#     hues = sorted(meta[hue].unique())
#     grids = {t: profile[meta.index[meta[hue] == t]].mean(axis=1).to_numpy().reshape(7, 24) for t in hues}
#     vmin, vmax = min(g.min() for g in grids.values()), max(g.max() for g in grids.values())

#     fig = plt.figure(figsize=(16, 16))
#     gs = GridSpec(2, len(hues), figure=fig, height_ratios=[1, 2.6], hspace=0.28)
#     for j, t in enumerate(hues):
#         ax = fig.add_subplot(gs[0, j])
#         im = ax.imshow(grids[t], aspect="auto", cmap="rocket_r", vmin=vmin, vmax=vmax)
#         ax.set_yticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
#         ax.set_xticks(range(0, 24, 3))
#         ax.set_xlabel("Hour of day (UK local time)")
#         ax.set_title(f"{t}: mean utilisation\n({(meta[hue] == t).sum()} units)")
#         ax.grid(False)
#     fig.colorbar(im, ax=fig.axes[: len(hues)], fraction=0.02, pad=0.02, label="Utilisation ratio")

#     # min-max scale each unit to [0, 1]; constant units become NaN (drawn grey)
#     scaled = (profile - profile.min()) / (profile.max() - profile.min()).replace(0, np.nan)
#     order = scaled.columns[leaves_list(linkage(scaled.fillna(0.5).T.to_numpy(), "ward"))]
#     ax = heatmap_with_side_bars(fig, gs[1, :], meta, palette, order)
#     cmap = plt.get_cmap("rocket_r").copy()
#     cmap.set_bad("#e6e6e6")
#     im = ax.imshow(np.ma.masked_invalid(scaled[order].T.to_numpy()), aspect="auto", cmap=cmap, interpolation="nearest")
#     ax.set_yticks([])
#     ax.set_xticks(np.arange(7) * 24 + 12, ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
#     for d in range(1, 7):
#         ax.axvline(d * 24 - 0.5, color="white", linewidth=0.8)
#     ax.grid(False)
#     ax.set_title("Weekly shape of each data centre\n(scaled 0-1 per unit, clustered by shape; grey = constant)")
#     fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01, label="Scaled utilisation")
#     handles = group_legend(palette)
#     fig.legend(handles=handles, loc="lower center", fontsize="small", ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, 0.04))

#     return fig, stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=str, default="input/config.yaml")
    parser.add_argument("--data", type=str, default="input/raw/ukpn-data-centre-demand-profiles.parquet")
    parser.add_argument("--output", type=str, default="output/statistics")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(Path(args.config), "r") as f:
        cfg = SimpleNamespace(**yaml.safe_load(f))

    data_path = Path(getattr(cfg, "data_path", args.data))
    df, meta = load_sample_data(data_path, cfg)
    print(f"Loaded {df.shape[1]} data centres, {len(df)} timestamps ({df.index[0]:%Y-%m-%d} to {df.index[-1]:%Y-%m-%d}).")

    # create output directory and set plotting style
    save_path = Path(args.output)
    save_path.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="paper", rc=getattr(cfg, "rc_params", None))

    palette = build_palette(meta, cfg)
    hue = getattr(cfg, "hue", "Type")

    fig05, stats05 = compute_trend(df, meta, palette, hue)
    fig05.savefig(save_path / "05_trend.png")
    fig06, stats06 = compute_seasonal_coefficients(df, meta, palette, hue)
    fig06.savefig(save_path / "06_seasonal_coefficients.png")
    stats06.to_csv(save_path / "06_seasonal_coefficients.csv")
    fig10 = calendar(df, save_path)
    fig10.savefig(save_path / "10_calendar.png")


if __name__ == "__main__":
    main()
