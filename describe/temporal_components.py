"""Temporal analysis of the hourly utilisation of the data centres selected in the config:
fleet trend over time, STL seasonal strength and the fleet-wide calendar.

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
from statsmodels.tsa.seasonal import STL
from tqdm import tqdm

from describe.utils.plot_utils import build_palette, heatmap_with_side_bars
from describe.utils.select_utils import load_sample_data


def stl_strength(values: pd.Series, period: int) -> float:
    """Strength of the seasonal component (Wang et al.): 1 - Var(R) / Var(S + R)."""
    try:
        res = STL(values.to_numpy(), period=period, robust=False).fit()
    except ValueError:
        return np.nan
    total = np.var(res.seasonal + res.resid)
    return max(0.0, 1 - np.var(res.resid) / total) if total > 0 else np.nan


# -------------------------------------------------------------------------- steps


def compute_trend(df: pd.DataFrame, meta: pd.DataFrame, palette: dict, hue:str) -> tuple[plt.Figure, pd.DataFrame]:
    """05 - fleet trend over time."""

    mean = df[units_of_type(meta, name)]

    fig, ax = plt.subplots(figsize=(17, 11))
    for name, color in palette[hue].items():
        block = daily[units_of_type(meta, name)]
        ax.fill_between(daily.index, smooth(block.quantile(0.25, axis=1)), smooth(block.quantile(0.75, axis=1)), color=color, alpha=0.2)
        ax.plot(daily.index, smooth(block.median(axis=1)), color=color, linewidth=1.8, label=f"{dc_type} (median, IQR band)")
    ax.set_ylabel("Utilisation factor (30-day rolling mean of daily means)")
    ax.set_title("Fleet utilisation over time")
    ax.set_ylim(0,1)
    ax.legend()

    fig.tight_layout()
    return fig, summary


def compute_seasonal_strength(df: pd.DataFrame, meta: pd.DataFrame, palette: dict, hue:str) -> None:
    """06 - how strongly each unit follows a daily, weekly and monthly cycle (STL)."""

    rows = {}
    for unit, s in tqdm(df.items(), total=df.shape[1], desc="STL"):
        s = s.loc[s.first_valid_index(): s.last_valid_index()].fillna(0)
        daily = s.resample("D").mean().interpolate(limit_area="inside")
        rows[unit] = {
            "strength_daily": stl_strength(s, 24),
            "strength_weekly": stl_strength(daily, 7),
            "strength_monthly": stl_strength(daily, 30),
        }
    summary = pd.DataFrame(rows).T

    # order = strength["strength_daily"].sort_values(ascending=False, na_position="last").index
    fig = plt.figure(figsize=(16, 17))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1, 1.4], wspace=0.25)
    ax = heatmap_with_side_bars(fig, gs[0], meta, palette, meta.index, width=10)
    sns.heatmap(
        # strength.loc[order].rename(columns=lambda c: c.replace("strength_", "")), ax=ax, cmap="rocket_r",
        strength.rename(columns=lambda c: c.replace("strength_", "")), ax=ax, cmap="rocket_r",
        vmin=0, vmax=1, yticklabels=False, cbar_kws={"label": "Seasonal strength", "fraction": 0.08, "pad": 0.03},
    )
    ax.grid(False)
    ax.set_title("Seasonal strength per unit", pad=60)

    ax = fig.add_subplot(gs[1])
    long = strength.reset_index(names="unit").melt(id_vars="unit", var_name="cycle", value_name="strength")
    long["cycle"] = long["cycle"].str.replace("strength_", "")
    long[hue] = long["unit"].map(meta["Type"])
    sns.boxplot(data=long, x="cycle", y="strength", hue="Type", palette=palette["Type"], ax=ax, fliersize=0, width=0.6)
    sns.stripplot(data=long, x="cycle", y="strength", hue="Type", palette=palette["Type"], ax=ax, dodge=True, size=2.5, alpha=0.6, legend=False, edgecolor="black", linewidth=0.2)
    ax.set_ylim(0, 1)
    ax.set_title("Seasonal strength by cycle and type")
    ax.set_xlabel("")
    ax.set_ylabel("1 - Var(remainder) / Var(seasonal + remainder)")
    ax.text(0.99, 0.01, "annual needs 2+ years of data", transform=ax.transAxes, ha="right", fontsize="small", color="#555555")

    fig.suptitle("STL seasonal strength: daily (24 h), weekly (7 d), monthly (30 d)", y=1.0)
    return fig, summary


def calendar(df: pd.DataFrame, out: Path) -> plt.Figure:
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


def typical_week(df: pd.DataFrame, meta: pd.DataFrame, palette: dict, hue:str) -> tuple[plt.Figure, pd.DataFrame]:
    """02 - typical week by data-centre type, and each unit's weekly shape."""
    
    profile = df.groupby(df.index.dayofweek * 24 + df.index.hour).mean()  # mean per hour of the week: 168 rows x units
    profile.index.name = "hour_of_week"

    local_hours = df.groupby(df.index.hour).mean()
    stats = pd.DataFrame({
    "daily_amp": (local_hours.max() - local_hours.min()) / df.mean(),
    "weekend_ratio": profile.iloc[5 * 24:].mean() / profile.iloc[: 5 * 24].mean(),
    })

    hues = sorted(meta[hue].unique())
    grids = {t: profile[units_of_type(meta, t)].mean(axis=1).to_numpy().reshape(7, 24) for t in hues}
    vmin, vmax = min(g.min() for g in grids.values()), max(g.max() for g in grids.values())

    fig = plt.figure(figsize=(16, 16))
    gs = GridSpec(2, len(hues), figure=fig, height_ratios=[1, 2.6], hspace=0.28)
    for j, t in enumerate(hues):
        ax = fig.add_subplot(gs[0, j])
        im = ax.imshow(grids[t], aspect="auto", cmap="rocket_r", vmin=vmin, vmax=vmax)
        ax.set_yticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
        ax.set_xticks(range(0, 24, 3))
        ax.set_xlabel("Hour of day (UK local time)")
        ax.set_title(f"{t}: mean utilisation\n({len(units_of_type(meta, t))} units)")
        ax.grid(False)
    fig.colorbar(im, ax=fig.axes[: len(hues)], fraction=0.02, pad=0.02, label="Utilisation ratio")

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
    handles = group_legend(palette)
    fig.legend(handles=handles, loc="lower center", fontsize="small", ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, 0.04))

    return fig, stats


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

    data_file = Path(getattr(cfg, "data_file", args.data))
    df, meta = load_sample_data(data_file, cfg)
    print(f"Loaded {df.shape[1]} data centres, {len(df)} timestamps ({df.index[0]:%Y-%m-%d} to {df.index[-1]:%Y-%m-%d}).")

    # create output directory and set plotting style
    save_path = Path(args.output)
    save_path.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="paper", rc=getattr(cfg, "rc_params", None))

    palette = build_palette(meta, cfg)
    hue = getattr(cfg, "hue", "Type")

    # fig05, stats05 = compute_trend(df, meta, palette, hue)
    # fig05.savefig(save_path / "05_trend.png")
    fig06, stats06 = compute_seasonal_strength(df, meta, palette, hue)
    fig06.savefig(save_path / "06_seasonal_strength.png")
    fig10 = calendar(df, save_path)
    fig10.savefig(save_path / "10_calendar.png")


if __name__ == "__main__":
    main()
