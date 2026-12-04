"""Figures for the paper, with one width, one set of font sizes and one colour per model, saved as PDF.

    python evaluate/paper_figures.py                                # all figures
    python evaluate/paper_figures.py --only rmse_by_hour peak_outcome

Figures written to --output:
    distribution.pdf  units ranked by median utilisation (describe/statistical_analysis.distribution)
    calendar.pdf      fleet median relative utilisation per day (describe/seasonal_components.calendar)
    rmse_by_hour.pdf  test RMSE by hour of the forecast day (notebooks/forecast_analysis.ipynb)
    peak_outcome.pdf  hourly peak forecast outcome in the test year, units with > 10 peak hours
                      (notebooks/peak_analysis.ipynb)
    site_capacity.pdf one dot per data centre: maximum load against mean headroom (MW), size =
                      mean daily standard deviation, scaled by the mean Ornaq capacity of the
                      voltage level  #CLAUDE: new

Every figure has a figure-level title (suptitle), all in the same font size. Fonts are embedded
as TrueType (pdf.fonttype = 42), so the text stays selectable and journal checks accept the PDF.
"""
#CLAUDE: new script that collects the paper figures in one consistent style

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml
from matplotlib.collections import PathCollection
from matplotlib.colors import BoundaryNorm, ListedColormap, to_hex, to_rgb
from matplotlib.patches import Patch

# describe/ is not part of the installed package, so the repo root goes on the path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from describe.seasonal_components import calendar  # noqa: E402
from describe.statistical_analysis import distribution  # noqa: E402
from shared.data import compute_peak_hours  # noqa: E402
from shared.plot import build_palette  # noqa: E402
from shared.select import load_sample_data  # noqa: E402


FIGURES = ("distribution", "calendar", "rmse_by_hour", "peak_outcome", "site_capacity")  #CLAUDE: + site_capacity

WIDTH = 7.0  # inches, full text width of a two-column paper; every figure uses it

PAPER_RC = {
    "font.size": 10,
    "axes.titlesize": 10,
    "axes.labelsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "legend.title_fontsize": 10,
    "figure.titlesize": 14,
    "lines.linewidth": 1.2,
    "lines.markersize": 4,
    "pdf.fonttype": 42, 
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
}

# models shown in each figure: file name suffix -> label in the paper
RMSE_MODELS = {"persistence": "Persistence", "regression": "Regression",
               "chronos": "Chronos-2", "encdecbest32": "Encdec-DC"}
PEAK_MODELS = {"chronos": "Chronos-2", "encdec": "Encdec-DC"}

# one colour per model label, the same in every figure (indices into cfg.colors)
# MODEL_COLOR_INDEX = {"Persistence": 8, "Regression": 6, "Chronos-2": 0, "Encdec-DC": 1}

# peak forecast outcome: 0 = TN, 1 = FP, 2 = FN, 3 = TP
OUTCOMES = ["No peak", "False peak", "Missed peak", "True peak"]
#CLAUDE: the grey of the IQR band in distribution (#666666 at alpha 0.4 on white, i.e. #c2c2c2)
# replaces the former "No peak" grey #ecebe6, so all figures share one grey
IQR_GREY = to_hex(0.4 * np.array(to_rgb("#666666")) + 0.6)
COLORS = [IQR_GREY, "#eda100", "#e34948", "#1baf7a"]
PROB_THRESHOLD = 0.5  # an hour is forecast as a peak if its probability is at least this


def load_errors(forecast_dir: Path) -> pd.DataFrame:
    """Hourly errors of every errors_*.csv in forecast_dir, one column per model, on the hours
    that all models forecast (as in the notebooks). Index: (timestamp UTC-naive, item_id)."""
    errors = [
        pd.read_csv(f, parse_dates=["timestamp"], index_col=["timestamp", "item_id"])["error"]
        .rename(f.stem.split("_")[-1])
        for f in sorted(forecast_dir.glob("errors_*.csv"))
    ]
    return pd.concat(errors, axis=1).dropna()


def paper_distribution(df: pd.DataFrame, meta: pd.DataFrame, palette: dict, hue: str) -> plt.Figure:
    """Units ranked by median utilisation, with the IQR band."""
    fig, _ = distribution(df, meta, palette, hue, figsize=(WIDTH, 3.6))
    ax = fig.axes[0]
    for coll in ax.collections:  # the median markers; the IQR band is a PolyCollection
        if isinstance(coll, PathCollection):
            coll.set_sizes([18])
    fig.tight_layout()
    return fig


def paper_calendar(df: pd.DataFrame, weather: pd.DataFrame | None) -> plt.Figure:
    """Fleet median utilisation per day relative to each unit's yearly mean, one panel per year."""
    fig = calendar(df, weather, figsize=(WIDTH, 7))
    *panels, cax = fig.axes  # the colorbar axis is added last
    for ax in panels:
        for patch in ax.patches:  # hot-day frames
            patch.set_linewidth(0.8)
    # colorbar on the right, hot-day legend on the left, so they do not overlap at this width
    cax.set_position([0.52, 0.06, 0.4, 0.02])
    cax.set_xlabel("Median utilisation (each DC scaled by its yearly mean)")
    for legend in fig.legends:
        legend.set_bbox_to_anchor((0.02, 0.07))
        for handle in legend.legend_handles:
            handle.set_linewidth(0.8)
    return fig


def rmse_by_hour(forecast_dir: Path, cfg: SimpleNamespace) -> plt.Figure:
    """Test RMSE by local hour of the forecast day."""
    errors = load_errors(forecast_dir).reset_index()
    test = errors[errors["timestamp"].dt.year == cfg.years[-1]]
    # timestamps are UTC; forecasts are issued at local midnight, so the local hour is the hour of the forecast day
    hour = test["timestamp"].dt.tz_localize("UTC").dt.tz_convert("Europe/London").dt.hour.rename("hour")
    rmse = test[list(RMSE_MODELS)].pow(2).groupby(hour).mean().pow(0.5)

    fig, ax = plt.subplots(figsize=(WIDTH, 2.8))
    for i, (model, label) in enumerate(RMSE_MODELS.items()):
        ax.plot(rmse.index, rmse[model], color=COLORS[i],
                marker="o", label=label)
    ax.set_xticks(range(0, 24, 3))
    ax.set(xlim=(-0.5, 23.5), xlabel="Hour of the day", ylabel="Test RMSE")
    #CLAUDE: title added; legend moved below the axes (as in peak_outcome) so it does not collide with the title
    fig.suptitle(f"Test RMSE by hour of the day ({cfg.years[-1]})")
    fig.legend(ncol=len(RMSE_MODELS), loc="lower center", bbox_to_anchor=(0.5, 0.0), frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return fig


def peak_outcome(df: pd.DataFrame, peak_dir: Path, cfg: SimpleNamespace, min_peaks: int = 10) -> plt.Figure:
    """Outcome of every hourly peak forecast in the test year, one row per unit with more than
    min_peaks peak hours (most peaks on top), one panel per model."""
    # true peak hours per unit, on the UTC-naive timestamps of the error files
    is_peak = {}
    for unit in df.columns:
        s = compute_peak_hours(df[unit].dropna(), cfg)
        s.index = s.index.tz_convert("UTC").tz_localize(None)
        is_peak[unit] = s
    is_peak = pd.concat(is_peak, names=["item_id", "timestamp"]).rename("is_peak")
    errors = load_errors(peak_dir).join(is_peak.swaplevel(), how="inner").reset_index()

    year = cfg.years[-1]
    test = errors[errors["timestamp"].dt.year == year]
    n_peaks = test.groupby("item_id")["is_peak"].sum().sort_values(ascending=False)
    order = n_peaks[n_peaks > min_peaks].index
    test = test[test["item_id"].isin(order)]
    true_peak = test["is_peak"].astype(bool)
    # every hour of the year as a column, so column i is hour i and the month ticks are exact
    hours = pd.date_range(f"{year}-01-01", f"{year}-12-31 23:00", freq="h")

    cmap = ListedColormap(COLORS)
    cmap.set_bad("white")  # hours without a forecast
    norm = BoundaryNorm(np.arange(-0.5, len(OUTCOMES)), cmap.N)

    fig, axes = plt.subplots(len(PEAK_MODELS), 1, figsize=(WIDTH, 4.2), sharex=True)
    for ax, (model, label) in zip(axes, PEAK_MODELS.items()):
        pred_peak = (test[model] + test["is_peak"]) >= PROB_THRESHOLD  # probability = error + target
        code = 2 * true_peak.astype(int) + pred_peak.astype(int)
        block = (test.assign(code=code)
                 .pivot(index="item_id", columns="timestamp", values="code")
                 .reindex(index=order, columns=hours))
        # imshow with interpolation="none" embeds one raster image in the PDF, instead of one
        # vector path per cell, and keeps every hour (no resampling to the figure dpi)
        ax.imshow(np.ma.masked_invalid(block.to_numpy(dtype=float)), cmap=cmap, norm=norm,
                  aspect="auto", interpolation="none")
        ax.set_yticks([])
        ax.set_ylabel(f"Units with >10 peaks")
        ax.set_title(label, loc="center")
        ax.grid(False)

    month_starts = pd.date_range(f"{year}-01-01", periods=12, freq="MS")
    axes[-1].set_xticks(hours.get_indexer(month_starts), month_starts.strftime("%b"))
    fig.legend([Patch(color=c) for c in COLORS], OUTCOMES, loc="lower center",
               ncol=len(OUTCOMES), frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(f"Hourly peak forecast ({year})")  #CLAUDE: title added
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig


#CLAUDE: was a KDE of the Ornaq site capacities; now one dot per data centre of the sample
def unit_capacity_stats(df: pd.DataFrame, meta: pd.DataFrame, sites: pd.DataFrame) -> pd.DataFrame:
    """Per data centre of the sample, in MW: utilisation statistics times the mean Ornaq capacity of
    its voltage level (the series are anonymised, so a unit's own capacity is unknown).
        max_load      maximum hourly utilisation x capacity
        mean_headroom (1 - mean utilisation) x capacity
        daily_std     mean over days of the within-day standard deviation of utilisation x capacity
    """
    capacity = sites.groupby("Voltage")["Capacity (MW)"].mean()
    cap = meta["Voltage"].map(capacity)
    return pd.DataFrame({
        "voltage": meta["Voltage"],
        "capacity": cap,
        "max_load": df.max() * cap,
        "mean_headroom": (1 - df.mean()) * cap,
        "daily_std": df.resample("D").std().mean() * cap,
    })


def site_capacity(df: pd.DataFrame, meta: pd.DataFrame, sites: pd.DataFrame, palette: dict) -> plt.Figure:
    """One dot per data centre: maximum load (x) against mean headroom (y), both in MW on log axes;
    dot area proportional to the mean daily standard deviation; colour by voltage level."""
    stats = unit_capacity_stats(df, meta, sites)
    order = [v for v in ("Low", "High", "Extra-High") if v in set(stats["voltage"])]
    top = stats["daily_std"].max()
    min_size = 6                                     # points^2, so that the smallest dots stay visible

    def area(std):
        return min_size + 300 * std / top            # the largest dot is about 300 points^2

    fig, ax = plt.subplots(figsize=(WIDTH, 4.6))   #CLAUDE: taller, the axes are now square
    for v in order:
        s = stats[stats["voltage"] == v]
        ax.scatter(s["max_load"], s["mean_headroom"], s=area(s["daily_std"]), color=palette[v],
                   alpha=0.7, edgecolor="white", linewidth=0.6)
    ax.set(xscale="log", yscale="log", xlabel="Maximum load (MW)", ylabel="Mean headroom (MW)")
    #CLAUDE: dashed line is now an OLS fit over all units on the log scale, log10(y) = a + b log10(x),
    # i.e. y = 10^a x^b, a straight line on the log-log axes (replaces the diagonal and equal axes)
    lx, ly = np.log10(stats["max_load"]), np.log10(stats["mean_headroom"])
    b, a = np.polyfit(lx, ly, 1)
    r2 = np.corrcoef(lx, ly)[0, 1] ** 2
    x = np.geomspace(stats["max_load"].min(), stats["max_load"].max(), 100)
    ax.plot(x, 10 ** a * x ** b, color="#5f5e5a", lw=0.9, ls="--", zorder=0,
            label=f"$y = {10 ** a:.2f}\\,x^{{{b:.2f}}}$ ($R^2 = {r2:.2f}$)")
    fit_legend = ax.legend(loc="lower right", frameon=False, fontsize="small")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(lambda value, _: f"{value:,.0f}" if value >= 1 else f"{value:g}")

    # colour legend (voltage level, units, assumed capacity) below; size legend on the right
    colours = [Patch(color=palette[v], alpha=0.7,
                     label=f"{v} (n={(stats['voltage'] == v).sum()}, "
                           f"{stats.loc[stats['voltage'] == v, 'capacity'].iloc[0]:.1f} MW)") for v in order]
    fig.legend(handles=colours, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=len(order), frameon=False)
    ref = [r for r in (0.05, 0.25, 0.5) if r <= top]
    sizes = [ax.scatter([], [], s=area(r), color=IQR_GREY, edgecolor="white", label=f"{r:g} MW") for r in ref]
    ax.legend(handles=sizes, title="Mean daily\nstd. dev.", loc="upper left", bbox_to_anchor=(1.01, 1),
              frameon=False, labelspacing=1.2)
    ax.add_artist(fit_legend)   #CLAUDE: keep the fit legend next to the size legend
    fig.suptitle("Load and headroom of the data centres in the sample")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=str, default="input/config.yaml")
    parser.add_argument("--data", type=str, default="input/raw/ukpn-data-centre-demand-profiles.parquet")
    parser.add_argument("--weather", type=str, default="input/weather.parquet")
    parser.add_argument("--forecasts", type=str, default="output/forecasts")
    parser.add_argument("--peak-forecasts", type=str, default="output/forecasts/peak")
    parser.add_argument("--sites", type=str, default="input/sites.parquet")  #CLAUDE: Ornaq sites for site_capacity
    parser.add_argument("--output", type=str, default="output/paper")
    parser.add_argument("--only", type=str, nargs="+", choices=FIGURES, default=FIGURES)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(Path(args.config), "r") as f:
        cfg = SimpleNamespace(**yaml.safe_load(f))

    sns.set_theme(style="whitegrid", context="paper", rc=PAPER_RC)
    save_path = Path(args.output)
    save_path.mkdir(parents=True, exist_ok=True)

    df, meta = None, None
    #CLAUDE: + site_capacity, which takes its voltage colours from build_palette(meta, ...)
    if set(args.only) & {"distribution", "calendar", "peak_outcome", "site_capacity"}:
        df, meta = load_sample_data(Path(getattr(cfg, "data_path", args.data)), cfg)

    makers = {
        "distribution": lambda: paper_distribution(df, meta, build_palette(meta, cfg), getattr(cfg, "hue", "Type")),
        "calendar": lambda: paper_calendar(df, pd.read_parquet(args.weather)),
        "rmse_by_hour": lambda: rmse_by_hour(Path(args.forecasts), cfg),
        "peak_outcome": lambda: peak_outcome(df, Path(args.peak_forecasts), cfg),
        "site_capacity": lambda: site_capacity(df, meta, pd.read_parquet(args.sites), build_palette(meta, cfg)["Voltage"]),  #CLAUDE: scatter
    }
    for name in args.only:
        fig = makers[name]()
        fig.savefig(save_path / f"{name}.pdf", format="pdf")  #CLAUDE: was .svg
        plt.close(fig)
        print(f"Saved {save_path / f'{name}.pdf'}")


if __name__ == "__main__":
    main()
