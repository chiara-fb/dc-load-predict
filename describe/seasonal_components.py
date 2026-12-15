"""Temporal analysis of the hourly utilisation of the data centres selected in the config:
fleet trend over time, trend and seasonal coefficients per unit and the fleet-wide calendar.

Data loading and plot styling follow statistical_analysis.py. Run from the repo root:

    python describe/seasonal_components.py
"""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
import numpy as np
import pandas as pd
import seaborn as sns
import yaml
from matplotlib.patches import Patch, Rectangle

from shared.plot import build_palette
from shared.select import load_sample_data



def compute_weather_effects(df: pd.DataFrame, weather: pd.DataFrame,
                            tvar:str = "tavg", threshold: int = 20,
                            relative:bool = False) -> pd.DataFrame:
    """Effect of hot days on daily utilisation.  
    Regresses the daily mean utilisation on the degrees above `threshold`, with month and weekend controls:
    Returns one row per regression: nobs, r2, r2_adj, coef and pvalue of `hot`
    (the change in utilisation per additional degree above the threshold).
    """

    daily = df.resample("D").mean()
    if relative: 
        daily *= (1 / daily.mean().clip(lower=0.01))

    temp = weather[tvar].resample("D").mean()

    panel = daily.stack().rename("y").rename_axis(["date", "unit"]).reset_index() 
    panel["temp"] = panel["date"].map(temp)
    panel = panel.dropna(subset=["y", "temp"])  
    panel["month"] = panel["date"].dt.month
    panel["weekend"] = (panel["date"].dt.dayofweek >= 5).astype(int)
    panel["hot"] = (panel["temp"] - threshold).clip(lower=0)

    res = smf.ols("y ~ C(month) + weekend + hot + C(unit)", data=panel).fit(
        cov_type="cluster",
        cov_kwds={"groups": panel["unit"].factorize()[0]},  # SE are clustered by unit
        ) 

    summary = {}
    summary["all"] = {
        "nobs": int(res.nobs), "r2": res.rsquared, "r2_adj": res.rsquared_adj,
        "coef": res.params["hot"], "pvalue": res.pvalues["hot"]}
    
    for unit, sub in panel.groupby("unit"):  # unit-level regressions
        r = smf.ols("y ~ C(month) + weekend + hot", data=sub.sort_values("date")).fit()
        summary[unit] = {
            "nobs": int(r.nobs), "r2": r.rsquared, "r2_adj": r.rsquared_adj,
            "coef": r.params["hot"], "pvalue": r.pvalues["hot"]}

    return pd.DataFrame.from_dict(summary, orient="index").rename_axis("unit") 


def calendar(df: pd.DataFrame, weather: pd.DataFrame,
             figsize: tuple[float, float] | None = None) -> plt.Figure:
    """Fleet-wide utilisation per day relative to each unit's own average in that year.
    Days with average temperature above 20 degC are framed in yellow."""

    daily = df.resample("D").mean()
    # each unit's own mean within the same calendar year, so level shifts between years drop out
    daily_rel = daily / daily.groupby(daily.index.year).transform("mean")
    median = daily_rel.median(axis=1)
    if weather is not None:
        weather = weather.resample("D").first()
        hot = weather["tavg_above_20"]

    deviation = float(np.nanpercentile((median - 1).abs(), 98))
    print("Deviation:", deviation)
    years = df.index.year.unique()
    # fig, axes = plt.subplots(len(years), 1, figsize=(16, 2.8 * len(years)), squeeze=False)
    fig, axes = plt.subplots(len(years), 1, figsize=figsize or (16, 3.1 * len(years)), squeeze=False)  
    for ax, year in zip(axes[:, 0], years):
        days = median[median.index.year == year]
        jan1 = pd.Timestamp(year=year, month=1, day=1)
        rows = days.index.dayofweek
        cols = (days.index.dayofyear - 1 + jan1.dayofweek) // 7
        grid = np.full((7, 54), np.nan)
        grid[rows, cols] = days.to_numpy()
        sns.heatmap(grid, ax=ax, cmap="vlag", vmin=1 - deviation, vmax=1 + deviation, cbar=False)
        # seaborn draws cell (r, c) between c..c+1 and r..r+1
        if weather is not None: 
            # boolean mask: a 0/1 int array would be used as positional indices instead
            is_hot = hot.reindex(days.index).fillna(0).astype(bool).to_numpy()
            for r, c in zip(rows[is_hot], cols[is_hot]):
                ax.add_patch(Rectangle((c, r), 1, 1, fill=False, edgecolor="gold", linewidth=2))

        month_starts = pd.date_range(jan1, periods=12, freq="MS")
        ax.set_xticks((month_starts.dayofyear - 1 + jan1.dayofweek) // 7, month_starts.strftime("%b"))
        ax.set_yticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], fontsize="small")
        ax.set_ylabel(str(year), rotation=0, labelpad=22, fontweight="bold")
        ax.grid(False)
    fig.subplots_adjust(top=0.93, bottom=0.17, hspace=0.4)
    # one shared horizontal colorbar below the panels, the hot-day legend to its right
    cax = fig.add_axes([0.4, 0.06, 0.4, 0.02])
    fig.colorbar(axes[0, 0].collections[0], cax=cax, orientation="horizontal",
                 label="Median relative utilisation rate (each unit scaled by its own early mean)")

    hot_handle = Patch(facecolor="none", edgecolor="gold", linewidth=2,
                        label="Average daily temperature above 20 °C")

    fig.legend(handles=[hot_handle], loc="center left", bbox_to_anchor=(0.125, 0.07), frameon=False)
    fig.suptitle(f"Sample median utilisation rate ({years[0]}-{years[-1]})")
    return fig



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=str, default="input/config.yaml")
    parser.add_argument("--data", type=str, default="input/raw/ukpn-data-centre-demand-profiles.parquet")
    # here uses *real values* for the statistical analysis
    parser.add_argument("--weather", type=str, default="input/weather.parquet")
    parser.add_argument("--output", type=str, default="output/seasonal")
    parser.add_argument("--relative_effect", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(Path(args.config), "r") as f:
        cfg = SimpleNamespace(**yaml.safe_load(f))

    data_path = Path(getattr(cfg, "data_path", args.data))
    df, meta = load_sample_data(data_path, cfg)
    weather = pd.read_parquet(args.weather)
    print(f"Loaded {df.shape[1]} data centres, {len(df)} timestamps ({df.index[0]:%Y-%m-%d} to {df.index[-1]:%Y-%m-%d}).")

    # create output directory and set plotting style
    save_path = Path(args.output)
    save_path.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="paper", rc=getattr(cfg, "rc_params", None))

    palette = build_palette(meta, cfg)
    hue = getattr(cfg, "hue", "Type")

    regr_hot = compute_weather_effects(df, weather, relative=args.relative_effect)
    regr_hot.to_csv(save_path / f"weather_regression{'_rel' if args.relative_effect else ''}.csv")
    fig_hot = calendar(df, weather)
    fig_hot.savefig(save_path / "calendar.svg")


if __name__ == "__main__":
    main()
