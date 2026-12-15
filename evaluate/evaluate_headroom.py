"""Plausible aggregate load and headroom (MW) of the UKPN data centres, per voltage level.

Row 1, informed by site capacities: each utilisation series of a voltage level is weighted
      by the Capacity (MW) of one site of the same voltage in input/sites.parquet (each site
      used once); the series left over get the lower or the upper bound of VOLTAGE_RANGES.
      The band spans all possible site-to-series assignments.
  Row 2, bounds only: sum of the series of a voltage level x lower / upper bound.
Voltage levels are stacked (Low, High, Extra-High): solid = lower bound, light = up to the upper bound.

All assignments are covered without enumerating them (49 High series and 30 High sites alone
give more than 10^40). At every hour the smallest total pairs the largest weights with the
smallest utilisation, the largest total pairs the largest weights with the largest utilisation
(rearrangement inequality), so the per-hour minimum and maximum over all assignments are exact.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml
from matplotlib.patches import Patch    #CLAUDE: legend of range_plot
import json                                                     #CLAUDE: site_map
from matplotlib.patches import PathPatch, Rectangle             #CLAUDE: site_map
from matplotlib.path import Path as MplPath                     #CLAUDE: site_map
from pyproj import Transformer                                  #CLAUDE: site_map
from shapely.geometry import shape                              #CLAUDE: site_map
from shapely.ops import transform as shp_transform, unary_union #CLAUDE: site_map
from shared.plot import build_palette
from shared.select import load_sample_data

## This needs to be aligned with the voltage levels in input/sites.parquet, which are used to weight the utilisation series.
VOLTAGE_RANGES = {"Low":  (0.1, 1),
                  "High": (1, 50),
                  "Extra-High": (50, 150)}



def capacity_range(x: pd.DataFrame, capacities, low: float, high: float, sort_by: str = "hour") -> tuple[pd.Series, pd.Series]:
    """Row 1: per hour, minimum and maximum of sum_i w_i x_i over all assignments of the site
    capacities to the series (each site once; series without a site get `low` or `high`).
    Missing values count as 0, so an hour without a reading adds nothing."""
    caps = np.sort(np.asarray(capacities, dtype=float))
    w_min = np.sort(np.concatenate([caps, np.full(x.shape[1] - len(caps), low)]))
    w_max = np.sort(np.concatenate([caps, np.full(x.shape[1] - len(caps), high)]))

    values = x.fillna(0).to_numpy()
    if sort_by == "hour": 
        values = np.sort(values, axis=1)        # ascending per hour
    else: 
        # stat = getattr(x, sort_by)(axis=0, skipna=True)    # e.g. mean or median per series
        # stat = getattr(np, sort_by)(values, axis=0)         # e.g. mean or median per series
        sort = np.argsort(getattr(np, sort_by)(values, axis=0))  # e.g. mean or median per series
        values = values[:, sort]           # ascending over series
    
    lower = values @ w_min[::-1]                            # largest weight x smallest value
    upper = values @ w_max                                  # largest weight x largest value
    empty = x.isna().all(axis=1).to_numpy()
    lower[empty] = upper[empty] = np.nan
    return pd.Series(lower, index=x.index), pd.Series(upper, index=x.index)


def site_capacity_stats(sites: pd.DataFrame, vbounds: dict = VOLTAGE_RANGES) -> pd.DataFrame:
    """Capacity (MW) of the sites in input/sites.parquet per voltage level and in total: number of
    sites, of sites with a capacity figure and of those whose figure is estimated (Capacity
    description starts with "Estimated"), sum, min, median, mean and max, and the assumed bounds
    of the voltage level for comparison."""
    cap = sites["Capacity (MW)"]
    estimated = sites["Capacity description"].str.startswith("Estimated", na=False) & cap.notna()
    groups = {**{v: sites["Voltage"] == v for v in vbounds}, "Total": sites["Voltage"].isin(list(vbounds))}
    rows = {}
    for v, mask in groups.items():
        c = cap[mask]
        rows[v] = {"sites": int(mask.sum()), "with_capacity": int(c.notna().sum()),
                   "estimated": int(estimated[mask].sum()), "sum": c.sum(), "min": c.min(),
                   "median": c.median(), "mean": c.mean(), "max": c.max(),
                   "bound_low": vbounds[v][0] if v in vbounds else np.nan,
                   "bound_high": vbounds[v][1] if v in vbounds else np.nan}
    return pd.DataFrame(rows).T.rename_axis("voltage")


LICENCE_AREAS = {"EPN": "Eastern", "LPN": "London", "SPN": "South Eastern"}
AREA_GREYS = {"EPN": "#dad9d3", "LPN": "#c9c8c2", "SPN": "#d2d1cb"}   

def _polygon_patch(geom, **kwargs) -> PathPatch:
    """One patch for a (Multi)Polygon, holes included."""
    polys = getattr(geom, "geoms", [geom])
    rings = [r for p in polys for r in (p.exterior, *p.interiors)]
    path = MplPath.make_compound_path(*[MplPath(np.asarray(r.coords)[:, :2], closed=True) for r in rings])
    return PathPatch(path, **kwargs)


def site_map(sites: pd.DataFrame, areas_path: Path, palette: dict, gb_path: Path | None = None,
             figsize: tuple[float, float] = (7.0, 4.2)) -> plt.Figure:
    """UKPN licence areas (EPN, LPN, SPN) with the Ornaq sites, in British National Grid (km).
    (a) Great Britain with the UKPN areas, (b) zoom on London, where most sites are; the zoom is
    framed in (a). Dot area is proportional to Capacity (MW), colour by voltage level.
    Parameters:
        areas_path: GeoJSON of the UKPN licence areas in WGS84 with a "name" property (EPN, LPN, SPN),
            e.g. input/raw/geo/ukpn-licence-boundaries.geojson
        palette: colour per voltage level, i.e. build_palette(meta, cfg)["Voltage"]
        gb_path: GeoJSON of all GB DNO licence areas in EPSG:27700 (NESO), whose union is the
            outline of Great Britain in (a); without it, (a) shows the UKPN areas only
    """
    to_bng = Transformer.from_crs("EPSG:4326", "EPSG:27700", always_xy=True)
    km = lambda x, y, *_: (np.asarray(x) / 1000, np.asarray(y) / 1000)   # BNG metres -> km
    features = json.loads(Path(areas_path).read_text())["features"]
    areas = {f["properties"]["name"]: shp_transform(km, shp_transform(to_bng.transform, shape(f["geometry"])))
             for f in features}
    x, y = km(*to_bng.transform(sites["Longitude"].to_numpy(), sites["Latitude"].to_numpy()))
    sites = sites.assign(x=x, y=y).sort_values("Capacity (MW)", ascending=False)  # small dots on top

    top = sites["Capacity (MW)"].max()
    def area(cap):
        return 8 + 250 * cap / top                    # points^2; the largest site is about 260

    order = [v for v in ("Low", "High", "Extra-High") if v in set(sites["Voltage"])]
    zoom = areas["LPN"].buffer(4).bounds              # London licence area plus 4 km
    gb = None
    if gb_path is not None:   
        gb_features = json.loads(Path(gb_path).read_text())["features"]
        gb = shp_transform(km, unary_union([shape(f["geometry"]) for f in gb_features])).simplify(0.5)

    fig, axes = plt.subplots(1, 2, figsize=figsize, gridspec_kw={"width_ratios": [0.8, 1.2]})
    for ax, title in zip(axes, ("(a) Great Britain" if gb is not None else "(a) UKPN licence areas",
                                "(b) London")):
        if gb is not None:
            ax.add_patch(_polygon_patch(gb, facecolor="#f3f2ee", edgecolor="#c9c8c2", linewidth=0.4))
        for name, geom in areas.items():
            ax.add_patch(_polygon_patch(geom, facecolor=AREA_GREYS.get(name, "#e6e6e6"),
                                        edgecolor="white", linewidth=1.0))
        shrink = 0.3 if (ax is axes[0] and gb is not None) else 1   
        ax.scatter(sites["x"], sites["y"], s=shrink * area(sites["Capacity (MW)"]),
                   c=sites["Voltage"].map(palette), alpha=0.8, edgecolor="white", linewidth=0.5, zorder=3)
        ax.set(aspect="equal", title=title, xticks=[], yticks=[])
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)

    minx, miny, maxx, maxy = np.array([g.bounds for g in areas.values()]).T
    if gb is not None:   
        gx0, gy0, gx1, gy1 = gb.bounds
        axes[0].set(xlim=(gx0 - 10, gx1 + 10), ylim=(gy0 - 10, gy1 + 10))
        axes[0].annotate("UKPN", xy=(maxx.max() - 20, (miny.min() + maxy.max()) / 2 + 60),
                         xytext=(maxx.max() + 60, maxy.max() + 120), ha="center", fontsize="small",
                         color="#5f5e5a", arrowprops={"arrowstyle": "-", "color": "#5f5e5a", "lw": 0.6})
    else:
        axes[0].set(xlim=(minx.min() - 5, maxx.max() + 5), ylim=(miny.min() - 5, maxy.max() + 5))
        # area labels away from the London cluster (London is labelled by panel (b))
        for name, xy in {"EPN": (0.62, 0.85), "SPN": (0.66, 0.08)}.items():
            axes[0].text(*xy, LICENCE_AREAS[name], transform=axes[0].transAxes, ha="center", va="center",
                         fontsize="small", color="#5f5e5a")
    axes[0].add_patch(Rectangle(zoom[:2], zoom[2] - zoom[0], zoom[3] - zoom[1], fill=False,
                                edgecolor="#5f5e5a", linewidth=0.8, linestyle="--", zorder=4))
    axes[1].set(xlim=(zoom[0], zoom[2]), ylim=(zoom[1], zoom[3]))
    axes[1].plot([zoom[2] - 15, zoom[2] - 5], [zoom[1] + 2] * 2, color="#5f5e5a", lw=1.5)  # scale bar
    axes[1].text(zoom[2] - 10, zoom[1] + 3, "10 km", ha="center", va="bottom", fontsize="small", color="#5f5e5a")
    n_out = int((~(sites["x"].between(zoom[0], zoom[2]) & sites["y"].between(zoom[1], zoom[3]))).sum())

    colours = [Patch(color=palette[v], alpha=0.8, label=f"{v} (n={(sites['Voltage'] == v).sum()})") for v in order]
    refs = [r for r in (1, 10, 50, 100) if r <= top]
    sizes = [axes[1].scatter([], [], s=area(r), color="#c2c2c2", edgecolor="white", label=f"{r:g} MW") for r in refs]
    # two legend rows below the panels: voltage level, then capacity
    colours = [Patch(color="none", label="Voltage level:")] + colours
    sizes = [Patch(color="none", label="Capacity:")] + sizes
    fig.legend(handles=colours, loc="lower center", bbox_to_anchor=(0.5, 0.07), ncol=len(colours), frameon=False)
    fig.legend(handles=sizes, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=len(sizes), frameon=False)
    print(f"site_map: {len(sites)} sites, {n_out} outside the London zoom")
    fig.suptitle("Data centre sites in the UKPN licence areas")
    fig.tight_layout(rect=(0, 0.15, 1, 1))
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="input/config.yaml")
    parser.add_argument("--sites", default="input/sites.parquet")
    parser.add_argument("--areas", default="input/raw/geo/ukpn-licence-boundaries.geojson")  
    parser.add_argument("--gb", default="input/raw/geo/gb-dno-licence-areas-20240503.geojson")
    parser.add_argument("--output-dir", default="output/statistics")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = SimpleNamespace(**yaml.safe_load(f))
    df, meta = load_sample_data(Path(cfg.data_path), cfg)
    sites = pd.read_parquet(args.sites)

    sns.set_theme(style="whitegrid", context="paper", rc=getattr(cfg, "rc_params", None))
    save_path = Path(args.output_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    palette = build_palette(meta, cfg)["Voltage"]

    capacity = site_capacity_stats(sites, VOLTAGE_RANGES)
    capacity.to_csv(save_path / "site_capacity.csv")
    print(capacity.round(2).to_string())

    site_map(sites, Path(args.areas), palette, Path(args.gb)).savefig(save_path / "site_map.svg")  


if __name__ == "__main__":
    main()
