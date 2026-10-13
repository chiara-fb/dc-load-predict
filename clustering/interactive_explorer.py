"""Interactive explorer of the hourly utilisation of the data centres (Dash + Plotly).

Pick a data centre to see its hourly trace and its hourly, daily and monthly mean
utilisation, or switch the view to compare the average profile of each data centre
type or voltage level. The four panels share the time axis, so zooming one zooms all.
Daily, weekly (Monday start) and monthly means follow UK local time, and missing
readings count as zero utilisation. 
Remarks:
    -   For the scope of this visualization, NaN values are assumed to be 0 observations.   
    -   Data centres are selected using select_units given a config file.

Run from the repo root and open the printed address in a browser:

    python clustering/interactive_explorer.py
    python clustering/interactive_explorer.py --data data/other.parquet --port 8060
"""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, dcc, html
import yaml
from plotly.subplots import make_subplots

from cluster_utils import load_sample_data

# resampling rule, panel title and line width of each panel, top to bottom
PANELS = (
    ("h", "Hourly", 1.0),
    ("D", "Daily", 1.5),
    # ("W-MON", "Weekly mean (Mon-Sun)", 2.0),
    ("MS", "Monthly", 2.0),
)
VIEWS = {"unit": "Single data centre", "Type": "Average by data centre type", "Voltage": "Average by voltage level"}
# categorical slots in fixed order: colour follows the group label, never its rank
SERIES_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948")
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#898781", "#e1e0d9", "#fcfcfb"
WEEK = 168
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def with_alpha(hex_color: str, alpha: float) -> str:
    """'#rrggbb' to an 'rgba(r, g, b, alpha)' string, for translucent fills."""
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r}, {g}, {b}, {alpha})"


def band_polygons(lower: pd.Series, upper: pd.Series) -> tuple[list, list]:
    """x, y of one closed polygon per contiguous run of non-NaN periods (upper edge forwards,
    lower edge backwards), runs separated by None so fill="toself" fills each on its own."""
    valid = lower.notna() & upper.notna()
    run_id = (valid != valid.shift()).cumsum()[valid]
    xs, ys = [], []
    for _, idx in run_id.groupby(run_id).groups.items():
        xs += list(idx) + list(idx[::-1]) + [None]
        ys += list(upper[idx]) + list(lower[idx][::-1]) + [None]
    return xs, ys


def build_figure(series: dict[str, pd.Series], colors: dict[str, str], title: str) -> go.Figure:
    """Three stacked panels (hourly, daily, monthly) of every series, sharing the x axis."""
    fig = make_subplots(
        rows=len(PANELS), cols=1, shared_xaxes=True, vertical_spacing=0.05,
        subplot_titles=[panel_title for _, panel_title, _ in PANELS],
    )
    for row, (rule, _, width) in enumerate(PANELS, start=1):
        for name, s in series.items():
            resample = s.resample(rule)
            # resample 30min data to daily/weekly/monthly means
            # periods with no readings at all (gaps in the timestamps) also plot as zero
            rmean, rmax, rmin = (r.fillna(0) for r in (resample.mean(), resample.max(), resample.min()))
            # shaded min-max band of each resampled period, drawn as closed polygons with no
            # outline (SVG scatter: Scattergl fills draw hairlines and break on NaN gaps)
            band_x, band_y = band_polygons(rmin, rmax)
            fig.add_trace(
                go.Scatter(
                    x=band_x, y=band_y, name=name, legendgroup=name, showlegend=False,
                    mode="none", fill="toself", fillcolor=with_alpha(colors[name], 0.2), hoverinfo="skip",
                ),
                row=row, col=1,
            )
            fig.add_trace(
                go.Scattergl(
                    x=rmean.index, y=rmean.to_numpy(), name=name, legendgroup=name, showlegend=row == 1,
                    mode="lines+markers" if rule == "MS" else "lines",
                    line={"color": colors[name], "width": width}, marker={"size": 8},
                    customdata=np.column_stack([rmin.to_numpy(), rmax.to_numpy()]),
                    hovertemplate="%{y:.3f} (%{customdata[0]:.3f}-%{customdata[1]:.3f})<extra>" + name + "</extra>",
                ),
                row=row, col=1,
            )
    fig.update_yaxes(title_text="Utilisation", row=row, col=1)

    fig.update_layout(
        title={"text": title, "x": 0, "xanchor": "left", "font": {"size": 16, "color": INK}},
        height=1000, template="plotly_white", paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font={"family": "system-ui, -apple-system, Segoe UI, sans-serif", "color": INK},
        hovermode="x unified", showlegend=len(series) > 1,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.03, "xanchor": "right", "x": 1},
        margin={"l": 70, "r": 20, "t": 90, "b": 40},
    )
    fig.update_xaxes(gridcolor=GRID, linecolor=MUTED, tickfont={"color": MUTED})
    fig.update_yaxes(gridcolor=GRID, linecolor=MUTED, tickfont={"color": MUTED}, rangemode="tozero")
    return fig


def group_figure(hourly: pd.DataFrame, meta: pd.DataFrame, column: str) -> go.Figure:
    """Mean over the data centres of each label of `column` (NaNs filled with 0), one line per label."""
    labels = sorted(meta[column].unique())
    counts = meta[column].value_counts()
    means = hourly.T.groupby(meta[column]).mean().T
    names = {label: f"{label} (n={counts[label]})" for label in labels}
    series = {names[label]: means[label] for label in labels}
    colors = {names[label]: SERIES_COLORS[i % len(SERIES_COLORS)] for i, label in enumerate(labels)}
    return build_figure(series, colors, f"Mean utilisation by {'data centre type' if column == 'Type' else 'voltage level'}")


def unit_label(unit: int, meta: pd.DataFrame) -> str:
    return f"Data centre {unit} - {meta.loc[unit, 'Type']}, {meta.loc[unit, 'Voltage']}"


def create_app(hourly: pd.DataFrame, meta: pd.DataFrame) -> Dash:
    group_figures = {column: group_figure(hourly, meta, column) for column in ("Type", "Voltage")}

    app = Dash(__name__, title="Data centre explorer")
    control = {"display": "flex", "flexDirection": "column", "gap": "4px"}
    app.layout = html.Div(
        style={"fontFamily": "system-ui, -apple-system, Segoe UI, sans-serif", "padding": "16px 24px", "backgroundColor": SURFACE},
        children=[
            html.Div(
                style={"display": "flex", "flexWrap": "wrap", "gap": "32px", "alignItems": "flex-end"},
                children=[
                    html.Div(style=control, children=[
                        html.Label("View", style={"color": MUTED}),
                        dcc.RadioItems(
                            id="view", value="unit", inline=True, labelStyle={"marginRight": "16px"},
                            options=[{"label": label, "value": key} for key, label in VIEWS.items()],
                        ),
                    ]),
                    html.Div(style={**control, "width": "360px"}, children=[
                        html.Label("Data centre", style={"color": MUTED}),
                        dcc.Dropdown(
                            id="unit", value=int(meta.index[0]), clearable=False,
                            options=[{"label": unit_label(u, meta), "value": int(u)} for u in meta.index],
                        ),
                    ]),
                ],
            ),
            dcc.Loading(dcc.Graph(id="figure", config={"displaylogo": False})),
        ],
    )

    @app.callback(Output("unit", "disabled"), Input("view", "value"))
    def toggle_unit(view: str) -> bool:
        return view != "unit"

    @app.callback(Output("figure", "figure"), Input("view", "value"), Input("unit", "value"))
    def update(view: str, unit: int) -> go.Figure:
        if view != "unit":
            return group_figures[view]
        name = unit_label(unit, meta)
        return build_figure({name: hourly[unit]}, {name: SERIES_COLORS[0]}, name)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])    
    parser.add_argument("--config", type=str, default="data/config.yaml")
    parser.add_argument("--data", type=str, default="data/ukpn-data-centre-demand-profiles.parquet")
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument("--debug", action="store_true", help="Run Dash in debug mode (auto-reload)")
    args = parser.parse_args()

    with open(Path(args.config)) as f:
        cfg = SimpleNamespace(**yaml.safe_load(f))

    data_file = Path(getattr(cfg, "data_file", args.data))
    df, meta = load_sample_data(data_file, cfg)
    df.index = df.index.tz_convert("Europe/London")  # daily/weekly/monthly means follow UK local time
    print(f"Loaded {df.shape[1]} data centres, {df.index[0]:%Y-%m-%d} to {df.index[-1]:%Y-%m-%d}.")
    create_app(df, meta).run(port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
