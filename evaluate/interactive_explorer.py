"""Interactive explorer of the hourly utilisation of the data centres (Dash + Plotly).

Pick a data centre to see its hourly trace and its hourly, daily and monthly mean
utilisation, or switch the view to compare the average profile of each data centre
type or voltage level. The four panels share the time axis, so zooming one zooms all.
Daily, weekly (Monday start) and monthly means follow UK local time, and missing
readings count as zero utilisation. 
Remarks:
    -   For the scope of this visualization, NaN values are assumed to be 0 observations.   
    -   Data centres are selected using select_units given a config file.
    -   Add a folder with --errors to plot predictions from a errors_<method>.csv file alongside true vals.

Run from the repo root and open the printed address in a browser:

    python evaluate/interactive_explorer.py
    python evaluate/interactive_explorer.py --data input/other.parquet --port 8060
    python evaluate/interactive_explorer.py --errors output/forecasts/20261104_145012   
    
    --> last cmd line would plot both true values and true values + errors from the given folder
    
"""

from __future__ import annotations

import argparse
import base64
import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, Patch, dcc, html
import yaml
from PIL import Image
from plotly.colors import sample_colorscale, unlabel_rgb
from plotly.subplots import make_subplots
from output.forecasts.shared.data import compute_peak_hours
from output.forecasts.shared.plot import build_palette
from output.forecasts.shared.select import load_sample_data

# resampling rule, panel title and line width of each panel, top to bottom
PANELS = (
    ("h", "Hourly", 1.0),
    ("D", "Daily", 1.5),
    # ("W-MON", "Weekly mean (Mon-Sun)", 2.0),
    ("MS", "Monthly", 2.0),
)
VIEWS = {"unit": "Single data centre", "Type": "Average by data centre type", "Voltage": "Average by voltage level"}
INK, MUTED, GRID, SURFACE, PEAK = "#0b0b0b", "#898781", "#e1e0d9", "#fcfcfb", "#FF0000"

TMAX_COLORSCALE = "RdBu_r"  # blue (cold) to red (hot)
WEEK = 168
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
# value of the Forecast dropdown entry that draws no forecast
NO_FORECAST = "none"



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


def tmax_background(tmax: pd.Series) -> dict:
    """Layout settings that colour the background of every panel by the daily maximum temperature:
    one image per panel (one pixel per hour, transparent on days without data), the colour axis and
    an invisible trace that carries its colorbar. Built once; the images never change with the selection."""
    days = pd.date_range(tmax.index[0], tmax.index[-1], freq="D")
    tmax = tmax.reindex(days)
    cmin, cmax = tmax.min(), tmax.max()
    rgb = sample_colorscale(TMAX_COLORSCALE, ((tmax.fillna(cmin) - cmin) / (cmax - cmin)).tolist())
    pixels = np.zeros((1, len(days), 4), dtype=np.uint8)
    pixels[0, :, :3] = [unlabel_rgb(c) for c in rgb]
    pixels[0, :, 3] = np.where(tmax.notna(), 255, 0)
    png = io.BytesIO()
    Image.fromarray(np.repeat(pixels, 24, axis=1)).save(png, format="PNG")  # 24 px a day keeps day edges sharp when zoomed in
    source = "data:image/png;base64," + base64.b64encode(png.getvalue()).decode()

    # x in local wall time, like the series (plotly ignores the UTC offset), so each day is exactly 24 h wide
    images = [
        {"source": source, "xref": f"x{row if row > 1 else ''}", "yref": f"y{row if row > 1 else ''} domain",
         "x": f"{days[0]:%Y-%m-%d}", "y": 1, "sizex": len(days) * 86_400_000, "sizey": 1,
         "xanchor": "left", "yanchor": "top", "sizing": "stretch", "opacity": 0.35, "layer": "below"}
        for row in range(1, len(PANELS) + 1)
    ]
    coloraxis = {"colorscale": TMAX_COLORSCALE, "cmin": cmin, "cmax": cmax,
                 "colorbar": {"title": {"text": "Max daily temperature (°C)", "side": "right"},
                              "thickness": 12, "len": 0.5, "y": 1, "yanchor": "top"}}
    colorbar = go.Scatter(x=[None], y=[None], mode="markers", marker={"coloraxis": "coloraxis", "color": [cmin]},
                          showlegend=False, hoverinfo="skip")
    return {"images": images, "coloraxis": coloraxis, "colorbar": colorbar}


def load_forecast(path: Path, hourly: pd.DataFrame) -> pd.DataFrame:
    """Forecast (true value + error) per hour and unit, aligned to `hourly`. The error file
    has the columns timestamp (naive UTC), item_id and error (= prediction - target);
    hours without an error stay NaN."""
    errors = pd.read_csv(path, parse_dates=["timestamp"])
    # the file is in naive UTC, the series in local time: convert so the same hours line up
    errors["timestamp"] = errors["timestamp"].dt.tz_localize("UTC").dt.tz_convert(hourly.index.tz)
    # long to wide (timestamps x units), the same shape as `hourly`
    errors = errors.pivot(index="timestamp", columns="item_id", values="error")
    # error = prediction - target, so prediction = target + error; the reindex keeps the shape of
    # `hourly`, and the sum is NaN wherever either the reading or the error is missing
    return hourly + errors.reindex(index=hourly.index, columns=hourly.columns)


def build_figure(series: dict[str, pd.Series], colors: dict[str, str], title: str, background: dict | None = None,
                 forecast: tuple[str, pd.Series, pd.Series] | None = None,
                 peak: pd.Series | None = None) -> go.Figure:  #CLAUDE: + marked
    """Three stacked panels (hourly, daily, monthly) of every series, sharing the x axis,
    on the temperature background from tmax_background when `background` is given.
    `forecast` (name, forecast, true values) is drawn on top as a thick dashed black line.
    `marked` (peak hours from peak_hours, for a single series) is drawn as dots on the
    hourly panel (peak hours) and on the daily panel (days with at least one of them).""" 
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
                    line={"color": colors[name], "width": width + 1.5}, marker={"size": 8},
                    customdata=np.column_stack([rmin.to_numpy(), rmax.to_numpy()]),
                    hovertemplate="%{y:.3f} (%{customdata[0]:.3f}-%{customdata[1]:.3f})<extra>" + name + "</extra>",
                ),
                row=row, col=1,
            )
            # (the hour itself, or the day's mean); a period is marked if any of its hours is flagged.
            # legendgroup makes one legend click toggle the dots in both panels, and only row 1 adds the legend entry
            if peak is not None:
                # for kind, flags in marked.items():
                flagged = peak.astype(int).resample(rule).max() == 1
                points = rmean[flagged.reindex(rmean.index, fill_value=False)]
                fig.add_trace(
                    go.Scattergl(
                        x=points.index, y=points.to_numpy(), name="Peak", legendgroup="Peak",
                        showlegend=row == 1, mode="markers", 
                        marker={"symbol": "circle", "size": 7, "color": PEAK},
                        hovertemplate="%{y:.3f}<extra>Peak</extra>",
                    ),
                    row=row, col=1,
                )
                pass

        if forecast is not None:
            # the true values (third item) are not used since resample_forecast was removed
            forecast_name, forecast_values, _ = forecast
            # .resample() alone only groups the data: .mean() is what returns a Series with .index and .to_numpy().
            # Unlike the series above, NaNs are not filled with 0: periods without a forecast show as gaps in the
            # line, and a partly covered period is the mean of the hours that have a forecast
            fmean = forecast_values.resample(rule).mean()
            # same panel as the series, with a dashed black line so it stands out on top of it;
            # legendgroup makes one legend click toggle the forecast in all panels, and only row 1 adds the legend entry
            fig.add_trace(
                go.Scattergl(
                    x=fmean.index, y=fmean.to_numpy(), name=forecast_name, legendgroup=forecast_name, showlegend=row == 1,
                    mode="lines+markers" if rule == "MS" else "lines",
                    line={"color": "black", "width": width, "dash": "dash"}, marker={"size": 8},
                    hovertemplate="%{y:.3f}<extra>" + forecast_name + "</extra>",
                ),
                row=row, col=1,
            )
        # back inside the loop, one level out it only titled the last panel
        fig.update_yaxes(title_text="Utilisation", row=row, col=1)

    fig.update_layout(
        title={"text": title, "x": 0, "xanchor": "left", "font": {"size": 16, "color": INK}},
        height=1000, template="plotly_white", paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font={"family": "system-ui, -apple-system, Segoe UI, sans-serif", "color": INK},
        #CLAUDE: the legend is also needed to name (and toggle) the peak dots
        hovermode="x unified", showlegend=len(series) > 1 or forecast is not None or peak is not None,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.03, "xanchor": "right", "x": 1},
        margin={"l": 70, "r": 20, "t": 90, "b": 40},
    )
    if background is not None:
        fig.add_trace(background["colorbar"], row=1, col=1)
        fig.update_layout(images=background["images"], coloraxis=background["coloraxis"], margin={"r": 90})
    fig.update_xaxes(gridcolor=GRID, linecolor=MUTED, tickfont={"color": MUTED})
    fig.update_yaxes(gridcolor=GRID, linecolor=MUTED, tickfont={"color": MUTED}, rangemode="tozero")
    return fig


def group_figure(hourly: pd.DataFrame, meta: pd.DataFrame, palette: dict, column: str, background: dict | None = None) -> go.Figure:
    """Mean over the data centres of each label of `column` (NaNs filled with 0), one line per label."""
    labels = sorted(meta[column].unique())
    counts = meta[column].value_counts()
    means = hourly.T.groupby(meta[column]).mean().T
    names = {label: f"{label} (n={counts[label]})" for label in labels}
    series = {names[label]: means[label] for label in labels}
    colors = {names[label]: palette[column][label] for label in labels}
    return build_figure(series, colors, f"Mean utilisation by {'data centre type' if column == 'Type' else 'voltage level'}", background)


def unit_label(unit: int, meta: pd.DataFrame) -> str:
    return f"Data centre {unit} - {meta.loc[unit, 'Type']}, {meta.loc[unit, 'Voltage']}"


def create_app(hourly: pd.DataFrame, meta: pd.DataFrame, palette: dict, tmax: pd.Series | None = None,
               forecasts: dict[str, pd.DataFrame] | None = None,
               peaks: pd.DataFrame | None = None) -> Dash:  
    background = None
    if tmax is not None:
        tmax = tmax[hourly.index[0].floor("D"):hourly.index[-1]]
        background = tmax_background(tmax) if len(tmax) else None
    ## without --errors there is nothing to choose from, so the page starts on NO_FORECAST;
    # otherwise it starts on the first method found
    forecasts = forecasts or {}
    first_forecast = next(iter(forecasts), NO_FORECAST)

    def unit_figure(unit: int, method: str = NO_FORECAST) -> go.Figure: 
        name = unit_label(unit, meta)

        ## the forecast tuple is what build_figure expects: (legend name, forecast, true values)
        forecast = None if method == NO_FORECAST else (f"Forecast ({method})", forecasts[method][unit], hourly[unit])
        peak = None if peaks is None else peaks[unit]
        return build_figure({name: hourly[unit]}, {name: palette["Type"][meta.loc[unit, "Type"]]}, name, background, forecast, peak)

    group_figures = {column: group_figure(hourly, meta, palette, column, background) for column in ("Type", "Voltage")}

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

                    ## the dropdown is hidden rather than left out without --errors,
                    # because the update callback below takes its value as an input and needs it to exist
                    html.Div(style={**control, "width": "240px", **({} if forecasts else {"display": "none"})}, children=[
                        html.Label("Forecast", style={"color": MUTED}),
                        dcc.Dropdown(
                            id="forecast", value=first_forecast, clearable=False,
                            options=[{"label": "None", "value": NO_FORECAST}] + [{"label": m, "value": m} for m in forecasts],
                        ),
                    ]),

                ],
            ),
            ## first_forecast, so the first page already matches the value of the Forecast dropdown
            dcc.Loading(dcc.Graph(id="figure", figure=unit_figure(int(meta.index[0]), first_forecast), config={"displaylogo": False})),
        ],
    )

    @app.callback(Output("unit", "disabled"), Input("view", "value"))
    def toggle_unit(view: str) -> bool:
        return view != "unit"

    ## forecasts are only drawn for a single data centre
    @app.callback(Output("forecast", "disabled"), Input("view", "value"))
    def toggle_forecast(view: str) -> bool:
        return view != "unit"

    # the page starts with the full figure; a new selection only sends its traces, title and legend,
    # so the background images and the rest of the layout stay in the browser as they are
    ## Input("forecast", "value") and `method` redraw the figure when another forecast is picked;
    # the group views ignore `method`, since forecasts are only drawn for a single data centre
    @app.callback(Output("figure", "figure"), Input("view", "value"), Input("unit", "value"), Input("forecast", "value"), prevent_initial_call=True) 
    def update(view: str, unit: int, method: str) -> Patch:  
        fig = group_figures[view] if view != "unit" else unit_figure(unit, method) 
        patched = Patch()
        patched["data"] = fig.to_plotly_json()["data"]  # the peak dots are traces, so they come along here
        patched["layout"]["title"]["text"] = fig.layout.title.text
        patched["layout"]["showlegend"] = fig.layout.showlegend
        return patched

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])    
    parser.add_argument("--config", type=str, default="input/config.yaml")
    parser.add_argument("--data", type=str, default="input/raw/ukpn-data-centre-demand-profiles.parquet")
    parser.add_argument("--weather", type=str, default="input/weather.parquet")
    parser.add_argument("--errors", type=str, default=None, help="folder with errors from evaluate/run_comparison.py")
    parser.add_argument("--port", type=int, default=8050)
    args = parser.parse_args()

    with open(Path(args.config)) as f:
        cfg = SimpleNamespace(**yaml.safe_load(f))

    data_path = Path(getattr(cfg, "data_path", args.data))
    df, meta = load_sample_data(data_path, cfg)
    print(f"Loaded {df.shape[1]} data centres, {df.index[0]:%Y-%m-%d} to {df.index[-1]:%Y-%m-%d}.")
    tmax = None
    if Path(args.weather).exists():
        tmax = pd.read_parquet(args.weather)["tmax"]
    else:
        print(f"No weather file at {args.weather}, plotting without the tmax background.")

    # if a path to a folder with errors is provided, transforms them into predictions
    if args.errors: 
        err_folder = Path(args.errors)
        if err_folder.exists():
            print(f"Loading error files from {err_folder}.")
        forecasts = {}
        
        # one forecast per method: errors_persistence.csv is shown as "persistence"
        for file in err_folder.rglob("errors_*"):
            name = file.stem.split("_")[1]
            forecasts[name] = load_forecast(file, df)    
    else:
        forecasts = None


    peak_threshold = getattr(cfg, "peak_threshold", None)
    peak_window = getattr(cfg, "peak_window", None)
    if peak_threshold is not None:
        print(f"Marking peak (> {1 + peak_threshold:g}x) hours and days, "
              f"relative to the trailing {peak_window} rolling mean.")

        peaks = compute_peak_hours(df, cfg)
    
    else: 
        peaks = None 

    create_app(df, meta, build_palette(meta, cfg), tmax, forecasts, peaks).run(port=args.port)


if __name__ == "__main__":
    main()       
