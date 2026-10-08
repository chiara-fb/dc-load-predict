"""Helpers shared by statistical_analysis.py, time_series_clustering.py and interactive_explorer.py."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from utils.data_utils import load_config  # noqa: E402,F401  (re-exported for the scripts)

DEFAULT_DATA = Path("data/ukpn-data-centre-demand-profiles.parquet")
DEFAULT_CONFIG = Path("data/config.yaml")
WEEK = 168
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
# indices into cfg.colors used for each grouping variable of the data centres
GROUP_COLORS = {"Type": (0, 4, 6, 8), "Voltage": (3, 2, 1, 7)}
# thresholds of select_units, used for any key missing from the `selection` block of the config
SELECTION_DEFAULTS = {
    "min_history_days": 365,  # first to last reading
    "off_threshold": 0.01,  # a half-hour below this utilisation counts as "off"
    "max_off_share": 0.5,  # drop units that are off in more than this share of their half-hours
    "over_threshold": 1.0,  # a half-hour above this utilisation counts as a data error
    "max_over_share": 0.01,  # drop units above over_threshold in more than this share of their half-hours
}


def select_units(
    half_hourly: pd.DataFrame,
    min_history_days: float = SELECTION_DEFAULTS["min_history_days"],
    off_threshold: float = SELECTION_DEFAULTS["off_threshold"],
    max_off_share: float = SELECTION_DEFAULTS["max_off_share"],
    over_threshold: float = SELECTION_DEFAULTS["over_threshold"],
    max_over_share: float = SELECTION_DEFAULTS["max_over_share"],
) -> pd.DataFrame:
    """Flag the units with a too short history, that are almost always off, or with many
    readings above their capacity.
    Parameters:
        half_hourly: half-hourly utilisation (timestamps x units), NaN where there is no reading
        min_history_days: drop units whose first and last readings are fewer days apart
        off_threshold, max_off_share: drop units below off_threshold in more than
            max_off_share of their readings
        over_threshold, max_over_share: drop units above over_threshold in more than
            max_over_share of their readings
    Returns:
        selection: one row per unit with the statistics, one boolean column per exclusion
            reason ("too_short", "mostly_off", "over_capacity") and "selected"
    """
    readings = half_hourly.notna().sum()
    first = half_hourly.apply(pd.Series.first_valid_index)
    last = half_hourly.apply(pd.Series.last_valid_index)
    selection = pd.DataFrame({
        "history_days": (pd.to_datetime(last) - pd.to_datetime(first)).dt.total_seconds() / 86400,
        "off_share": (half_hourly < off_threshold).sum() / readings,
        "over_share": (half_hourly > over_threshold).sum() / readings,
    })
    selection.index.name = "unit"
    selection["too_short"] = ~(selection["history_days"] >= min_history_days)  # also catches units without readings
    selection["mostly_off"] = selection["off_share"] > max_off_share
    selection["over_capacity"] = selection["over_share"] > max_over_share
    selection["selected"] = ~selection[["too_short", "mostly_off", "over_capacity"]].any(axis=1)
    return selection


def config_units(half_hourly: pd.DataFrame, cfg) -> list[int]:
    """The units to analyse, as set in the config.
    With a `selection` block whose `method` is "auto", select_units picks them with the
    thresholds of that block (SELECTION_DEFAULTS for missing keys); otherwise, or without
    a `selection` block, they are the `units` list of the config."""
    selection_cfg = dict(getattr(cfg, "selection", None) or {})
    method = selection_cfg.pop("method", "units")
    if method == "units":
        units = [u for u in cfg.units if u in half_hourly.columns]
        missing = sorted(set(cfg.units) - set(units))
        if missing:
            print(f"Warning: units {missing} from the config are not in the data file.")
        return units
    if method != "auto":
        raise ValueError(f'selection.method must be "auto" or "units", not {method!r}')
    unknown = set(selection_cfg) - set(SELECTION_DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown selection parameters in the config: {sorted(unknown)}")
    params = {**SELECTION_DEFAULTS, **selection_cfg}
    selection = select_units(half_hourly, **params)
    print(f"Sample selection ({', '.join(f'{k}={v}' for k, v in params.items())}): "
          f"{int(selection['selected'].sum())} of {len(selection)} units kept")
    for reason in ("too_short", "mostly_off", "over_capacity"):
        dropped = selection.index[selection[reason]].tolist()
        print(f"  {reason}: {len(dropped)} {dropped}")
    return selection.index[selection["selected"]].tolist()


def load_hourly(path: Path, cfg, resample: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the parquet file and build the utilisation table.
    Parameters:
        path: parquet file with half-hourly `hh_utilisation_ratio` per data centre
        cfg: configuration providing `units` and/or a `selection` block (see config_units)
        resample: if True (default) average the half-hourly values to hourly means,
            otherwise keep the original half-hourly resolution
    Returns:
        hourly: hourly (or half-hourly) mean utilisation (UTC timestamps x units), columns
            ordered as cfg.units (or by unit number when selected automatically), values
            above 1 kept as they are
        meta: "Type" and "Voltage" per unit
    """
    raw = pd.read_parquet(path)
    raw["unit"] = raw["anonymised_data_centre_name"].str.split("#").str[1].astype(int)
    raw["timestamp"] = pd.to_datetime(raw["utc_timestamp"])

    meta = (
        raw.drop_duplicates("unit")
        .set_index("unit")[["dc_type", "cleansed_voltage_level"]]
        .rename(columns={"dc_type": "Type", "cleansed_voltage_level": "Voltage"})
    )
    meta["Voltage"] = meta["Voltage"].str.split(" ").str[0]

    half_hourly = raw.pivot_table(index="timestamp", columns="unit", values="hh_utilisation_ratio")
    units = config_units(half_hourly, cfg)  # selection always runs on the half-hourly readings
    hourly = half_hourly.resample("h").mean() if resample else half_hourly
    return hourly[units], meta.loc[units]


def build_palette(meta: pd.DataFrame, colors: list[str]) -> dict:
    """Assign a colour from cfg.colors to every label of Type and Voltage."""
    return {
        column: {label: colors[indices[i % len(indices)] % len(colors)] for i, label in enumerate(sorted(meta[column].unique()))}
        for column, indices in GROUP_COLORS.items()
    }


def local_index(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """UTC timestamps -> UK local time, which is what daily routines follow."""
    if index.tz is None:
        index = index.tz_localize("UTC")
    return index.tz_convert("Europe/London")


def hour_of_week(index: pd.DatetimeIndex) -> np.ndarray:
    """0..167 position in the (local) week, Monday 00:00 = 0."""
    local = local_index(index)
    return (local.dayofweek * 24 + local.hour).to_numpy()


def weekly_profiles(hourly: pd.DataFrame) -> pd.DataFrame:
    """Mean utilisation per hour of the week (168 x units)."""
    return hourly.groupby(hour_of_week(hourly.index)).mean()
