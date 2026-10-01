"""Helpers shared by statistical_analysis.py and time_series_clustering.py."""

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


def load_hourly(path: Path, cfg, resample: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the parquet file and build the utilisation table.
    Parameters:
        path: parquet file with half-hourly `hh_utilisation_ratio` per data centre
        cfg: configuration providing `units`
        resample: if True (default) average the half-hourly values to hourly means,
            otherwise keep the original half-hourly resolution
    Returns:
        hourly: hourly (or half-hourly) mean utilisation (UTC timestamps x units),
            columns ordered as cfg.units, values above 1 kept as they are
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
    hourly = half_hourly.resample("h").mean() if resample else half_hourly

    units = [u for u in cfg.units if u in hourly.columns]
    missing = sorted(set(cfg.units) - set(units))
    if missing:
        print(f"Warning: units {missing} from the config are not in the data file.")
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
