"""Loading of the data centre time series and selection of the units to analyse.

Run directly to print the units picked by select_units:

    python -m shared.select
"""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace
import pandas as pd
import yaml


def select_units(
    df: pd.DataFrame,
    cfg: SimpleNamespace,
    verbose: bool = False,
) -> list:
    """Pick the units to analyse: the given list, or, if it is None, all units except those
    with a too short history, that are almost always off, or with many readings above their capacity.
    Parameters:
        df: 30-min utilisation (timestamps x units), NaN where there is no reading
        cfg: configuration for unit
        verbose: print the number of units that pass each criterion and their ids
    Returns:
        units: list of units that pass the thresholds, or the given list if it is not None
    """

    if getattr(cfg, "units", None) is not None:
        if verbose: 
            print("A list of selected units is already provided in the config. No thresholds applied.")
        return cfg.units

    if cfg.years is not None:
        df = df[df.index.year.isin(cfg.years)]

    # selection is applied to 30min data, removing zero-leading and trailing values too
    first = df.apply(lambda s: s.where(s != 0).first_valid_index())
    last = df.apply(lambda s: s.where(s != 0).last_valid_index())

    selection = pd.DataFrame({
        "min_history_days": (pd.to_datetime(last) - pd.to_datetime(first)).dt.total_seconds() / 86400,
        "max_offline_share": (df <= 0).sum() / df.notna().sum(),
        "max_overload_obs": (df > 1).sum(),
        "min_unique_obs": df.nunique(),
    })

    keep = pd.Series(True, index=selection.index)

    for name, criterion in selection.items():
        # if its a minimum threshold, keep units above it; if maximum, keep units below it
        if name.startswith("min"):
            mask = criterion >= getattr(cfg, name)
        else:
            mask = criterion <= getattr(cfg, name)

        if verbose:
            print(f"{name}: {mask.sum()} units pass, {len(mask) - mask.sum()} fail")
            print(f"Failed units: {mask[~mask].index.tolist()}")

        keep &= mask # combine with previous criteria

    units = keep[keep].index.tolist()

    return units


def transform_dc_time_series(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the parquet file.
    Returns:
        df: 30-min `hh_utilisation_ratio`
        unit_info: "Type" and "Voltage" per unit
    """
    raw = pd.read_parquet(path)
    raw["unit"] = raw["anonymised_data_centre_name"].str.split("#").str[1].astype(int)
    raw["timestamp"] = pd.to_datetime(raw["utc_timestamp"])

    unit_info = (
        raw.drop_duplicates("unit")
        .set_index("unit")[["dc_type", "cleansed_voltage_level"]]
        .rename(columns={"dc_type": "Type", "cleansed_voltage_level": "Voltage"})
    )
    unit_info["Voltage"] = unit_info["Voltage"].str.split(" ").str[0]

    df = raw.pivot_table(index="timestamp", columns="unit", values="hh_utilisation_ratio")
    return df, unit_info


def load_sample_data(path: Path, cfg: SimpleNamespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the parquet file and build the utilisation table of the selected units.
    Parameters:
        path: parquet file with 30-min `hh_utilisation_ratio` per data centre
        cfg: configuration for unit selection

    Returns:
        df: hourly utilisation
            index: timestamps with tz=Europe/London
            columns: units as returned by select_units
            values above 1 kept as they are
        unit_info: "Type" and "Voltage" per unit
    """
    transformed_df, all_unit_info = transform_dc_time_series(path)

    # selection always runs on the original 30-min data
    selected_units = select_units(transformed_df, cfg)
    df = transformed_df[selected_units]
    df.index = df.index.tz_convert("Europe/London")
    unit_info = all_unit_info.loc[selected_units]

    if getattr(cfg, "hourly", True): # resample to hourly
        df = df.resample("h").mean()

    if getattr(cfg, "years", None) is not None:
        df = df[df.index.year.isin(cfg.years)]

    # transform leading and trailing zeros into NaNs
    nonzero = df.ne(0) & df.notna()
    leading = ~nonzero.cummax()
    trailing = ~nonzero[::-1].cummax()[::-1]
    df = df.mask((leading | trailing) & df.eq(0))

    return df, unit_info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Print the units picked by select_units.")
    parser.add_argument("--config", type=str, default="input/config.yaml")
    parser.add_argument("--data", type=str, default="input/raw/ukpn-data-centre-demand-profiles.parquet")
    parser.add_argument("--verbose", type=bool, default=True, help="Print selection details")
    args = parser.parse_args()

    with open(Path(args.config), "r") as f:
        cfg = SimpleNamespace(**yaml.safe_load(f))

    data_file = Path(getattr(cfg, "data_file", args.data))
    df, _ = transform_dc_time_series(data_file)
    units = select_units(df, cfg, verbose=args.verbose)

    print("Tot. units: ", len(units))
    print(units)
