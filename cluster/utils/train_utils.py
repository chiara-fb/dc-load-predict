import torch
import re
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from types import SimpleNamespace

def prettify_config(d: dict) -> str:
    """Transforms the config dictionary into a markdown table compatible
    with text logs in TensorBoard.
    Parameters:
        d: dictionary containing the configuration parameters
    Returns:
        table: string containing the markdown table"""

    header_row = "|Parameter|Value|"
    sep_row = "|---|---|"
    data_rows = [f"| {key} | {str(val)} |" for key, val in d.items()]
    table = "\n".join([header_row, sep_row] + data_rows)
    return table


def hex_to_rgb(hex_code: str) -> torch.tensor:
    """Converts a hex code to an RGB tensor."""

    hex_code = hex_code.lstrip("#")
    rgb = tuple(int(hex_code[i : i + 2], 16) for i in (0, 2, 4))
    rgb_tensor = torch.tensor(rgb, dtype=torch.float32) / 255.0
    return rgb_tensor

def plot_mae_loss(test_dict:dict, cfg:SimpleNamespace) -> tuple[plt.Figure, pd.Series, pd.Series]:
    avg_loss = pd.Series({k: sum(v) / len(v) for k, v in test_dict.items()})
    sample_size = pd.Series({k: len(v) for k, v in test_dict.items()})
    fig, (ax0, ax1) = plt.subplots(ncols=2)
    avg_loss.sort_values(ascending=False).plot.bar(ax=ax0)
    sample_size.sort_values(ascending=False).plot.bar(ax=ax1)
    ax0.set_title("Average MAE loss")
    ax1.set_title("Hours in the test dataset")
    return fig, avg_loss, sample_size

def make_synthetic_demand(num_units: int, num_hours: int, seed: int = 0) -> pd.DataFrame:
    """Build a fake per-unit hourly demand table shaped like the real
    pivoted `uk_demand` table (uk_df.pivot_table(...) output).
    Parameters:
        num_units: number of synthetic data-centre units (columns)
        num_hours: number of hourly timestamps (rows)
        seed: seed for the random utilisation ratios
    Returns:
        demand: DataFrame indexed by "timestamp", columns named
            "anonymised_data_centre_name", matching what
            train_val_test_split expects
    """
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range("2025-01-01", periods=num_hours, freq="h", name="timestamp")
    units = pd.Index(range(1, num_units + 1), name="anonymised_data_centre_name")
    values = rng.uniform(0.0, 1.0, size=(num_hours, num_units))
    return pd.DataFrame(values, index=timestamps, columns=units)
