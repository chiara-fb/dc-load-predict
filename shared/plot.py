"""Plotting helpers shared by the analysis and clustering scripts: group colours, legends and heatmap side bars."""

from __future__ import annotations

from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.gridspec import GridSpecFromSubplotSpec
from matplotlib.patches import Patch

# indices into cfg.colors used for each grouping variable of the data centres
GROUP_COLORS = {"Type": (0, 4, 6, 8), "Voltage": (3, 2, 1, 7)}


def build_palette(meta: pd.DataFrame, cfg: SimpleNamespace) -> dict:
    """Assign a color from cfg.colors and cfg.markers to every label of Type and Voltage."""
    colors = getattr(cfg, "colors", np.random.rand(10, 3))  # fallback to random colours if not specified
    return {
        col: {idx: (colors[indices[i % len(indices)]]) for i, idx in enumerate(sorted(meta[col].unique()))}
        for col, indices in GROUP_COLORS.items()
    }


def group_legend(palette: dict, columns: str | tuple[str, ...] = ("Type", "Voltage")) -> list[Patch]:
    """Legend handles for the categories in `columns`, each headed by the category name."""
    if isinstance(columns, str):
        columns = (columns,)
    handles = []
    for column in columns:
        handles.append(Patch(color="none", label=column))  # invisible handle: acts as a heading
        handles += [Patch(color=c, label=label) for label, c in palette[column].items()]
    return handles


def side_bars(axes, meta: pd.DataFrame, palette: dict, order) -> None:
    """Draw Type / Voltage colour strips next to a heatmap whose rows follow `order`,
    with the unit ids as row labels on the left."""
    for ax, hue in zip(axes, ("Type", "Voltage")):
        colors = meta.loc[order, hue].map(palette[hue])
        rgb = np.array(colors.map(to_rgb).tolist())
        ax.imshow(rgb[:, None, :], aspect="auto")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(hue, fontsize="x-small", rotation=90, va="bottom")
        ax.grid(False)
    axes[0].set_yticks(range(len(order)), order, fontsize="xx-small")
    axes[0].tick_params(axis="y", length=0, pad=1)


def heatmap_with_side_bars(fig: plt.Figure, spec, meta: pd.DataFrame, palette: dict, order, width: float = 40) -> plt.Axes:
    """Split `spec` into the Type / Voltage strips and an axis for the heatmap, which is returned."""
    sub = GridSpecFromSubplotSpec(1, 3, subplot_spec=spec, width_ratios=[0.6, 0.6, width], wspace=0.02)
    side_bars([fig.add_subplot(sub[0, i]) for i in (0, 1)], meta, palette, order)
    return fig.add_subplot(sub[0, 2])
