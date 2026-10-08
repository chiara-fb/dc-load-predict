"""
  * Each model is fitted on one year of hourlydata
  * Units: of those selected in the config (cfg.units, or select_units with the thresholds
    of cfg.selection; see cluster_utils.config_units), the ones with at least 95% of their
    hours in every one of the three years and
    a non-constant series, so all years cluster the same units. 95% instead of 99%
    because fleet-wide gaps alone are about 1.3% of the hours; gaps (up to about 9 days)
    are filled by linear interpolation.

Method 1 - DTW: k-medoids (PAM) on the whole hourly year
  * DTW distance with a Sakoe-Chiba band of +-12 h: enough to absorb shifts in the
    timing of the daily peak (opening hours, DST) but not to match different days.
  * k-medoids instead of k-means/DBA: the averaging step of DBA is too slow on 8,736
    points, and medoids are real data centres. Deterministic 'build' initialisation.

Method 2 - Dilated-RNN autoencoder + k-means on the latent embedding
  * Trained on the year's 52 weekly windows of 168 hours (about 4,000 windows).
  * Encoder: 3 bidirectional GRU layers with 32 units. The dilations of 6 and 4 hours
    subsample the sequence between layers, so the layers see hourly, 6-hourly (day part)
    and daily steps. Decoder: 2 GRU layers, 32 units, no dilation (aeon needs the
    decoder to keep the full length). tanh activations, because relu recurrences
    can blow up. Latent size 16. Adam (learning rate 1e-3), batch 128, 30 epochs.
  * Clustering: k-means (k-means++, 10 restarts) on the unit embeddings, which are
    standardised per latent dimension so that no dimension dominates (the input series
    themselves are not normalised).

Both methods sweep k = 2..10 (about the square root of the number of units) and the
silhouette score, computed on the distance the method works with (DTW; Euclidean in
the embedding), picks the best k among the partitions whose smallest cluster has at
least 5 units (--min-cluster-size), because the silhouette otherwise rewards cutting
off a single extreme unit as its own "cluster". The two partitions of each year are
compared with a confusion matrix whose columns are matched to the rows by the
Hungarian algorithm.
Run from the repo root:

    python clustering/time_series_clustering.py
    python clustering/time_series_clustering.py --years 2024 --k-max 6
"""

from __future__ import annotations

import argparse
import os
import tempfile
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")  # keep TensorFlow quiet

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml
from aeon.clustering import TimeSeriesKMeans, TimeSeriesKMedoids
from aeon.clustering.deep_learning import AEDRNNClusterer
from aeon.distances import pairwise_distance
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score

from cluster_utils import (
    DAYS, DEFAULT_CONFIG, DEFAULT_DATA, WEEK, build_palette, load_sample_data,
)

DEFAULT_OUTPUT = Path("output/clustering")
HEATMAP_FEATURES = ("mean", "cv", "zero_share", "daily_amp", "weekend_ratio", "acf_24", "acf_168", "trend_change_rel")
FEATURE_LABELS = {
    "mean": "utilisation",
    "cv": "variability",
    "zero_share": "idle time",
    "daily_amp": "daily swing",
    "weekend_ratio": "weekend level",
    "acf_24": "day-to-day regularity",
    "acf_168": "week-to-week regularity",
    "trend_change_rel": "within-year growth",
}


@dataclass
class Method:
    """A clustering method.
    Attributes:
        prepare: X -> (state, D): does the work shared by all k (e.g. trains the
            autoencoder) and returns the distance matrix the silhouette is scored with
        cluster: (state, X, k) -> labels
        distance: name of that distance, for plot titles
    """

    name: str
    title: str
    prepare: Callable[[np.ndarray], tuple[object, np.ndarray]]
    cluster: Callable[[object, np.ndarray, int], np.ndarray]
    distance: str


def symmetric_distances(D: np.ndarray) -> np.ndarray:
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0)
    return D


def make_methods(args: argparse.Namespace) -> list[Method]:
    def dtw_params(X: np.ndarray) -> dict:
        return {"window": args.dtw_band / X.shape[-1]}  # aeon takes the band as a share of the length

    def prepare_dtw(X: np.ndarray) -> tuple[None, np.ndarray]:
        return None, symmetric_distances(pairwise_distance(X, method="dtw", **dtw_params(X)))

    def cluster_dtw(state, X: np.ndarray, k: int) -> np.ndarray:
        model = TimeSeriesKMedoids(
            n_clusters=k, init="build", distance="dtw", distance_params=dtw_params(X), method="pam",
            n_init=1, random_state=args.seed,
        )
        return model.fit(X).labels_

    def prepare_drnn(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        import tensorflow as tf

        tf.keras.utils.disable_interactive_logging()
        n_units, _, length = X.shape
        windows = X[:, 0, :].reshape(n_units * (length // WEEK), 1, WEEK)  # consecutive weeks of each unit
        autoencoder = AEDRNNClusterer(
            estimator=TimeSeriesKMeans(n_clusters=2, n_init=1, random_state=args.seed),  # unused, aeon requires one
            latent_space_dim=args.latent_dim,
            n_layers_encoder=3, dilation_rate_encoder=[6, 4, 1], n_units_encoder=[32, 32, 32],
            n_layers_decoder=2, dilation_rate_decoder=1, n_units_decoder=[32, 32],
            activation_encoder="tanh", activation_decoder="tanh",
            n_epochs=args.drnn_epochs, batch_size=128, random_state=args.seed,
            file_path=tempfile.gettempdir() + os.sep,  # aeon checkpoints the best model to disk
        )
        start = time.time()
        autoencoder.fit(windows)
        loss = autoencoder.history.history["loss"]
        print(f"    dilated-RNN autoencoder: {len(windows)} weekly windows, {time.time() - start:.0f}s, loss {loss[0]:.3f} -> {loss[-1]:.3f}")
        latent = autoencoder.model_.layers[1].predict(windows.transpose(0, 2, 1), verbose=0)
        embedding = latent.reshape(n_units, -1, latent.shape[-1]).mean(axis=1)
        embedding = (embedding - embedding.mean(axis=0)) / embedding.std(axis=0).clip(min=1e-9)
        return embedding, symmetric_distances(squareform(pdist(embedding)))

    def cluster_drnn(embedding: np.ndarray, X: np.ndarray, k: int) -> np.ndarray:
        model = TimeSeriesKMeans(n_clusters=k, init="kmeans++", distance="euclidean", averaging_method="mean", n_init=10, random_state=args.seed)
        return model.fit(embedding).labels_

    return [
        Method("dtw", "DTW k-medoids", prepare_dtw, cluster_dtw, "DTW"),
        Method("drnn", "dilated-RNN autoencoder + k-means", prepare_drnn, cluster_drnn, "embedding Euclidean"),
    ]


# ------------------------------------------------------------------------- data


def year_window(hourly: pd.DataFrame, year: int, weeks: int) -> pd.DataFrame:
    """`weeks` complete Monday-to-Sunday weeks starting at the first Monday of `year`, in the time zone of the index."""
    first_monday = next(t for t in pd.date_range(f"{year}-01-01", periods=7, freq="D", tz=hourly.index.tz) if t.dayofweek == 0)
    window = hourly.loc[first_monday: first_monday + pd.Timedelta(hours=weeks * WEEK - 1)]
    if len(window) != weeks * WEEK:
        raise ValueError(f"The data does not cover {weeks} weeks from {first_monday:%Y-%m-%d}")
    return window


def prepare_years(hourly: pd.DataFrame, years: list[int], weeks: int, min_coverage: float) -> tuple[dict[int, pd.DataFrame], list[int]]:
    """Raw yearly windows restricted to the units that have enough data, and vary, in every year."""
    windows = {year: year_window(hourly, year, weeks) for year in years}
    keep = pd.Series(True, index=hourly.columns)
    for year, window in windows.items():
        enough = window.notna().mean() >= min_coverage
        varies = window.interpolate(limit_direction="both").std() > 0
        print(f"  {year}: {window.index[0]:%Y-%m-%d} to {window.index[-1]:%Y-%m-%d}; units with >= {min_coverage:.0%} of the hours: "
              f"{int(enough.sum())}, of which varying: {int((enough & varies).sum())}")
        keep &= enough & varies
    units = list(hourly.columns[keep])
    print(f"  {len(units)} units are complete and varying in all years")
    return {year: window[units] for year, window in windows.items()}, units


def unit_features(window: pd.DataFrame) -> pd.DataFrame:
    """Characteristics of each unit, measured on the raw hourly utilisation of the year."""
    h = window
    local = h.index.tz_convert("Europe/London")
    profile = h.groupby(local.dayofweek * 24 + local.hour).mean()  # mean per hour of the (local) week
    hour_of_day = h.groupby(local.hour).mean()
    daily = h.resample("D").mean()

    features = pd.DataFrame(index=pd.Index(h.columns, name="unit"))
    features["mean"] = h.mean()
    features["cv"] = h.std() / h.mean()
    features["zero_share"] = (h == 0).sum() / h.notna().sum()
    features["daily_amp"] = (hour_of_day.max() - hour_of_day.min()) / h.mean()
    features["weekend_ratio"] = profile.iloc[5 * 24:].mean() / profile.iloc[: 5 * 24].mean()
    weekday_profile = profile.iloc[: 5 * 24].to_numpy().reshape(5, 24, -1).mean(axis=0)
    features["peak_hour"] = weekday_profile.argmax(axis=0)
    features["acf_24"] = [h[u].autocorr(24) for u in h.columns]
    features["acf_168"] = [h[u].autocorr(168) for u in h.columns]
    features["trend_change_rel"] = (daily.iloc[-90:].mean() - daily.iloc[:90].mean()) / h.mean()
    return features


# --------------------------------------------------------------------- clustering


def sweep(method: Method, X: np.ndarray, ks: range) -> tuple[pd.DataFrame, dict[int, np.ndarray], np.ndarray]:
    """Fit the method for every k and score each partition with the silhouette."""
    state, D = method.prepare(X)
    rows, labels_by_k = [], {}
    for k in ks:
        start = time.time()
        labels = np.asarray(method.cluster(state, X, k))
        sizes = np.bincount(labels)
        sizes = sizes[sizes > 0]
        found = len(sizes)
        score = silhouette_score(D, labels, metric="precomputed") if 2 <= found < len(labels) else np.nan
        rows.append({"method": method.name, "k": k, "silhouette": score, "clusters_found": found, "min_cluster_size": sizes.min()})
        labels_by_k[k] = labels
        print(f"    k={k:>2}  silhouette {score:6.3f}  smallest cluster {sizes.min():>2}  ({time.time() - start:.0f}s)")
    return pd.DataFrame(rows), labels_by_k, D


def relabel_by_level(labels: np.ndarray, level: pd.Series) -> np.ndarray:
    """Number clusters 1..k from low to high median utilisation, so names are comparable."""
    order = pd.Series(level.to_numpy()).groupby(labels).median().sort_values().index
    mapping = {old: new for new, old in enumerate(order, start=1)}
    return np.array([mapping[label] for label in labels])


def classical_mds(D: np.ndarray, dims: int = 2) -> np.ndarray:
    n = len(D)
    centring = np.eye(n) - 1 / n
    B = -0.5 * centring @ (D**2) @ centring
    values, vectors = np.linalg.eigh(B)
    top = np.argsort(values)[::-1][:dims]
    return vectors[:, top] * np.sqrt(np.maximum(values[top], 0))


def aligned_confusion(rows: np.ndarray, cols: np.ndarray) -> tuple[pd.DataFrame, float]:
    """Contingency table of two partitions, reordered with the Hungarian algorithm so that matching
    clusters sit on the diagonal (unmatched clusters go last). Returns the table and the share of
    units on that diagonal."""
    table = pd.crosstab(pd.Series(rows, name="rows"), pd.Series(cols, name="cols"))
    row_index, col_index = linear_sum_assignment(-table.to_numpy())
    row_order = list(row_index) + [i for i in range(table.shape[0]) if i not in row_index]
    col_order = list(col_index) + [j for j in range(table.shape[1]) if j not in col_index]
    matched_share = table.to_numpy()[row_index, col_index].sum() / table.to_numpy().sum()
    return table.iloc[row_order, col_order], float(matched_share)


# ---------------------------------------------------------------- characterisation


def percentile_in_fleet(value: float, fleet: pd.Series) -> float:
    fleet = fleet.dropna()
    return float((fleet < value).mean() + 0.5 * (fleet == value).mean())


def describe(percentiles: pd.Series, peak_hour: float) -> str:
    """Plain-language summary: the features where the cluster is furthest from the fleet typical."""
    distance = (percentiles - 0.5).abs().sort_values(ascending=False)
    parts = [
        f"{'high' if percentiles[f] >= 0.5 else 'low'} {FEATURE_LABELS[f]}" for f in distance.index[:3] if distance[f] >= 0.2
    ]
    return f"{', '.join(parts) if parts else 'close to the fleet typical'}; weekday peak ~{int(peak_hour):02d}:00"


def characterise(meta: pd.DataFrame, units: pd.Index, labels: np.ndarray, features: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One row per cluster: size, type/voltage mix, median features and a description.
    Returns the summary table and the percentile of each cluster median within the fleet."""
    rows, percentiles = [], {}
    for cluster in sorted(set(labels)):
        members = units[labels == cluster]
        median = features.loc[members].median()
        percentiles[cluster] = pd.Series({f: percentile_in_fleet(median[f], features[f]) for f in HEATMAP_FEATURES})
        row = {"cluster": cluster, "n": len(members)}
        for column in ("Type", "Voltage"):
            for label in sorted(meta[column].unique()):
                row[f"share_{label}"] = (meta.loc[members, column] == label).mean()
        row.update({f"median_{f}": median[f] for f in [*HEATMAP_FEATURES, "peak_hour"]})
        row["description"] = describe(percentiles[cluster], median["peak_hour"])
        row["units"] = " ".join(map(str, members))
        rows.append(row)
    return pd.DataFrame(rows).set_index("cluster"), pd.DataFrame(percentiles).T


# ------------------------------------------------------------------------ plotting


def plot_silhouettes(scores: pd.DataFrame, methods: list[Method], best: dict[str, int], out: Path, subtitle: str, min_size: int) -> None:
    fig = plt.figure(figsize=(5.5 * len(methods), 5.5))
    gs = GridSpec(2, len(methods), figure=fig, height_ratios=[3, 1], hspace=0.08, wspace=0.25)
    for j, method in enumerate(methods):
        block = scores[scores["method"] == method.name]
        ax = fig.add_subplot(gs[0, j])
        ax.plot(block["k"], block["silhouette"], color="#444444", zorder=1)
        allowed = block["min_cluster_size"] >= min_size
        ax.scatter(block.loc[allowed, "k"], block.loc[allowed, "silhouette"], color="#444444", zorder=2)
        ax.scatter(block.loc[~allowed, "k"], block.loc[~allowed, "silhouette"], facecolor="white", edgecolor="#444444", zorder=2)
        k_best = best[method.name]
        s_best = block.loc[block["k"] == k_best, "silhouette"].iloc[0]
        ax.scatter([k_best], [s_best], s=170, marker="*", color="#c00000", zorder=3)
        ax.annotate(f"best: k={k_best}, {s_best:.2f}", (k_best, s_best), xytext=(10, -4), textcoords="offset points", color="#c00000")
        ax.margins(y=0.15)
        ax.set_title(f"{method.title}\n[silhouette on {method.distance} distance]", fontsize=10)
        ax.set_ylabel("Silhouette score" if j == 0 else "")
        ax.tick_params(labelbottom=False)

        ax = fig.add_subplot(gs[1, j], sharex=fig.axes[-1])
        ax.bar(block["k"], block["min_cluster_size"], color="#999999")
        ax.set_ylabel("Smallest\ncluster" if j == 0 else "")
        ax.axhline(min_size, color="#c00000", linewidth=0.8, linestyle="--")
        ax.set_xlabel("Number of clusters")
        ax.set_xticks(block["k"])
    fig.suptitle(
        f"Silhouette score by number of clusters ({subtitle})\n"
        "each method is scored with its own distance, so scores are not comparable between panels\n"
        f"hollow points: smallest cluster below {min_size} units (dashed line in the lower bars), not eligible as best k",
        y=1.05, fontsize=11,
    )
    fig.savefig(out / "silhouette_by_k.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_clusters(
    meta: pd.DataFrame, palette: dict, method: Method, units: pd.Index, labels: np.ndarray, series: pd.DataFrame, D: np.ndarray,
    summary: pd.DataFrame, percentiles: pd.DataFrame, score: float, out: Path, year: int,
) -> None:
    """`series` holds the clustered hourly series (hours x units)."""
    clusters = list(summary.index)
    k = len(clusters)
    colors = dict(zip(clusters, sns.color_palette("colorblind", k)))
    local = series.index.tz_convert("Europe/London")
    folded = series.groupby(local.dayofweek * 24 + local.hour).mean()  # typical week of each unit, 168 x units
    daily = series.resample("D").mean()

    fig = plt.figure(figsize=(22, max(9, 1.8 * k + 2)))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[2.4, 1], wspace=0.12)
    left = GridSpecFromSubplotSpec(k, 2, subplot_spec=gs[0], width_ratios=[1, 1.5], wspace=0.06, hspace=0.5)

    def limits(frame: pd.DataFrame) -> tuple[float, float]:
        """y range covering the IQR bands of all clusters, with a small margin."""
        low = min(frame[units[labels == c]].quantile(0.25, axis=1).min() for c in clusters)
        high = max(frame[units[labels == c]].quantile(0.75, axis=1).max() for c in clusters)
        return low - 0.05 * (high - low), high + 0.05 * (high - low)

    week_limits, daily_limits = limits(folded), limits(daily)
    for i, cluster in enumerate(clusters):
        members = units[labels == cluster]
        ax = fig.add_subplot(left[i, 0])
        typical_week = folded[members]
        ax.fill_between(range(168), typical_week.quantile(0.25, axis=1), typical_week.quantile(0.75, axis=1), color=colors[cluster], alpha=0.25)
        ax.plot(typical_week.mean(axis=1).to_numpy(), color=colors[cluster], linewidth=2.2)
        for day in range(1, 7):
            ax.axvline(day * 24, color="#cccccc", linewidth=0.6)
        ax.set_xlim(0, 167)
        ax.set_ylim(*week_limits)
        ax.set_ylabel("utilisation ratio", fontsize=8)
        ax.tick_params(axis="y", labelsize=8)
        ax.set_xticks(np.arange(7) * 24 + 12, DAYS if i == k - 1 else [""] * 7)
        ax.set_title(f"cluster {cluster} (n={summary.loc[cluster, 'n']}): {summary.loc[cluster, 'description']}", fontsize=8.5, loc="left")

        ax = fig.add_subplot(left[i, 1])
        members_daily = daily[members]
        ax.fill_between(daily.index, members_daily.quantile(0.25, axis=1), members_daily.quantile(0.75, axis=1), color=colors[cluster], alpha=0.25)
        ax.plot(daily.index, members_daily.mean(axis=1), color=colors[cluster], linewidth=1.1)
        ax.set_xlim(daily.index[0], daily.index[-1])
        ax.set_ylim(*daily_limits)
        ax.tick_params(axis="y", labelsize=8)
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        ax.tick_params(labelbottom=i == k - 1, labelsize=8)
    fig.text(0.27, 0.905, "typical week of the year (mean, IQR across units)", ha="center", fontsize=9, color="#555555")
    fig.text(0.61, 0.905, "daily mean of the hourly series over the year (mean, IQR across units)", ha="center", fontsize=9, color="#555555")

    right = GridSpecFromSubplotSpec(3, 1, subplot_spec=gs[1], height_ratios=[1.3, 1.5, 0.9], hspace=0.8)

    ax = fig.add_subplot(right[0])
    coords = classical_mds(D)
    markers = dict(zip(sorted(meta["Type"].unique()), "os^D"))
    for Type, marker in markers.items():
        mask = (meta.loc[units, "Type"] == Type).to_numpy()
        ax.scatter(coords[mask, 0], coords[mask, 1], c=[colors[c] for c in labels[mask]], marker=marker, s=40, edgecolor="white", linewidth=0.5)
    handles = [Patch(color=colors[c], label=f"cluster {c}") for c in clusters]
    handles += [Line2D([], [], color="#555555", marker=m, linestyle="", label=t) for t, m in markers.items()]
    ax.legend(handles=handles, fontsize=7, ncol=2)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f"Data centres in {method.distance} distance space (classical MDS)", fontsize=9)

    ax = fig.add_subplot(right[1])
    annotations = summary[[f"median_{f}" for f in HEATMAP_FEATURES]].map(lambda v: f"{v:.2f}")
    sns.heatmap(
        percentiles.to_numpy(), ax=ax, cmap="vlag", vmin=0, vmax=1, center=0.5, annot=annotations.to_numpy(), fmt="",
        annot_kws={"fontsize": 7}, cbar_kws={"label": "percentile among all units", "fraction": 0.04},
        xticklabels=[FEATURE_LABELS[f] for f in HEATMAP_FEATURES],
        yticklabels=[f"cluster {c} (n={summary.loc[c, 'n']})" for c in clusters],
    )
    ax.grid(False)
    ax.tick_params(axis="x", labelsize=7, rotation=30)
    plt.setp(ax.get_xticklabels(), ha="right", rotation_mode="anchor")
    ax.tick_params(axis="y", labelsize=7, rotation=0)
    ax.set_title("Cluster medians of raw-utilisation features (colour = rank in the fleet, text = value)", fontsize=9)

    sub = GridSpecFromSubplotSpec(1, 2, subplot_spec=right[2], wspace=0.08)
    for j, column in enumerate(("Type", "Voltage")):
        ax = fig.add_subplot(sub[j])
        left_edge = np.zeros(k)
        for label, color in palette[column].items():
            share = summary[f"share_{label}"].to_numpy()
            ax.barh(range(k), share, left=left_edge, color=color, label=label)
            left_edge += share
        ax.set_yticks(range(k), [f"cluster {c}" for c in clusters] if j == 0 else [], fontsize=7)
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.grid(False)
        ax.legend(fontsize=6, ncol=len(palette[column]), loc="upper center", bbox_to_anchor=(0.5, -0.2))
        ax.set_title(f"{column} mix", fontsize=9)

    fig.suptitle(f"{year}: {method.title}, {k} clusters, silhouette {score:.2f}", y=0.98, fontsize=12)
    fig.savefig(out / f"clusters_{method.name}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_confusion(
    table: pd.DataFrame, sizes: tuple[pd.Series, pd.Series], names: tuple[str, str], stats: dict, out: Path, year: int,
) -> None:
    """Confusion matrix between two partitions: counts, coloured by the share of the row's cluster."""
    counts = table.to_numpy()
    shares = counts / counts.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(1.1 * counts.shape[1] + 4, 0.9 * counts.shape[0] + 3))
    sns.heatmap(
        shares, ax=ax, cmap="mako_r", vmin=0, vmax=1, annot=counts, fmt="d", annot_kws={"fontsize": 10},
        cbar_kws={"label": f"share of the {names[0]} cluster"}, linewidths=0.5, linecolor="white",
        xticklabels=[f"{names[1]} {c}\n(n={sizes[1][c]})" for c in table.columns],
        yticklabels=[f"{names[0]} {c} (n={sizes[0][c]})" for c in table.index],
    )
    for i in range(min(counts.shape)):  # frame the matched (diagonal) cells
        ax.add_patch(plt.Rectangle((i, i), 1, 1, fill=False, edgecolor="#c00000", linewidth=2))
    ax.grid(False)
    ax.set_xlabel(f"{names[1]} clusters (columns matched to the rows with the Hungarian algorithm)")
    ax.set_ylabel(f"{names[0]} clusters")
    ax.set_title(
        f"{year}: agreement between the two methods (number of units)\n"
        f"units on the matched diagonal {stats['matched_share']:.0%} | adjusted Rand index {stats['ari']:.2f} | normalised mutual information {stats['nmi']:.2f}",
        fontsize=10,
    )
    fig.savefig(out / "confusion_matrix.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------- main


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="YAML config providing units or selection, and colors")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--years", type=int, nargs="+", default=[2023, 2024, 2025], help="Years to fit (one model per year)")
    parser.add_argument("--weeks", type=int, default=52, help="Weeks of data per fit")
    parser.add_argument("--min-coverage", type=float, default=0.95, help="Share of hours a unit needs in every year")
    parser.add_argument("--k-min", type=int, default=2)
    parser.add_argument("--k-max", type=int, default=50)
    parser.add_argument("--min-cluster-size", type=int, default=5, help="Smallest cluster allowed in the chosen partition (1 = no floor)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtw-band", type=int, default=12, help="Sakoe-Chiba band of DTW, in hours")
    parser.add_argument("--latent-dim", type=int, default=16, help="Size of the autoencoder's latent space")
    parser.add_argument("--drnn-epochs", type=int, default=30, help="Training epochs of the dilated-RNN autoencoder")
    return parser.parse_args()


def main() -> None:
    warnings.filterwarnings("ignore")
    args = parse_args()
    with open(args.config) as f:
        cfg = SimpleNamespace(**yaml.safe_load(f))
    args.output.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="paper")

    hourly, meta = load_sample_data(args.data, cfg)
    print("Selecting the data")
    windows, units = prepare_years(hourly, args.years, args.weeks, args.min_coverage)
    units = pd.Index(units)
    meta = meta.loc[units]
    palette = build_palette(meta, cfg.colors)
    methods = make_methods(args)
    ks = range(args.k_min, args.k_max + 1)

    partitions: dict[int, dict[str, np.ndarray]] = {}
    best_rows = []
    for year in args.years:
        print(f"\n=== {year} ===")
        out = args.output / str(year)
        out.mkdir(parents=True, exist_ok=True)
        raw = windows[year]
        series = raw.interpolate(limit_direction="both")
        X = series.to_numpy().T[:, None, :]  # aeon collection: (n_units, 1 channel, hours)
        features = unit_features(raw)

        all_scores, best_k, partitions[year], summaries = [], {}, {}, {}
        for method in methods:
            print(f"[{method.name}] {method.title}")
            scores, labels_by_k, D = sweep(method, X, ks)
            eligible = scores[scores["min_cluster_size"] >= args.min_cluster_size]
            if eligible.empty:
                print(f"  no partition has clusters of at least {args.min_cluster_size} units; using all of them")
                eligible = scores
            k_best = int(eligible.loc[eligible["silhouette"].idxmax(), "k"])
            best_k[method.name] = k_best
            all_scores.append(scores)

            labels = relabel_by_level(labels_by_k[k_best], features["mean"])
            partitions[year][method.name] = labels
            summary, percentiles = characterise(meta, units, labels, features)
            summaries[method.name] = summary
            summary.to_csv(out / f"clusters_{method.name}.csv")
            score = scores.loc[scores["k"] == k_best, "silhouette"].iloc[0]
            plot_clusters(meta, palette, method, units, labels, series, D, summary, percentiles, score, out, year)
            best_rows.append({"year": year, "method": method.name, "best_k": k_best, "silhouette": score})
            print(f"  best k = {k_best}")
            for cluster, row in summary.iterrows():
                print(f"    cluster {cluster} (n={row['n']}): {row['description']}")

        scores = pd.concat(all_scores, ignore_index=True)
        scores.to_csv(out / "silhouette_scores.csv", index=False)
        plot_silhouettes(scores, methods, best_k, out, f"{year}, {len(units)} data centres, {args.weeks} weeks of hourly data", args.min_cluster_size)

        first, second = methods
        table, matched = aligned_confusion(partitions[year][first.name], partitions[year][second.name])
        stats = {
            "matched_share": matched,
            "ari": adjusted_rand_score(partitions[year][first.name], partitions[year][second.name]),
            "nmi": normalized_mutual_info_score(partitions[year][first.name], partitions[year][second.name]),
        }
        table.to_csv(out / "confusion_matrix.csv")
        plot_confusion(table, (summaries[first.name]["n"], summaries[second.name]["n"]), ("DTW", "dRNN"), stats, out, year)
        print(f"  {first.name} vs {second.name}: matched share {matched:.0%}, ARI {stats['ari']:.2f}, NMI {stats['nmi']:.2f}")
        best_rows[-2]["agreement_ari"] = best_rows[-1]["agreement_ari"] = stats["ari"]
        pd.DataFrame(partitions[year], index=units).add_prefix("cluster_").join(meta).join(features).to_csv(out / "cluster_labels.csv")

    summary = pd.DataFrame(best_rows)
    summary.to_csv(args.output / "best_k_by_year.csv", index=False)
    if len(args.years) > 1:
        stability = []
        for method in methods:
            for a, b in zip(args.years[:-1], args.years[1:]):
                stability.append({"method": method.name, "years": f"{a} vs {b}", "ari": adjusted_rand_score(partitions[a][method.name], partitions[b][method.name])})
        pd.DataFrame(stability).to_csv(args.output / "stability_across_years.csv", index=False)
        print("\nStability of each method's clusters from one year to the next (adjusted Rand index):")
        print(pd.DataFrame(stability).round(2).to_string(index=False))
    print(f"Results written to {args.output.resolve()}")


if __name__ == "__main__":
    main()
