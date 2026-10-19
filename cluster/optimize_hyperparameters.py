"""Optuna-based hyperparameter optimization for the encoder/embed-decoder
data-centre load forecasting model.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import optuna
import pandas as pd
import torch
import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from cluster.model.embed_encoder_decoder import EmbedEncoderDecoder
# from model.encoder_embed_decoder import EncoderEmbedDecoder
from utils.data import TensorDataset, train_val_test_split
from cluster.trainer import Trainer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_DATA = Path("input/raw/ukpn-data-centre-demand-profiles.parquet")
DEFAULT_CONFIG = Path("input/config.yaml")
DEFAULT_OUTPUT = Path("output/hyperparameter_search")
DEMAND_CUTOFF = pd.Timestamp("2026-05-01 00:00:00")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments controlling the data source, output
    location, and the Optuna study's stopping conditions.

    Returns:
        args: parsed arguments namespace
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-file", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--n-trials", type=int, default=None,
        help="Number of Optuna trials to run. Unbounded if omitted (use --timeout).",
    )
    parser.add_argument(
        "--timeout", type=int, default=3600 * 5,
        help="Stop the study after this many seconds. Set to 0 to disable.",
    )
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> SimpleNamespace:
    """Merge the fixed model/training defaults loaded from the YAML config
    with the run-specific values supplied on the command line.
    Parameters:
        args: parsed CLI arguments, as returned by parse_args()
    Returns:
        cfg: SimpleNamespace configuration shared by the model, the
            Trainer, and the Optuna objective
    """
    with open(args.config) as f:
        cfg = SimpleNamespace(**yaml.safe_load(f))
    cfg.data_file = str(args.data_file)
    cfg.epochs = args.epochs
    cfg.seed = args.seed
    return cfg


def load_datasets(
    cfg: SimpleNamespace, device: torch.device
) -> tuple[TensorDataset, TensorDataset]:
    """Load the raw parquet file, pivot it into a per-unit demand table, and
    split it into train/validation tensor datasets ready for the Trainer.
    Parameters:
        cfg: configuration providing data_file and the split/window sizes
        device: device the resulting tensors are moved to
    Returns:
        train_dataset, val_dataset: TensorDataset instances for training
            and validation
    """
    df = pd.read_parquet(cfg.data_file)
    df["anonymised_data_centre_name"] = df["anonymised_data_centre_name"].map(
        lambda x: int(x.split("#")[1])
    )
    df["timestamp"] = pd.to_datetime(df["utc_timestamp"])

    demand = df.pivot_table(
        index="timestamp", columns="anonymised_data_centre_name", values="hh_utilisation_ratio"
    )
    demand = demand[:DEMAND_CUTOFF]

    train_data, val_data, _ = train_val_test_split(demand, cfg)
    train_dataset = TensorDataset(train_data, cfg, device=device)
    val_dataset = TensorDataset(val_data, cfg, device=device)
    return train_dataset, val_dataset


RUNS_ROOT = Path("runs")  # Trainer.init_writer always writes under "runs/train/..."


def retrieve_logged_metric(metric: str, run_name: str, runs_root: Path = RUNS_ROOT) -> list[float]:
    """Read back the values a Trainer run logged for one TensorBoard scalar.
    Parameters:
        metric: scalar tag as logged by Trainer.log_metrics (e.g. "Val/loss")
        run_name: the trial's run directory name, as passed to writer_dir
        runs_root: directory to search for the matching event file under
    Returns:
        values: the scalar's logged values, in logging order
    """
    event_dir = next(runs_root.glob(f"**/{run_name}"))
    accumulator = EventAccumulator(str(event_dir))
    accumulator.Reload()
    return [event.value for event in accumulator.Scalars(metric)]


class Objective:
    """Optuna objective that trains one model per trial and reports val loss.

    Tracks the best trial seen so far and persists its model weights to
    `output_dir/best_model.pt`, overwriting the file whenever a new trial
    improves on the previous best validation loss.
    """

    def __init__(
        self,
        cfg: SimpleNamespace,
        train_dataset: TensorDataset,
        val_dataset: TensorDataset,
        device: torch.device,
        output_dir: Path,
    ):
        """Parameters:
        cfg: base configuration shared by all trials (search parameters
            are overridden per-trial in __call__)
        train_dataset, val_dataset: datasets reused unchanged across trials
        device: device to train each trial's model on
        output_dir: directory the best trial's weights are written to
        """
        self.cfg = cfg
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.device = device
        self.run_prefix = output_dir.name
        self.best_model_path = output_dir / "best_model.pt"
        self.best_loss = float("inf")
        self.best_cfg: SimpleNamespace | None = None

    def __call__(self, trial: optuna.Trial) -> float:
        """Train one EncoderEmbedDecoder with trial-suggested hyperparameters
        and return its validation loss for Optuna to minimize.
        Parameters:
            trial: the active Optuna trial, used to suggest rnn_layers,
                hidden_size and emb_size
        Returns:
            val_loss: mean of the trial's logged "Val/loss" scalar
        """
        rnn_layers = trial.suggest_categorical("rnn_layers", [1, 2])
        hidden_size = trial.suggest_categorical("hidden_size", [2**i for i in range(8, 11)])
        emb_size = trial.suggest_categorical("emb_size", [8, 16, 32, 64, len(self.cfg.units)])

        trial_cfg = SimpleNamespace(**vars(self.cfg))
        trial_cfg.rnn_layers = rnn_layers
        trial_cfg.hidden_size = hidden_size
        trial_cfg.emb_size = emb_size

        model = EncoderEmbedDecoder(trial_cfg).to_device(self.device)
        run_name = f"layers{rnn_layers}_hidden_size{hidden_size}_{emb_size}emb_size"
        trainer = Trainer(
            model=model,
            cfg=trial_cfg,
            device=self.device,
            writer_dir=f"{self.run_prefix}/{run_name}",
            train_dataset=self.train_dataset,
            val_dataset=self.val_dataset,
        )
        trainer.train()

        val_loss = float(np.mean(retrieve_logged_metric("Val/loss", run_name)))
        logger.info("Trial %d finished: %s -> val_loss=%.5f", trial.number, trial.params, val_loss)

        if val_loss < self.best_loss:
            self.best_loss = val_loss
            self.best_cfg = trial_cfg
            torch.save(model.state_dict(), self.best_model_path)

        del trainer, model
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        return val_loss


def save_best_embeddings(cfg: SimpleNamespace, model_path: Path, output_dir: Path, device: torch.device) -> Path:
    """Reload the best trial's model and export its learned unit embeddings.
    Parameters:
        cfg: the best trial's configuration (rnn_layers/hidden_size/emb_size)
        model_path: path to the best trial's saved state dict
        output_dir: directory the embeddings pickle is written to
        device: device to load the model onto
    Returns:
        embeddings_path: path to the saved embeddings.pkl file
    """
    model = EncoderEmbedDecoder(cfg).to_device(device)
    model.load_state_dict(torch.load(model_path, weights_only=True))

    emb = None
    for name, param in model.named_parameters():
        if "emb_layer" in name:
            emb = param.detach().cpu().numpy()

    embeddings_path = output_dir / "embeddings.pkl"
    pd.DataFrame(emb, columns=cfg.units).to_pickle(embeddings_path)
    return embeddings_path


def main() -> None:
    """Run the end-to-end hyperparameter search: load data, run the Optuna
    study until it hits --n-trials or --timeout, then save the best trial's
    model weights and unit embeddings under --output-dir.
    """
    args = parse_args()
    cfg = build_config(args)

    torch.set_default_dtype(torch.float64)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading datasets from %s", cfg.data_file)
    train_dataset, val_dataset = load_datasets(cfg, device)

    objective = Objective(cfg, train_dataset, val_dataset, device, args.output_dir)
    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=args.n_trials, timeout=args.timeout or None)

    logger.info("Best trial params: %s", study.best_trial.params)
    logger.info("Best validation loss: %.5f", objective.best_loss)

    embeddings_path = save_best_embeddings(objective.best_cfg, objective.best_model_path, args.output_dir, device)
    logger.info(
        "Saved best model to %s and embeddings to %s", objective.best_model_path, embeddings_path
    )


if __name__ == "__main__":
    main()
