"""Optuna-based hyperparameter optimization for the encoder/embed-decoder
data-centre load forecasting model.

Converted from predicting-data-centre-consumption.ipynb.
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
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from model.EncoderEmbedDecoder import EncoderEmbedDecoder
from process_dataframe import TensorDataset, train_val_test_split
from training.train import Trainer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_DATA = Path("data/ukpn-data-centre-demand-profiles.parquet")
DEFAULT_OUTPUT = Path("output/hyperparameter_search")
DEMAND_CUTOFF = pd.Timestamp("2026-05-01 00:00:00")

BASE_CONFIG = {
    "batch_size": 64,
    "colors": [
        "#C00000", "#FFCC00", "#006400", "#990099", "#33CCFF",
        "#999999", "#FF99FF", "#663300", "#000000", "#0000FF",
    ],
    "in_seq_len": 168,
    "criterion": "L1Loss",
    "dec_dropout": 0.0,
    "early_stop_steps": 1,
    "emb_size": 50,
    "enc_size": len(range(1, 97)),
    "enc_dropout": 0.0,
    "gamma": 0.1,
    "hidden_size": 1024,
    "learning_rate": 0.01,
    "lr_step_size": 1000,
    "min_learning_rate": 0.0001,
    "num_units": len(range(1, 97)),
    "num_regressors": 6,
    "num_classes": 1,
    "optimizer": "Adam",
    "out_seq_len": 24,
    "rnn_layers": 2,
    "shuffle": True,
    "train_split": 0.7,
    "units": range(1, 97),
    "val_split": 0.2,
    "val_steps": 2,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-file", type=Path, default=DEFAULT_DATA)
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
    config = dict(BASE_CONFIG)
    config.update(
        data_file=str(args.data_file),
        epochs=args.epochs,
        seed=args.seed,
    )
    return SimpleNamespace(**config)


def load_datasets(
    cfg: SimpleNamespace, device: torch.device
) -> tuple[TensorDataset, TensorDataset]:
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


def retrieve_logged_metric(metric: str, run_name: str, runs_dir: Path) -> list[float]:
    event_dir = next(runs_dir.glob(f"**/{run_name}"))
    accumulator = EventAccumulator(str(event_dir))
    accumulator.Reload()
    return [event.value for event in accumulator.Scalars(metric)]


class Objective:
    """Optuna objective that trains one model per trial and reports val loss."""

    def __init__(
        self,
        cfg: SimpleNamespace,
        train_dataset: TensorDataset,
        val_dataset: TensorDataset,
        device: torch.device,
        output_dir: Path,
    ):
        self.cfg = cfg
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.device = device
        self.runs_dir = output_dir / "runs"
        self.best_model_path = output_dir / "best_model.pt"
        self.best_loss = float("inf")
        self.best_cfg: SimpleNamespace | None = None

    def __call__(self, trial: optuna.Trial) -> float:
        rnn_layers = trial.suggest_categorical("rnn_layers", [1, 2])
        hidden_size = trial.suggest_categorical("hidden_size", [2**i for i in range(8, 11)])
        emb_size = trial.suggest_categorical("emb_size", [8, 16, 32, 64, self.cfg.num_units])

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
            writer_dir=str(self.runs_dir / run_name),
            train_dataset=self.train_dataset,
            val_dataset=self.val_dataset,
        )
        trainer.train()

        val_loss = float(np.mean(retrieve_logged_metric("Val/loss", run_name, self.runs_dir)))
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
