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
from forecast.model.embed_encoder_decoder import EmbedEncoderDecoder
# from model.encoder_embed_decoder import EncoderEmbedDecoder
from shared.data import TensorDataset
from shared.select import load_sample_data
from forecast.trainer import Trainer, load_datasets
from datetime import datetime as dt

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def parse_args() -> tuple[argparse.Namespace, dict[str, list]]:
    """Parse command-line arguments controlling the data source, output
    location, and the Optuna study's stopping conditions.

    Any extra `--key v1 [v2 ...]` arguments are collected as config
    overrides: several values make `key` a search dimension, a single value
    fixes it. Values are parsed as YAML scalars (so "256" -> 256).

    Returns:
        args: parsed arguments namespace
        overrides: values per extra config key, in command-line order
    """
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Extra keys override default grid search lists for: rnn_layers, hidden_size, emb_size",
        # without this, an override like --out would be taken as --output-dir
        allow_abbrev=False,
    )
    parser.add_argument("--config", type=Path, default="input/config.yaml")
    # by default, use data path and regr path as in the config file
    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--regr_path", type=str, default=None)
    parser.add_argument("--output", type=Path, default="runs/hyperparameter_search")
    parser.add_argument(
        "--n-trials", type=int, default=None,
        help="Run at most this many grid points. Defaults to the full grid.",
    )
    parser.add_argument(
        "--timeout", type=int, default=3600 * 5,
        help="Stop the study after this many seconds. Set to 0 to disable.",
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Print more logging output during training.",
    )
    args, extra = parser.parse_known_args()

    search_space: dict[str, list] = {}
    name = None
    for token in extra:
        if token.startswith("--"):
            name, _, value = token[2:].partition("=")
            name = name.replace("-", "_")
            search_space[name] = [yaml.safe_load(value)] if value else []
        elif name is None:
            parser.error(f"value {token!r} has no --key before it")
        else:
            search_space[name].append(yaml.safe_load(token))
    empty = [name for name, values in search_space.items() if not values]
    if empty:
        parser.error(f"no values given for: {', '.join('--' + n for n in empty)}")
    return args, search_space


def retrieve_logged_metric(metric: str, runs_root:str, run_name: str) -> list[float]:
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
    `output/best_model.pt`, overwriting the file whenever a new trial
    improves on the previous best validation loss.
    """

    def __init__(
        self,
        cfg: SimpleNamespace,
        search_space: dict[str, list],
        train_dataset: TensorDataset,
        val_dataset: TensorDataset,
        device: torch.device,
        output_dir: Path,
        metadata: dict[str, pd.DataFrame] | None = None,
    ):
        """Parameters:
        cfg: base configuration shared by all trials (search parameters
            are overridden per-trial in __call__)
        search_space: candidate values per config key, suggested each trial
        train_dataset, val_dataset: datasets reused unchanged across trials
        device: device to train each trial's model on
        output_dir: directory the best trial's weights are written to
        metadata: optional metadata for the embeddings
        """
        self.cfg = cfg
        self.search_space = search_space
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.device = device
        self.output_dir = output_dir
        self.best_model_path = output_dir / "best_model.pt"
        self.best_loss = float("inf")
        self.best_cfg: SimpleNamespace | None = None
        self.metadata = metadata

    def __call__(self, trial: optuna.Trial) -> float:
        """Train one EncoderEmbedDecoder with trial-suggested hyperparameters
        and return its validation loss for Optuna to minimize.
        Parameters:
            trial: the active Optuna trial, used to suggest a value for
                every key in the search space
        Returns:
            val_loss: mean of the trial's logged "Val/loss" scalar
        """
        params = {name: trial.suggest_categorical(name, values) for name, values in self.search_space.items()}
        trial_cfg = SimpleNamespace(**{**vars(self.cfg), **params})

        model = EmbedEncoderDecoder(trial_cfg).to_device(self.device)
        run_name = "_".join(f"{name}-{value}" for name, value in params.items())
        trainer = Trainer(
            model=model,
            cfg=trial_cfg,
            device=self.device,
            writer_dir=f"{self.output_dir}/{run_name}",
            train_dataset=self.train_dataset,
            val_dataset=self.val_dataset,
            metadata=self.metadata,
        )
        trainer.train()

        val_loss = float(np.mean(retrieve_logged_metric("Val/loss", self.output_dir, run_name)))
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
    model = EmbedEncoderDecoder(cfg).to_device(device)
    model.load_state_dict(torch.load(model_path, weights_only=True))

    # emb = None
    # for name, param in model.named_parameters():
    #     if "emb_layer" in name:
    #         emb = param.detach().cpu().numpy()

    # embeddings_path = output_dir / "embeddings.pkl"
    # pd.DataFrame(emb, columns=cfg.units).to_pickle(embeddings_path)
    # return embeddings_path
    folder = output_dir / dt.now().strftime("%Y%m%d_%H%M%S")
    folder.mkdir(exist_ok=True)
    emb = pd.DataFrame(emb, columns=cfg.units)
    emb.to_pickle(output_dir / "embeddings.pkl")
    torch.save(model.state_dict(), output_dir / "encdec_weights.pth")
    yaml.dump(cfg.__dict__, open(output_dir / "config.yaml", "w"))


def main() -> None:
    """Run the end-to-end hyperparameter search: load data, run the Optuna
    study until it hits --n-trials or --timeout, then save the best trial's
    model weights and unit embeddings under --output-dir.
    """
    args, extras = parse_args()

    with open(args.config) as f:
        cfg = SimpleNamespace(**yaml.safe_load(f))

    if args.verbose:
        print("--- Configuration loaded succesfully ---")

    DEFAULTS = {
        "rnn_layers": [2],
        "hidden_size": [256, 512, 1024],
        "emb_size": [16, 32, 64, 128],
    }

    search_space = {k: extras[k] if extras.get(k) else v for k,v in DEFAULTS.items()}
    logger.info("Search space: %s", search_space)

    torch.set_default_dtype(torch.float64)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output.mkdir(parents=True, exist_ok=True)

    logger.info("Loading datasets from %s", cfg.data_path)

    train_df, val_df, _ = load_datasets(cfg, cfg.val_split, args.data_path, args.regr_path)
    train_dataset = TensorDataset(train_df, cfg, device)
    val_dataset = TensorDataset(val_df, cfg, device)
    _, metadata = load_sample_data(args.data_path, cfg)
    
    objective = Objective(cfg, search_space, train_dataset, val_dataset, device, args.output, metadata=metadata)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.GridSampler(search_space))
    study.optimize(objective, n_trials=args.n_trials, timeout=args.timeout or None)

    logger.info("Best trial params: %s", study.best_trial.params)
    logger.info("Best validation loss: %.5f", objective.best_loss)

    embeddings_path = save_best_embeddings(objective.best_cfg, objective.best_model_path, args.output, device)
    logger.info(
        "Saved best model to %s and embeddings to %s", objective.best_model_path, embeddings_path
    )


if __name__ == "__main__":
    main()
