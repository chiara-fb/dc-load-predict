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
from shared.train import save_encdec_model
from forecast.trainer import Trainer, load_datasets
from datetime import datetime as dt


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
        # only allows the full name for the parser
        allow_abbrev=False,
    )
    parser.add_argument("--config", type=str, default="input/config.yaml")
    # by default, use data path and regr path as in the config file
    parser.add_argument("--data_path", type=str, default="input/raw/ukpn-data-centre-demand-profiles.parquet")
    # here should use *historical forecasts* for the statistical analysis
    parser.add_argument("--regr_path", type=str, default="input/weather_fcst.parquet")
    parser.add_argument("--output", type=str, default="runs/hyperparameter_search")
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

    Each instance writes to its own timestamped subfolder of `output_dir`:
    one TensorBoard run per trial, plus a `best/` folder with the weights,
    config and embeddings of the best trial so far. `best/` is overwritten
    whenever a new trial improves on the previous best validation loss.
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
        output_dir: parent directory of this search's timestamped subfolder
        metadata: optional metadata for the embeddings
        """
        self.cfg = cfg
        self.search_space = search_space
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.device = device
        self.output_dir = Path(output_dir) / dt.today().strftime("%Y%m%d_%H%M%S")
        self.best_loss = float("inf")
        # self.best_cfg: SimpleNamespace | None = None
        self.metadata = metadata
        

    def __call__(self, trial: optuna.Trial) -> float:
        """Train one EmbedEncoderDecoder with trial-suggested hyperparameters
        and return its validation loss for Optuna to minimize.
        Parameters:
            trial: the active Optuna trial, used to suggest a value for
                every key in the search space
        Returns:
            val_loss: mean of the last 5 values of the trial's logged
                "Val/loss" scalar (of all values if fewer were logged)
        """
        params = {name: trial.suggest_categorical(name, values) for name, values in self.search_space.items()}
        run_cfg = SimpleNamespace(**{**vars(self.cfg), **params})

        run_model = EmbedEncoderDecoder(run_cfg).to_device(self.device)
        run_name = "_".join(f"{name}-{value}" for name, value in params.items())
        run_trainer = Trainer(
            model=run_model,
            cfg=run_cfg,
            device=self.device,
            writer_dir=self.output_dir / run_name,
            train_dataset=self.train_dataset,
            val_dataset=self.val_dataset,
            metadata=self.metadata,
        )
        run_trainer.train()


        #retrieve the loss metrics stored during training
        loss_list = retrieve_logged_metric("Val/loss", self.output_dir, run_name)
        # The best model is the one with the best validation losses in the last 5 val runs
        # if fewer than 5 runs are available, averages over the entire list
        val_loss = np.mean(loss_list[-5:])

        if val_loss < self.best_loss:
            self.best_loss = val_loss
            # self.best_cfg = trial_cfg
            save_encdec_model(run_model, run_cfg, self.output_dir / "best")

        del run_trainer, run_model
        
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        return val_loss




def main() -> None:
    """Run the end-to-end hyperparameter search: load data, then run the Optuna
    study until it hits --n-trials or --timeout. The best trial's weights,
    config and unit embeddings are saved during the search, in a timestamped
    subfolder of --output.
    """
    args, extras = parse_args()

    with open(args.config) as f:
        cfg = SimpleNamespace(**yaml.safe_load(f))

       

    DEFAULTS = {
        "rnn_layers": [2],
        "hidden_size": [256, 512, 1024],
        "emb_size": [16, 32, 64, 128],
    }

    # if args.verbose --> logger should print information, otherwise only warnings
    logging.basicConfig(level=(logging.INFO if args.verbose else logging.WARNING), format="%(asctime)s %(levelname)s %(message)s")
    optuna.logging.set_verbosity(logging.INFO if args.verbose else logging.WARNING)
    logger = logging.getLogger(__name__)

    logger.info("--- Configuration loaded succesfully ---")

    search_space = {k: extras[k] if extras.get(k) else v for k,v in DEFAULTS.items()}
    logger.info("Search space: %s", search_space)

    torch.set_default_dtype(torch.float64)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading datasets from %s", cfg.data_path)

    train_df, val_df, _ = load_datasets(cfg, cfg.val_split, Path(args.data_path), Path(args.regr_path))
    train_dataset = TensorDataset(train_df, cfg, device)
    val_dataset = TensorDataset(val_df, cfg, device)
    _, metadata = load_sample_data(Path(args.data_path), cfg)
    
    objective = Objective(cfg, search_space, train_dataset, val_dataset, device, output_dir, metadata=metadata)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.GridSampler(search_space))
    study.optimize(objective, n_trials=args.n_trials, timeout=args.timeout or None)

    logger.info("Best trial params: %s", study.best_trial.params)
    logger.info("Best validation loss: %.5f", objective.best_loss)


if __name__ == "__main__":
    main()
