"""Compare day-ahead forecasts of persistence, an informed panel regression, the
encoder-decoder and Chronos-2 on the same windows.

Every model receives the train and test datasets built by shared.data.process_data and returns two error dataframes (train windows, test
windows) with one row per forecast hour:
    item_id, origin, horizon, timestamp, target, prediction, error (= prediction - target)

The windows are those of shared.data.generate_index_map: in_seq_len hours of context
followed by out_seq_len forecast hours, within one split. Since process_data keeps whole
days only, the forecasts are issued at local midnight. Run from the repo root:

    python forecast/run_comparison.py"""

import argparse
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import statsmodels.api as sm
import torch
from torch.utils.data import DataLoader
import yaml
from chronos import Chronos2Pipeline
from shared.select import load_sample_data
from shared.data import process_data, DictDataset, TensorDataset
from cluster.model.embed_encoder_decoder import EmbedEncoderDecoder
from tqdm import tqdm




def fit_persistence(df_train: pd.DataFrame, df_test: pd.DataFrame) -> tuple:
    """Day-ahead persistence: repeat the last out_seq_len hours of the context
    (with a 24h horizon, the same hours of the previous day)."""

    errors = {}
    
    for step, df in zip(["train","test"], (df_train, df_test)):  
        y_true = df.set_index(["timestamp", "item_id"])["target"]
        y_wide = y_true.unstack("item_id")
        y_pred = y_wide.shift(24, freq="h").stack()
        y_pred = y_pred.reindex(y_true.index)
        errors[step] = (y_true - y_pred).abs().dropna()
                    
    return errors["train"], errors["test"]




def fit_regression(df_train: pd.DataFrame, df_test: pd.DataFrame, cfg: SimpleNamespace) -> tuple:
    """Informed panel regression: OLS with unit fixed effects on the features of
    regression_design, fitted on the forecast hours of the train windows."""

    errors = {}
    
    for step, df in zip(["train","test"], (df_train, df_test)):  
        df = df.set_index(["timestamp", "item_id"])
        wide = df["target"].unstack("item_id")
        for h in (24, 168):
            lag = wide.shift(h, freq="h").stack().reindex(df.index)
            df[f"lag_{h}"] = lag
        
        df = df.dropna()
        unit = df.index.get_level_values("item_id")
        unit_dummy = pd.get_dummies(unit).set_index(df.index)
        df = pd.concat([df, unit_dummy], axis=1)
        
        X = df[df.columns.drop("target")]
        y_true = df["target"]

        if step == "train":
            res = sm.OLS(y_true, X).fit(cov_type="cluster", 
                            cov_kwds={"groups": pd.factorize(unit)[0]})

        y_pred = X @ res.params
        errors[step] = (y_true - y_pred).abs().dropna()
    
    return errors["train"], errors["test"]



def fit_encdec(df_train: pd.DataFrame, df_test: pd.DataFrame, cfg: SimpleNamespace, model_version:str|None) -> tuple:
    """Encoder-decoder with unit embeddings, with the weights saved by cluster/trainer.py
    (cfg.encdec_weights); cfg must match the training config. The windows are fed through
    TensorDataset, as in training."""
    
    model = EmbedEncoderDecoder(cfg)
    
    try:
        model.load_state_dict(torch.load(cfg.encdec_weights, map_location="cpu"))
    except: 
        print("No file were loaded - model runs without trained weights")
    
    model.eval()

    errors = {}
    
    for step, df in zip(["train","test"], (df_train, df_test)):
        dataset = TensorDataset(df, cfg, device="cpu")
        y_true, y_pred = [], []
        
        with torch.no_grad():
            for x, _ in tqdm(DataLoader(dataset, batch_size=cfg.batch_size)):
                y_pred.append(model(x).squeeze(-1).numpy())
        
        # retrieves the original indices in the dataset
        rows = np.concatenate([np.arange(c, p) for _, c, p in dataset.index_map])
        # use original indices to setup true y
        y_true = dataset.df.iloc[rows].set_index(["timestamp", "item_id"])["target"]
        # make a pd.Series out of the predictions with the same setup
        y_pred = pd.Series(np.concatenate(y_pred).ravel(), index=y_true.index)
        errors[step] = (y_true - y_pred).abs().dropna()    
    
    return errors["train"], errors["test"]


def fit_chronos(df_train: pd.DataFrame, df_test: pd.DataFrame, cfg: SimpleNamespace, chunk=200) -> tuple:
    """Zero-shot Chronos-2 on the same in_seq_len context as the encoder-decoder. The
    windows come from PandasDataset; each one is passed to predict_df as its own series.
    Parameters:
        chunk: windows sent to predict_df at once (bounds the memory of the long tables)
    """

    pipeline = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cpu")
    errors = {}
    y_pred = []

    for step, df in zip(["train","test"], (df_train, df_test)):
        dataset = DictDataset(df, cfg)
        contexts = [dataset[i][0] for i in range(len(dataset))]
        
        for start in tqdm(range(0, len(contexts), chunk)):
            _, mean = pipeline.predict_quantiles(
                contexts[start:start + chunk],
                prediction_length=cfg.out_seq_len,
                quantile_levels=[0.5],
                batch_size=cfg.batch_size,
            )
            y_pred.extend(m.squeeze(0).numpy() for m in mean)

        rows = np.concatenate([np.arange(c, p) for _, c, p in dataset.index_map])
        y_true = dataset.df.iloc[rows].set_index(["timestamp", "item_id"])["target"]
        y_pred = pd.Series(np.concatenate(y_pred), index=y_true.index)
        errors[step] = (y_true - y_pred).abs().dropna()
    
    return errors["train"], errors["test"]


def summarize(errors: dict[str, pd.DataFrame]) -> pd.DataFrame:
    #TODO: change this
    """MAE and RMSE pooled over all forecast hours, median of the per-unit MAE and median
    per-unit MAE skill against persistence, on the hours that every model predicted."""
    err = pd.DataFrame({m: e.set_index(["item_id", "origin", "horizon"])["error"]
                        for m, e in errors.items()}).dropna()
    unit_mae = err.abs().groupby(level="item_id").mean()
    table = pd.DataFrame({"MAE": err.abs().mean(),
                          "RMSE": np.sqrt((err ** 2).mean()),
                          "median unit MAE": unit_mae.median()})
    if "persistence" in err:
        table["median unit skill"] = (1 - unit_mae.div(unit_mae["persistence"], axis=0)).median()
    table.attrs["hours"] = len(err)
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare day-ahead forecasting models.")
    parser.add_argument("--config", type=str, default="input/config.yaml")
    parser.add_argument("--data_path", type=str, default="input/raw/ukpn-data-centre-demand-profiles.parquet")
    parser.add_argument("--regr_path", type=str, default="input/weather.parquet")
    parser.add_argument("--encdec_version", type=str, default=None)
    parser.add_argument("--output", type=str, default="output/forecasts")

    args = parser.parse_args()

    torch.set_default_dtype(torch.float64)
    with open(args.config) as f:
        cfg = SimpleNamespace(**yaml.safe_load(f))

    df, _ = load_sample_data(args.data_path, cfg)
    regr_df = pd.read_parquet(args.regr_path)[cfg.regr_features]
    df_processed = process_data(df, cfg, regr_df)
    df_processed["timestamp"] = (df_processed["timestamp"]
                                 .dt.tz_convert("UTC")
                                 .dt.tz_localize(None))
    print(df_processed.columns)
    last_year = df_processed["timestamp"].dt.year == cfg.years[-1]
    df_train, df_test = df_processed[~last_year], df_processed[last_year]

    errors = {}

    # errors["persistence"] = fit_persistence(df_train, df_test)
    # print("Persistence works")
    # errors["regression"] = fit_regression(df_train, df_test, cfg)
    # print("Regression works")
    # errors["chronos"] = fit_chronos(df_train, df_test, cfg)
    # print("Chronos works")
    errors["encdec"] = fit_encdec(df_train, df_test, cfg, args.encdec_version)
    print("Encdec works")

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    # for name, (train_err, test_err) in errors.items():
    #     table = summarize(err)
    #     print(f"\n{split} ({table.attrs['hours']} forecast hours)")
    #     print(table.round(4))


if __name__ == "__main__":
    main()
