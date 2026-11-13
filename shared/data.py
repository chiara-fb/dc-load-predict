import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
from types import SimpleNamespace
import holidays


UK_HOLIDAYS = list(holidays.UK(subdiv="ENG", years=range(2020, 2030)))

CYCLICAL_FEATURES = {"hour": 24, 
                    "dayofweek": 7, 
                    "quarter": 4, 
                    "month": 12}

BOOLEAN_FEATURES = {"is_weekday": lambda t: t.dayofweek < 5, 
                    "is_holiday": lambda t: t.date.isin(UK_HOLIDAYS)}


def compute_peak_hours(s: pd.Series, cfg: SimpleNamespace) -> pd.Series:
    """Return a boolean pd.Series of peak hours of utilisation rate. 
      - an hour is a *peak* if its utilisation is above (1 + cfg.threshold) x the rolling mean
      - a day is a peak day if it has at least one peak hour.
      - trailing rolling mean is which covers cfg.peak_window up to and including the hour
    """
    s_eps = s + 0.001 # + epsilon for robustness in long periods of 0 mean
    # found +1e-4 to be too mild, +1e-2 too aggressive
    rolling_mean = s_eps.rolling(cfg.peak_window).mean()
    is_peak = s_eps > (1 + cfg.peak_threshold) * rolling_mean
    
    return is_peak.astype(float)

def process_data(df, cfg: SimpleNamespace, regr_df:pd.DataFrame|None=None, dropna:bool=True) -> pd.DataFrame:
    """Long table (timestamp, item_id, target, regressors, time features) of the hourly utilisation.
    Parameters:
        dropna: drop the hours without a reading; False keeps the regular hourly grid
            (NaN target), so that forecast windows can be checked for gaps instead of spanning them
    """
    df_processed = df.stack().reset_index()
    if dropna:
        df_processed = df_processed.dropna()

    # change default column names from load_sample_data
    df_processed = df_processed.rename(columns={0: 'target',
                                      'unit': 'item_id'}) 

    if getattr(cfg, "transform") == "peak": 
        df_processed = df_processed.rename(columns={"target": "utilisation_rate"})
        s_util = (df_processed.set_index("timestamp")
                  .groupby("item_id")["utilisation_rate"])
        target = s_util.apply(lambda s: compute_peak_hours(s, cfg))
        target = target.rename("target").reset_index()
        df_processed = df_processed.merge(target, on=["timestamp", "item_id"])

    if regr_df is not None: 
        # scale regressors by their maximum value during training; booleans stay 0/1
        regr_feat = regr_df[cfg.regr_features] 
        train_years = regr_feat.index.year < cfg.years[-1]
        scale = regr_feat[train_years].abs().max().replace(0, 1)
        regr_feat = regr_feat / scale
        print(regr_feat.columns)
        df_processed = df_processed.join(regr_feat, on="timestamp")

    for feat in getattr(cfg, "time_features", []): 
        time_col = df_processed['timestamp'].dt
        
        if feat in CYCLICAL_FEATURES:
            freq = CYCLICAL_FEATURES[feat]
            time_attr = getattr(time_col, feat)
            df_processed[f"{feat}_sin"] = np.sin(2 * np.pi * time_attr / freq)
            df_processed[f"{feat}_cos"] = np.cos(2 * np.pi * time_attr / freq) 
        
        elif feat in BOOLEAN_FEATURES: 
            func = BOOLEAN_FEATURES[feat]
            df_processed[feat] = func(time_col).astype(int)

        else: 
            raise Exception("Feature must be one of hour, dayofweek, quarter, month, is_weekday or is_holiday.")

    # Makes sure that dataframe is in a format compatible with DictDataset and TensorDataset
    first = ["timestamp", "item_id", "target"] 
    if getattr(cfg, "transform") == "peak": 
        first.append("utilisation_rate")
    df_processed = df_processed.sort_values(by=["item_id", "timestamp"]).reset_index(drop=True)
    df_processed = df_processed[first + [c for c in df_processed.columns if c not in first]]

    return df_processed



def train_val_split(df_processed: pd.DataFrame, val_split:float) -> tuple[pd.DataFrame, pd.DataFrame|None]:
    
    train_data = []
    val_data = []

    if val_split == 0: 
        return df_processed, None
    
    for uid, unit_series in df_processed.groupby('item_id'):
        val_len = int(len(unit_series) * val_split)
        train_series = unit_series.iloc[:-val_len]
        val_series = unit_series.iloc[-val_len:]
        train_data.append(train_series)
        val_data.append(val_series)

    train_data = pd.concat(train_data, ignore_index=True)
    val_data = pd.concat(val_data, ignore_index=True)

    return train_data, val_data


def generate_subsequences(df_len: int, context_len: int, pred_len: int, counter_start:int = 0) -> list:
    subsequences = []
    for j in range(0, df_len - context_len - pred_len + 1, pred_len):
        k = counter_start + j
        subsequences.append((k, k + context_len, k + context_len + pred_len))

    return subsequences


def generate_index_map(df: pd.DataFrame, context_len: int, pred_len: int) -> list:
    "Maps the index of the dataframe to the related subsequences of context and prediction"
    index_map = []
    counter_start = 0
    
    for _, unit_df in df.groupby("item_id"):
        df_len = len(unit_df)
        subseq = generate_subsequences(df_len, 
                                       context_len, 
                                       pred_len, 
                                       counter_start=counter_start)
        
        index_map.extend(subseq)
        counter_start+= df_len

    return index_map


class DictDataset(Dataset):
    """Creates a Pandas Dataset for the given dataframe and configuration. It generates pd.Series for the context and prediction 
    subsequences based on the specified lengths.

    Compatible with Chronos2Pipeline().predict()

    Args:
        df (pd.DataFrame): The input dataframe containing the data.
        cfg (SimpleNamespace): Configuration object containing parameters such as input and output sequence lengths.
    """
    def __init__(self, df_processed: pd.DataFrame, cfg:SimpleNamespace):

        if not df_processed["item_id"].is_monotonic_increasing: 
            df_processed = df_processed.sort_values("item_id")
            print("Dataframe must be sorted by 'item_id'.")

        first = ['timestamp', 'item_id', 'target']
        if not all(col == idx for col, idx in zip(df_processed.columns, first)):
            df_processed = df_processed[first + [c for c in df_processed.columns if c not in first]]
            print(f"Dataframe columns must begin with {first}.")
        
        self.df = df_processed
        self.cfg = cfg
        self.in_seq_len = cfg.in_seq_len
        self.out_seq_len = cfg.out_seq_len
        self.index_map = generate_index_map(df_processed, self.in_seq_len, self.out_seq_len)

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, idx):
        i, j, k = self.index_map[idx]        

        context, output = {}, {}
        past_cov, future_cov = {}, {}
        
        for col in self.df.columns: 
            if col == "timestamp":
                pass
            elif col == "item_id": 
                output["item_id"] = self.df.iloc[i]["item_id"]
            elif col == "target": 
                context["target"] = self.df.iloc[i:j]["target"].values
                output["target"] = self.df.iloc[j:k]["target"].values
            elif col == "utilisation_rate": 
                past_cov[col] = self.df.iloc[i:j][col].values
            else: 
                past_cov[col] = self.df.iloc[i:j][col].values
                future_cov[col] = self.df.iloc[j:k][col].values

        context["past_covariates"] = past_cov
        context["future_covariates"] = future_cov

        return context, output


class TensorDataset(DictDataset):
    """Creates a Tensor Dataset for the given dataframe and configuration. It generates tensors for the context and prediction 
    subsequences based on the specified lengths.

    Compatible with model.EncoderDecoder().forward()

    Args:
        df (pd.DataFrame): The input dataframe containing the data.
        cfg (SimpleNamespace): Configuration object containing parameters such as input and output sequence lengths.
        device: The device to move the tensors to.
    """

    def __init__(self, df_processed: pd.DataFrame, cfg:SimpleNamespace, device):

        super().__init__(df_processed, cfg)
        self.device = device        

    def __getitem__(self, idx):
       
        # start_idx, context_idx, pred_idx = self.index_map[idx]
        # context_tf = self.df[start_idx:context_idx, 1:]
        # future_tf = self.df[context_idx:pred_idx, 2:]
        # target_tf = self.df[context_idx:pred_idx, [1]]

        context, output = super().__getitem__(idx)
        past_cov = context["past_covariates"]       
        future_cov = context["future_covariates"]

        future = torch.stack([
            torch.tensor(v, device=self.device) for v in future_cov.values()
            ], dim=-1)
        past = torch.stack([
            torch.tensor(context['target'], device=self.device), 
            *[torch.tensor(v, device=self.device) for v in past_cov.values()],
            ], dim=-1)
        
        item = torch.zeros(len(self.cfg.units), device=self.device)
        item[self.cfg.units.index(output["item_id"])] = 1
        target = torch.tensor(output["target"], device=self.device)
        target = target.unsqueeze(dim=-1)

        return (past, future, item), target
