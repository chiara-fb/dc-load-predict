import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from types import SimpleNamespace

import yaml


def load_config(path: str) -> SimpleNamespace:
    """Load a YAML configuration file into a SimpleNamespace.
    Parameters:
        path: path to the YAML file (e.g. "data/config.yaml")
    Returns:
        cfg: SimpleNamespace with every key in the file
    """
    with open(path) as f:
        config = yaml.safe_load(f)
    return SimpleNamespace(**config)


def train_val_test_split(df: pd.DataFrame, cfg: SimpleNamespace) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    
    train_data = []
    val_data = []
    test_data = []

    df_copy = df[cfg.units].copy().stack().reset_index()
    df_copy = df_copy.dropna()
    df_copy = df_copy.rename(columns={0: 'target', 
                                      'anonymised_data_centre_name':'item_id'})

    for name, freq in zip(["hour","dayofweek","month"],[24,7,12]):
        time_attr = getattr(df_copy['timestamp'].dt, name)
        df_copy[f"{name}_sin"] = np.sin(2 * np.pi * time_attr / freq)
        df_copy[f"{name}_cos"] = np.cos(2 * np.pi * time_attr / freq) 
    
    for uid, unit_series in df_copy.groupby('item_id'):
        train_len = int(len(unit_series) * cfg.train_split)
        val_len = int(len(unit_series) * cfg.val_split)
        train_series = unit_series.iloc[:train_len]
        val_series = unit_series.iloc[train_len: train_len + val_len]
        test_series = unit_series.iloc[train_len + val_len:]

        train_data.append(train_series)
        val_data.append(val_series)
        test_data.append(test_series)

    if train_data:
        train_data = pd.concat(train_data, ignore_index=True)
    if val_data:
        val_data = pd.concat(val_data, ignore_index=True)
    if test_data:
        test_data = pd.concat(test_data, ignore_index=True)

    return train_data, val_data, test_data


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


class PandasDataset(Dataset):
    """Creates a Pandas Dataset for the given dataframe and configuration. It generates pd.Series for the context and prediction 
    subsequences based on the specified lengths.

    Compatible with Chronos2Pipeline().predict_df()

    Args:
        df (pd.DataFrame): The input dataframe containing the data.
        cfg (SimpleNamespace): Configuration object containing parameters such as input and output sequence lengths.
    """
    def __init__(self, df: pd.DataFrame, cfg:SimpleNamespace):
        self.df = df
        self.cfg = cfg
        self.in_seq_len = cfg.in_seq_len
        self.out_seq_len = cfg.out_seq_len
        self.index_map = generate_index_map(df, self.in_seq_len, self.out_seq_len)

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, idx):
        start_idx, context_idx, pred_idx = self.index_map[idx]        
        
        context_df = self.df.iloc[start_idx:context_idx]
        pred_df = self.df.iloc[context_idx:pred_idx]

        return context_df, pred_df


class TensorDataset(PandasDataset):
    """Creates a Tensor Dataset for the given dataframe and configuration. It generates tensors for the context and prediction 
    subsequences based on the specified lengths.

    Compatible with model.EncoderDecoder().forward()

    Args:
        df (pd.DataFrame): The input dataframe containing the data.
        cfg (SimpleNamespace): Configuration object containing parameters such as input and output sequence lengths.
        device: The device to move the tensors to.
    """

    def __init__(self, df: pd.DataFrame, cfg:SimpleNamespace, device):
        super().__init__(df, cfg)
        self.device = device
        self.df =  torch.tensor(self.df[[
                    "item_id","target",
                    "hour_sin","hour_cos",
                    "dayofweek_sin","dayofweek_cos",
                    "month_sin","month_cos"]].values
                    ).to(self.device)
        

    def __getitem__(self, idx):
       
        start_idx, context_idx, pred_idx = self.index_map[idx]
        context_tf = self.df[start_idx:context_idx, 1:]
        future_tf = self.df[context_idx:pred_idx, 2:]
        target_tf = self.df[context_idx:pred_idx, [1]]
        
        uid = self.df[start_idx, 0]
        id_tf = torch.zeros(len(self.cfg.units), device=self.device)
        id_tf[self.cfg.units.index(uid)] = 1
        
        return (context_tf, future_tf, id_tf), target_tf


    