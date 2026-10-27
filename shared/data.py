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

    if regr_df is not None: 
        df_processed = df_processed.join(regr_df, on="timestamp")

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

    return df_processed



def train_val_split(df_processed: pd.DataFrame, val_split:float) -> tuple[pd.DataFrame, pd.DataFrame|None]:
    
    train_data = []
    val_data = []
    
    for uid, unit_series in df_processed.groupby('item_id'):
        val_len = int(len(unit_series) * val_split)
        train_series = unit_series.iloc[:-val_len]
        val_series = unit_series.iloc[-val_len:]
        train_data.append(train_series)
        val_data.append(val_series)

    train_data = pd.concat(train_data, ignore_index=True)
    
    if val_data:
        val_data = pd.concat(val_data, ignore_index=True)
    else: 
        val_data = None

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


class PandasDataset(Dataset):
    """Creates a Pandas Dataset for the given dataframe and configuration. It generates pd.Series for the context and prediction 
    subsequences based on the specified lengths.

    Compatible with Chronos2Pipeline().predict_df()

    Args:
        df (pd.DataFrame): The input dataframe containing the data.
        cfg (SimpleNamespace): Configuration object containing parameters such as input and output sequence lengths.
    """
    def __init__(self, df_processed: pd.DataFrame, cfg:SimpleNamespace):

        self.df = df_processed
        self.cfg = cfg
        self.in_seq_len = cfg.in_seq_len
        self.out_seq_len = cfg.out_seq_len
        self.index_map = generate_index_map(df_processed, self.in_seq_len, self.out_seq_len)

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

    def __init__(self, df_processed: pd.DataFrame, cfg:SimpleNamespace, device):

        df_processed = df_processed.drop(columns=["timestamp"]) # drop timestamp because it cannot be processed
        super().__init__(df_processed, cfg)
        self.device = device
        self.df =  torch.tensor(self.df.values).to(self.device)
        

    def __getitem__(self, idx):
       
        start_idx, context_idx, pred_idx = self.index_map[idx]
        context_tf = self.df[start_idx:context_idx, 1:]
        future_tf = self.df[context_idx:pred_idx, 2:]
        target_tf = self.df[context_idx:pred_idx, [1]]
        
        uid = self.df[start_idx, 0]
        id_tf = torch.zeros(len(self.cfg.units), device=self.device)
        id_tf[self.cfg.units.index(uid)] = 1
        
        return (context_tf, future_tf, id_tf), target_tf
