import pandas as pd
from pathlib import Path
import os
import yaml
import argparse
from types import SimpleNamespace
import locale
locale.setlocale(locale.LC_TIME, "C") # make sure the month names are in English for parsing

def fmt_date(d: str, h: str, tz='Europe/London'):
    """Convert SETTLEMENT_DATE and SETTLEMENT_PERIOD to a UTC timestamp."""
    first, _, last = d.split('-')
    
    if len(first) == 2 and len(last) == 2:
        date = '%d-%b-%y'
    elif len(first) == 2 and len(last) == 4:
        date = '%d-%b-%Y'
    else:
        date = '%Y-%m-%d'

    H = (int(h)-1) // 2
    M = 30 * ((int(h)-1) % 2)
    string = f"{d.strip('"').lower()} {H:02d}:{M:02d}:00"
    ts = pd.to_datetime(string, format=f'{date} %H:%M:%S', errors='coerce')
    return ts.tz_localize(tz, ambiguous='NaT', nonexistent='NaT').tz_convert('UTC')


def transform_demand(path: Path, cfg: SimpleNamespace) -> pd.DataFrame:
    """Transform the demand data by converting SETTLEMENT_DATE and 
    SETTLEMENT_PERIOD to datetime.
    
    Parameters:
        path: Path to the CSV files containing the demand data.
        cfg: configuration containing selected years for filtering.
    
    Returns:
        DataFrame with the 'timestamp' column converted to datetime, set as the index, 
        and the original 'timestamp' column dropped.
    """

    demand = []

    for year in cfg.years:
        file, *_ = list(path.rglob(f"*{year}.csv"))
        df = pd.read_csv(file)
        df['timestamp'] = df.apply(lambda x: fmt_date(x['SETTLEMENT_DATE'], x['SETTLEMENT_PERIOD']), axis=1)
        df = df.dropna()
        df.set_index('timestamp', inplace=True)
        df.rename(columns={'ND': 'demand_mw'}, inplace=True)
        demand.append(df[['demand_mw']])
    
    return pd.concat(demand).sort_index()



if __name__ == "__main__":
    # Define the path to the raw data and the configuration for selected years
    args = argparse.ArgumentParser()
    args.add_argument("--config", type=str, default="data/config.yaml", help="Path to the configuration file")
    args.add_argument("--path", type=str, default="data/raw", help="Path to the raw data directory")
    args.add_argument("--processed_file", type=str, default="data/demand.parquet", help="Output Parquet file name")
    args = args.parse_args()

    # Load the configuration
    with open(Path(args.config), "r") as f:
        cfg = yaml.safe_load(f)
    cfg = SimpleNamespace(**cfg)

    # Transform the demand data
    demand = transform_demand(Path(args.path), cfg)
    if os.path.exists(args.processed_file):
        print(f"Warning: {args.processed_file} already exists and will be overwritten.")
    demand.to_parquet(args.processed_file)
