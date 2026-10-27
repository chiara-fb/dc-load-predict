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




def transform_weather(path: Path) -> pd.DataFrame:
    """Read the daily weather CSV and drop the columns without enough readings
    (snow and wind direction are empty, precipitation is missing on most days).
    Returns:
        weather: tavg, tmin, tmax (°C), wspd, wpgt (km/h), pres (hPa), tsun (min)
            index: UK local midnight of each day
    """
    weather = pd.read_csv(path, parse_dates=["date"], index_col="date")
    weather = weather.drop(columns=["snow", "wdir", "prcp"]).dropna()
    weather.index.name = "timestamp"
    weather.index = weather.index.tz_localize("Europe/London")
    weather = weather.resample("h").ffill()
    
    for temp in ["tavg", "tmin", "tmax"]:
        for degree in [20, 25, 30]:
            weather[f"{temp}_above_{degree}"] = (weather[temp] > degree).astype(int)
    
        weather[f"{temp}_below_0"] = (weather[temp] < 0).astype(int)
    
    return weather




if __name__ == "__main__":
    # Define the path to the raw data and the configuration for selected years
    args = argparse.ArgumentParser()
    args.add_argument("--config", type=str, default="input/config.yaml", help="Path to the configuration file")
    args.add_argument("--path", type=str, default="input/raw", help="Path to the raw data directory")
    args.add_argument("--processed_demand_file", type=str, default="input/demand.parquet", help="Output .parquet file for demand")
    args.add_argument("--processed_weather_file", type=str, default="input/weather.parquet", help="Output .parquet file for weather")    
    args = args.parse_args()

    # Load the configuration
    with open(Path(args.config), "r") as f:
        cfg = yaml.safe_load(f)
    cfg = SimpleNamespace(**cfg)

    # Transform the demand data
    base_path = Path(args.path)
    demand = transform_demand(base_path, cfg)

    if os.path.exists(args.processed_demand_file):
        print(f"Warning: {args.processed_demand_file} already exists and will be overwritten.")
    demand.to_parquet(args.processed_demand_file)

    # Transform the weather data
    weather_file = base_path / "london_weather_centre.csv"
    weather = transform_weather(weather_file)
    
    if os.path.exists(args.processed_weather_file):
        print(f"Warning: {args.processed_weather_file} already exists and will be overwritten.")
    weather.to_parquet(args.processed_weather_file)