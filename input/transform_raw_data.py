import pandas as pd
import numpy as np
from pathlib import Path
import os
import yaml
import argparse
from types import SimpleNamespace
import locale
import json
from pyproj import Transformer
from shapely.geometry import Point, shape
from shapely.ops import unary_union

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



def daily_to_hourly(daily: pd.DataFrame) -> pd.DataFrame:
    """Spread daily values over the hours of each UK local day.
    Parameters:
        daily: one row per day, index of naive dates (local calendar days)
    Returns:
        hourly: the daily values forward-filled to every hour, index "timestamp" with
            tz=Europe/London; every day has all its hours (23 or 25 on DST switch days),
            including the last day, which resample("h").ffill() cut off after 00:00
    """
    daily = daily.copy()
    daily.index = daily.index.tz_localize("Europe/London")
    hours = pd.date_range(daily.index[0], daily.index[-1] + pd.DateOffset(days=1),
                          freq="h", inclusive="left", name="timestamp")
    return daily.reindex(hours, method="ffill")


def add_temperature_indicators(weather: pd.DataFrame) -> pd.DataFrame:
    """Add binary indicators tavg/tmin/tmax above 20, 25, 30 °C and below 0 °C."""
    for temp in ["tavg", "tmin", "tmax"]:
        for degree in [20, 25, 30]:
            weather[f"{temp}_above_{degree}"] = (weather[temp] > degree).astype(int)

        weather[f"{temp}_below_0"] = (weather[temp] < 0).astype(int)

    return weather


def transform_weather(path: Path) -> pd.DataFrame:
    """Read the daily weather CSV and drop the columns without enough readings
    (snow and wind direction are empty, precipitation is missing on most days).
    Returns:
        weather: tavg, tmin, tmax (°C), wspd, wpgt (km/h), pres (hPa), tsun (min)
            index: every hour of each UK local day, tz=Europe/London
    """
    weather = pd.read_csv(path, parse_dates=["date"], index_col="date")
    weather = weather.drop(columns=["snow", "wdir", "prcp"]).dropna()
    weather = daily_to_hourly(weather)
    return add_temperature_indicators(weather)


def transform_weather_fcst(path: Path) -> pd.DataFrame:
    """Read the daily Open-Meteo CSV and prepare it like transform_weather.
    The file starts with a location block (latitude, ..., timezone), a blank line and
    then the daily table, whose header holds the variable names with units, e.g.
    "temperature_2m_mean (°C)". The days are taken as UK local days, as for Meteostat;
    if the file was downloaded with timezone=GMT, its daily values are aggregated over
    UTC days, which in summer are shifted by one hour against the local day.
    Returns:
        weather: tavg, tmin, tmax, tapp (apparent temperature) in °C, and the same
            temperature indicators as transform_weather
            index: every hour of each UK local day, tz=Europe/London
    """
    new_names = {
    "temperature_2m_mean": "tavg",
    "temperature_2m_min": "tmin",
    "temperature_2m_max": "tmax",
    "apparent_temperature_mean": "tapp",
    }
    
    with open(path, encoding="utf-8") as f:
        header_row = next(i for i, line in enumerate(f) if line.startswith("time,"))

    weather = pd.read_csv(path, skiprows=header_row, encoding="utf-8")
    weather.columns = [c.split(" (")[0] for c in weather.columns]  # drop the units
    weather = weather.rename(columns=new_names)
    weather["time"] = pd.to_datetime(weather["time"])
    weather = weather.set_index("time")[list(new_names.values())].dropna()

    weather = daily_to_hourly(weather)
    return add_temperature_indicators(weather)


def get_ukpn_areas(geojson: Path) -> list[tuple[str, str, shape]]:
    """Read the UKPN licence areas from a GeoJSON file.
    Returns:
        areas: list of (DNO, licence area, geometry) tuples
    """
    features = json.loads(geojson.read_text())["features"]
    areas = [(f["properties"]["DNO"], f["properties"]["Area"], shape(f["geometry"])) for f in features]
        
    return areas

def add_licence_areas(sites: pd.DataFrame, areas) -> pd.DataFrame:
    """DNO, licence area, UKPN flag and distance to the UKPN border (km) per site."""

    ukpn_border = unary_union([g for dno, _, g in areas if dno == "UKPN"]).boundary
    to_bng = Transformer.from_crs("EPSG:4326", "EPSG:27700", always_xy=True)

    rows = []
    for lon, lat in zip(sites["Longitude"], sites["Latitude"]):
        if pd.isna(lon) or pd.isna(lat):
            rows.append({"dno": None, "dno_area": None, "dno_match": "no coordinates", "km_to_ukpn_border": np.nan})
            continue
        p = Point(*to_bng.transform(lon, lat))
        dist = [g.distance(p) / 1000 for _, _, g in areas]   # 0 inside the polygon
        i = int(np.argmin(dist))
        match = "inside" if dist[i] == 0 else ("nearest" if dist[i] <= 5.0 else "outside")
        dno, area = (areas[i][0], areas[i][1]) if match != "outside" else (None, None)
        rows.append({"dno": dno, "dno_area": area, "dno_match": match,
                     "km_to_ukpn_border": round(ukpn_border.distance(p) / 1000, 2)})
    out = pd.DataFrame(rows, index=sites.index)
    sites = sites[out["dno"].eq("UKPN").where(out["dno"].notna())]   # NaN where unknown
    
    return sites





if __name__ == "__main__":
    # Define the path to the raw data and the configuration for selected years
    args = argparse.ArgumentParser()
    args.add_argument("--config", type=str, default="input/config.yaml", help="Path to the configuration file")
    args.add_argument("--path", type=str, default="input/raw", help="Path to the raw data directory")
    args.add_argument("--processed_demand_file", type=str, default="input/demand.parquet", help="Output .parquet file for demand")
    args.add_argument("--processed_weather_file", type=str, default="input/weather.parquet", help="Output .parquet file for weather")
    args.add_argument("--processed_weather_fcst_file", type=str, default="input/weather_fcst.parquet", help="Output .parquet file for weather forecasts")
    args.add_argument("--processed_sites_file", default="input/sites.parquet", help="Output .parquet file for sites with licence areas")

        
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

    weather_fcst = transform_weather_fcst(base_path / "open-meteo.csv")

    if os.path.exists(args.processed_weather_fcst_file):
        print(f"Warning: {args.processed_weather_fcst_file} already exists and will be overwritten.")
    weather_fcst.to_parquet(args.processed_weather_fcst_file)

    # Transform the sites data and add licence areas
    sites_file = base_path / "ornaq-data-centres-gb.xlsx"
    areas_json = base_path / "geo" / "gb-dno-licence-areas-20240503.geojson"
    areas = get_ukpn_areas(areas_json)
    sites = add_licence_areas(pd.read_excel(sites_file), areas)
        
    if os.path.exists(args.processed_sites_file):
        print(f"Warning: {args.processed_sites_file} already exists and will be overwritten.")
    sites.to_parquet(args.processed_sites_file)
