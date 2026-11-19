# Data centres demand analysis

Analyzing hourly consumption of data centres in the UK.

## Project structure

```
dc-load-predict/
├── shared/
│   ├── select.py                     # data loading and unit selection (run it to print the selected units)
│   ├── plot.py                       # group palette, legends and heatmap side bars
│   ├── data.py                       # feature table, train/val split, subsequence index maps, Dataset classes
│   └── train.py                      # config formatting, MAE loss plots, colour helpers
├── describe/
│   ├── statistical_analysis.py       # statistics on hourly DC usage (overview, distribution, correlation, partial autocorrelation)
│   ├── seasonal_components.py        # fleet trend over time, trend and seasonal coefficients per unit, fleet-wide calendar
│   └── grid_impact.py                # how DCs impact the electricity grid (peakiness, correlation with system load, forecastability)
├── forecast/
│   ├── model/
│   │   ├── encoder_decoder.py        # base GRU encoder/decoder
│   │   ├── embed_encoder_decoder.py  # adds unit embeddings after the encoder
│   │   └── encoder_embed_decoder.py  # adds unit embeddings after the decoder
│   ├── time_series_clustering.py     # cluster units on 1y of hourly data (DTW k-medoids, dilated-RNN autoencoder), best no. of clusters by silhouette score
│   ├── trainer.py                    # training loop, logging, early stopping
│   └── optimize_hyperparameters.py   # optuna hyperparameter search entry point
├── evaluate/
│   ├── run_comparison.py             # compare day-ahead forecasts of persistence, panel regression, encoder-decoder and Chronos-2
│   └── interactive_explorer.py       # Dash app to browse the utilisation of each unit and group, optionally with forecasts (--errors)
├── input/
│   ├── raw/                          # raw data (untracked)
│   ├── config.yaml
│   ├── transform_raw_data.py         # turn the raw demand and weather data into .parquet
│   ├── demand.parquet                # (untracked)
│   └── weather.parquet               # (untracked)
├── output/                           # logs, plots, csv, model weights (untracked)
├── runs/                             # TensorBoard logs (untracked)
├── notebooks/
│   ├── data_analysis.ipynb           # exploratory data analysis
│   ├── forecast_analysis.ipynb       # exploratory analysis of encdec forecasts and clusters
│   └── peak_analysis.ipynb           # exploratory analysis of peaks and their forecasts 
├── pyproject.toml                    # makes shared/, forecast/ and evaluate/ installable packages
├── requirements.txt
├── TODO.md
└── README.md
```

## Setup

```
pip install -r requirements.txt
pip install -e .
```

The editable install (`-e`) makes `shared`, `forecast` and `evaluate` importable from every script, so they can be run from the repo root, e.g. `python describe/grid_impact.py`.

## Usage

```
python evaluate/run_comparison.py --verbose
python evaluate/interactive_explorer.py --errors output/forecasts/<run_folder>
```

`run_comparison.py` writes `errors_<model>.csv` and `summary_<model>.csv` (long format: `item_id, step, metric, value`) to a run folder under `output/forecasts/`.

## Raw data sources

- [UKPN Data Centre Demand Profiles](https://ukpowernetworks.opendatasoft.com/explore/assets/ukpn-data-centre-demand-profiles/export/)
- [NESO Historic Demand Data](https://www.neso.energy/data-portal/historic-demand-data)
- Deprecated: [Meteostat London Weather Centre](https://meteostat.net) at weather station 03779.
- [Open Meteo Historical forecasts](https://open-meteo.com) at latitude=51.5167, longitude=-0.1167