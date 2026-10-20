# Data centres demand analysis

Analyzing hourly consumption of data centres in the UK.

## Project structure

```
dc-load-predict/
├── utils/
│   ├── select.py                     # data loading and unit selection (run it to print the selected units)
│   ├── weather.py                    # daily Meteostat weather, cleaned and indexed by UK local date
│   ├── plot.py                       # group palette, legends and heatmap side bars
│   ├── data.py                       # train/val/test split, subsequence index maps, Dataset classes
│   └── train.py                      # config formatting, MAE loss plots, colour helpers
├── describe/
│   ├── statistical_analysis.py       # statistics on hourly DC usage (overview, distribution, correlation, partial autocorrelation)
│   ├── temporal_components.py        # fleet trend over time, STL seasonal strength (daily/weekly/monthly), fleet-wide calendar
│   ├── grid_impact.py                # how DCs impact the electricity grid (peakiness, correlation with system load, forecastability)
│   └── interactive_explorer.py       # Dash app to browse the utilisation of each unit and group
├── cluster/
│   ├── model/
│   │   ├── encoder_decoder.py        # base GRU encoder/decoder
│   │   ├── embed_encoder_decoder.py  # adds unit embeddings after the encoder
│   │   └── encoder_embed_decoder.py  # adds unit embeddings after the decoder
│   ├── time_series_clustering.py     # cluster units on 1y of hourly data (DTW k-medoids, dilated-RNN autoencoder), best no. of clusters by silhouette score
│   ├── trainer.py                    # training loop, logging, early stopping
│   └── optimize_hyperparameters.py   # optuna hyperparameter search entry point
├── input/                            # data, config (untracked)
├── output/                           # logs, plots, csv (untracked)
├── notebooks/
│   └── data_analysis.ipynb           # exploratory analysis of demand data
├── pyproject.toml                    # makes utils/ and cluster/ installable packages
├── requirements.txt
└── README.md
```

## Setup

```
pip install -r requirements.txt
pip install -e .
```

The editable install (`-e`) makes `utils` and `cluster` importable from every script, so they can be run from the repo root, e.g. `python describe/grid_impact.py`.

## Raw data sources

- [UKPN Data Centre Demand Profiles](https://ukpowernetworks.opendatasoft.com/explore/assets/ukpn-data-centre-demand-profiles/export/)
- [NESO Historic Demand Data](https://www.neso.energy/data-portal/historic-demand-data)
- [Meteostat London Weather Centre](https://meteostat.net/en/station/03779?t=2023-01-01/2025-12-31)

<!--[Idaho](https://nrds.inl.gov/dataset/c3_datacenter_hourly_power_usage/resource/71f8692c-5290-47ea-b0b0-37595d662d00) -->
<!-- [NLR](https://data.nlr.gov/submissions/312) -->
