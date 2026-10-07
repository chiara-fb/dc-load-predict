# Data centres demand analysis

Analyzing hourly consumption of data centres in the UK.

## Project structure

```
dc-load-predict/
├── clustering/
│   ├──cluster_utils.py               # shared helpers (data loading, config) for the scripts below
│   ├──statistical_analysis.py        # produce figures and csv statistics of the hourly utilisation of units
│   └──time_series_clustering.py      # cluster units on 1y of hourly data (DTW k-medoids, dilated-RNN autoencoder), best no. of clusters by silhouette score
├── data/                             # data, config (untracked)
├── output/                           # logs, plots, csv (untracked)
├── notebooks/
│   └── data_analysis.ipynb           # exploratory analysis of demand data
├── src/
│   ├── model/
│   │   ├── encoder_decoder.py        # base GRU encoder/decoder
│   │   ├── embed_encoder_decoder.py  # adds unit embeddings after the encoder
│   │   └── encoder_embed_decoder.py  # adds unit embeddings after the decoder
│   ├── utils/
│   │   ├── data_utils.py             # config loading, train/val/test split, Dataset classes
│   │   └── train_utils.py            # config/metrics formatting, plotting helpers, synthetic demand
│   ├── train.py                      # training loop, logging, early stopping
│   └── optimize_hyperparameters.py   # optuna hyperparameter search entry point
├── requirements.txt
└── README.md
```


## Sample selection

All scripts in `clustering/` read the data centres to analyse from `data/config.yaml`, through `cluster_utils.load_hourly`:

- without a `selection` block, or with `method: units`, they use the `units` list of the config;
- with `method: auto`, `cluster_utils.select_units` picks them from the half-hourly data, dropping units with a too short history, that are almost always off, or that are often above their capacity.

```yaml
selection:
  method: auto              # "auto" = select_units with the thresholds below, "units" = use `units`
  min_history_days: 365     # minimum days between first and last reading
  off_threshold: 0.01       # a half-hour below this utilisation counts as "off"
  max_off_share: 0.5        # drop units off in more than this share of their half-hours
  over_threshold: 1.0       # a half-hour above this utilisation counts as a data error
  max_over_share: 0.01      # drop units above over_threshold in more than this share of their half-hours
```

Thresholds left out take the defaults above (`cluster_utils.SELECTION_DEFAULTS`).

## Raw data sources

[UKPN Data Centre Demand Profiles](https://ukpowernetworks.opendatasoft.com/explore/assets/ukpn-data-centre-demand-profiles/export/)
[NESO Historic Demand Data](https://www.neso.energy/data-portal/historic-demand-data)

<!--[Idaho](https://nrds.inl.gov/dataset/c3_datacenter_hourly_power_usage/resource/71f8692c-5290-47ea-b0b0-37595d662d00) -->
<!-- [NLR](https://data.nlr.gov/submissions/312) -->
