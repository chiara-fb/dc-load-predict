# Data centres demand analysis

Analyzing hourly consumption of data centres in the UK.

## Project structure

```
dc-load-predict/
├── clustering/
│   ├──cluster_utils.py               # shared helpers (data loading, config) for the scripts below
│   ├──grid_impact.py                 # key metrics on how DC impacted the electricity grid (peakiness, correlation with load, forecastability)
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

## Raw data sources

[UKPN Data Centre Demand Profiles](https://ukpowernetworks.opendatasoft.com/explore/assets/ukpn-data-centre-demand-profiles/export/)
[NESO Historic Demand Data](https://www.neso.energy/data-portal/historic-demand-data)

<!--[Idaho](https://nrds.inl.gov/dataset/c3_datacenter_hourly_power_usage/resource/71f8692c-5290-47ea-b0b0-37595d662d00) -->
<!-- [NLR](https://data.nlr.gov/submissions/312) -->
