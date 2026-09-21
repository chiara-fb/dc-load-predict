# Data centres demand analysis

Analyzing hourly consumption of data centres in the UK.

## Project structure

```
data-centre-load/
├── data/
│   ├── config.yaml                   # model/training config for the full dataset
│   ├── test_config.yaml              # tiny config for the synthetic smoke test
│   └── *.csv, *.parquet              # raw data files (not tracked)
├── output/                           # run artifacts: TensorBoard logs, plots (not tracked)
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
│   ├── train.py                      # Trainer: training loop, logging, early stopping; main() is a synthetic-data smoke test
│   └── optimize_hyperparameters.py   # Optuna hyperparameter search entry point
├── analyze_time_series.py            # statistical analysis of the demand time series
├── analyze_utilisation.py            # utilisation analysis of cfg.units: 11 figures + unit_summary.csv
├── requirements.txt
└── README.md
```

## Running scripts

Modules under `src/` import each other with flat paths (e.g. `from model...`, `from utils...`), so `src/` itself must be on `sys.path`. Run scripts directly from the repo root — Python automatically adds a script's own directory to `sys.path`, so no extra setup (`PYTHONPATH`, `-m`, editable installs) is needed:

```
python src/optimize_hyperparameters.py --n-trials 20
python src/train.py
```

The utilisation analysis writes its figures and CSVs to `output/utilisation_analysis/`. Use `--only` to run some steps (e.g. `--only overview autocorrelation`; the slow `seasonal_strength` step takes about 3 minutes) and `--embeddings output/hyperparameter_search/embeddings.pkl` to compare the learned unit embeddings with the behavioural clusters:

```
python analyze_utilisation.py
```

Data paths (e.g. `data/...`) are resolved relative to the current working directory, so run these from the repo root, not from inside `src/`.

## Raw data sources

[UKPN Data Centre Demand Profiles](https://ukpowernetworks.opendatasoft.com/explore/assets/ukpn-data-centre-demand-profiles/export/)
<!--[Idaho](https://nrds.inl.gov/dataset/c3_datacenter_hourly_power_usage/resource/71f8692c-5290-47ea-b0b0-37595d662d00) -->
<!-- [NLR](https://data.nlr.gov/submissions/312) -->
