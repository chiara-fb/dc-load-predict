# TODO

## Scripts

### utils/
- [x] `select.py` — data loading and unit selection
- [x] `plot.py` — group palette, legends and heatmap side bars
- [x] `data.py` — feature processing, train/val/test split, Dataset classes
  - `TensorDataset.__init__` uses `self.df_processed`, which does not exist (should be `self.df`)
  - drop the `timestamp` column before `torch.tensor`, otherwise `item_id`/`target` are shifted by one column
- [ ] `train.py` — config formatting, MAE loss plots, colour helpers

### describe/
- [x] `statistical_analysis.py` — overview, distribution, correlation, partial autocorrelation
- [ ] `temporal_components.py` — fleet trend, STL seasonal strength, fleet-wide calendar
- [ ] `grid_impact.py` — peakiness, correlation with system load, forecastability
- [x] `interactive_explorer.py` — Dash app per unit and group
  - `load_weather` is not defined since `utils/weather.py` was removed; read `input/weather.parquet` instead

### cluster/
- [ ] `time_series_clustering.py` — DTW k-medoids and dilated-RNN autoencoder clustering
- [x] `trainer.py` — training loop, logging, early stopping
- [ ] `optimize_hyperparameters.py` — optuna hyperparameter search
  - `runs_root` is not defined (line 78)
  - `TensorDataset` is not imported (lines 95-96)
- [x] `model/encoder_decoder.py` — base GRU encoder/decoder
- [ ] `model/embed_encoder_decoder.py` — unit embeddings after the encoder
- [ ] `model/encoder_embed_decoder.py` — unit embeddings after the decoder

### input/
- [x] `transform_raw_data.py` — NESO demand and Meteostat weather to parquet
- [x] `config.yaml`
  - add `time_features` and `regressors`, used by `process_data` and `load_datasets`
  - derive `num_regressors` and `enc_size` from the data instead of setting them by hand

### notebooks/
- [ ] `data_analysis.ipynb` — exploratory analysis and fixed-effects regression
  - replace the hard-coded `UK_HOLIDAYS` list with the `holidays` package
