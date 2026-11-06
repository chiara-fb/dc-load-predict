# TODO

### training
- [x] `forecast.trainer.Trainer.train`: add DC metadata (Voltage, Type) to the embeddings
- [x] `forecast.trainer.main`: Setup repository on Myriad cluster and remove these lines
- [x] `notebooks.data_analysis`: make predictive pipeline for Chronos, EncDec and panel regression comparable
- [ ] : add the option of scaling data by 

### describing
- [x] `describe.seasonal_components.compute_trend`: experiment with different rolling length and one subplot per hue category
- [ ] `describe.seasonal_components.compute_seasonal_coefficients`: simplify this plot and make it human-readable
- [ ] `describe.interactive_explorer`: add predictions along actual values

### evaluating
- [ ] check whether length of units history plays any role in embeddings
- [ ] get weather forecasts instead of actual weather data
