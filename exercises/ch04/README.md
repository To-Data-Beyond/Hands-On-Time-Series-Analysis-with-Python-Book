# Chapter 4 exercise

**Task.** Backtest the baselines on the monthly US natural gas consumption from Chapter 3
(`data/natural_gas_consumption_monthly.csv`): a horizon of 12 months, a new forecast every 12 months, and 5 windows.
Which baseline wins? Compute its MASE with a season of 12 months. Is it close to 1, and why?

**Answer.** Run `python solution.py` in this folder (the recorded run is at the end of `outputs/ch04.txt`).

- The windows forecast the years 2021 to 2025, with cutoffs in December 2020, 2021, 2022, 2023 and 2024.
- **The seasonal naive forecast wins clearly**: an MAE of 102 billion cubic feet a month, against 568 to 621 for the
  mean, naive and drift forecasts. Gas consumption has a strong yearly season (heating in winter), and only the
  seasonal naive forecast knows about it.
- **Its MASE is 0.90**, close to 1. That is no accident: with a season of 12 and a horizon of 12 months, the seasonal
  naive forecast is exactly "the same month last year", which is also how the MASE scale is computed on the training
  data. So its MASE compares how well "same month last year" worked in 2021-2025 with how well it worked in
  2000-2020. A value a little below 1 means it worked slightly better in the recent years. The other baselines have a
  MASE near 5: five times worse than the seasonal naive forecast.
