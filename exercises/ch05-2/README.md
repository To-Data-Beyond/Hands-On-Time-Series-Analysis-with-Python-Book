# Chapter 5, exercise 2

**Task.** Forecast all eight US retail categories of `data/retail_sales_monthly.csv` at once with StatsForecast: AutoETS,
AutoTheta, AutoARIMA and SeasonalNaive, with a backtest of 3 windows of 12 months (forecasts for 2023, 2024 and 2025).
Which model has the lowest average MASE (season 12)? Is it the best model for every category?

**Answer.** Run `python solution.py` in this folder (the recorded run is at the end of `outputs/ch05-2.txt`). The `if
__name__ == '__main__':` line is needed because `n_jobs=-1` starts worker processes that import the script again.

- **AutoETS has the lowest average MASE (1.07)**, ahead of AutoARIMA (1.14), the seasonal naive forecast (1.31) and AutoTheta
  (1.47). All four are above 1 on average: forecasting a whole year ahead
  in 2023-2025 was harder than forecasting one season ahead was in the training data.
- **It is not the best for every category.** Each of the four models wins somewhere: AutoETS for clothing and health and
  personal care, AutoTheta for food and beverage stores and gasoline stations, AutoARIMA for motor vehicles and online
  retail, and the seasonal naive forecast for building materials and general merchandise.
- **Theta is the worst on average here, but the best on FreshRetailNet in the chapter.** Model rankings depend on the data:
  long, smooth monthly series with trends are a different problem from short, noisy daily sales. This is why you backtest on
  your own data rather than pick the model that won somewhere else.
