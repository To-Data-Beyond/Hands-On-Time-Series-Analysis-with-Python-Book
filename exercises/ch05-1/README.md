# Chapter 5, exercise 1

**Task.** Fit a seasonal ARIMA model to the monthly US natural gas consumption from Chapters 3 and 4 with
StatsForecast's AutoARIMA, and backtest it the same way as in the Chapter 4 exercise (h=12, step 12, 5 windows). Does
it beat the seasonal naive forecast, whose MASE was 0.90?

**Answer.** Run `python solution.py` in this folder (the recorded run is at the end of `outputs/ch05-1.txt`).

- **Overall, yes, but only just.** AutoARIMA has an MAE of 97.9 billion cubic feet and a MASE of 0.857, against 102.2 and
  0.895 for the seasonal naive forecast: about 4% better.
- **Year by year, it's a draw.** AutoARIMA is clearly better in 2022 and 2023 (117 vs 144, and 89 vs 118), but the
  seasonal naive forecast is better in 2021, 2024 and 2025. The average win comes from the two years when the seasonal
  naive forecast missed most.
- **The lesson:** gas consumption depends mostly on the weather of each winter, which neither model knows. A model that
  only learns from the past of the series can't do much better than "the same month last year". To beat it clearly, we
  need the weather as an input, as the ARMAX model in this chapter did for electricity.
