# Chapter 9, exercise 2

**Task.** Train N-BEATSx with the same inputs as N-HiTS, and N-HiTS with 5 seeds whose forecasts you average, as we did
for our own networks. Is N-BEATSx better than N-HiTS? How much does averaging 5 seeds help N-HiTS, and does it close the
gap to our own daily networks?

**Answer.** Run `python solution.py` in this folder (the recorded run is at the end of `outputs/ch09-2.txt`). All six
models go into one `NeuralForecast` object, each with its own `alias` and `random_seed`, so one `cross_validation()` call
trains and backtests them all (172 seconds on our laptop CPU).

| Model (temperature + calendar) | Test MAE (MW) |
|---|---|
| N-BEATSx, seed 0 | 322.2 |
| N-HiTS, seed 0 (the chapter) | 315.9 |
| N-HiTS, seeds 1 to 4 | 317.9, 338.5, 327.8, 326.3 |
| N-HiTS, average of 5 seeds | 315.5 |
| LightGBM (Chapter 7) | 315.2 |
| LSTM, daily steps (Chapter 8, average of 5) | 288.2 |
| Transformer, daily tokens (Chapter 9, average of 5) | 287.0 |

- **N-BEATSx (322.2 MW) is close to N-HiTS (315.9 MW)**, a difference smaller than the spread between N-HiTS seeds. On
  a one-week window, N-HiTS's pooling doesn't buy much accuracy; it is mostly faster.
- **The chapter's seed 0 was the luckiest of the five.** The other seeds give 317.9 to 338.5 MW, so a fair single-run
  number for N-HiTS is about 325 MW. Averaging the 5 seeds gives 315.5 MW: better than a typical single seed, and level
  with LightGBM.
- **Averaging doesn't close the gap to the daily networks** (287-288 MW). So the gap comes from the second reason given in
  the chapter: our own networks were built for this series (we chose their inputs and read the week in days), while
  N-HiTS ran with its default settings. To go further with N-HiTS, tune its settings (input size, pooling, learning
  rate) on a validation period, for example with NeuralForecast's `AutoNHITS`, which searches them for you.
