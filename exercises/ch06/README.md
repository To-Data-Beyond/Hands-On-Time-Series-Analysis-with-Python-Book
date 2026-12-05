# Chapter 6 exercise

**Task.** In the case study, the model is trained on all the hours before each test week. Repeat the test with
`TimeSeriesSplit(n_splits=8, test_size=24 * 7, max_train_size=...)` for training windows of 4, 8, 26 and 52 weeks. Which
window gives the lowest MAE? Then add the `holiday` column of the data file as a feature. Does it help?

**Answer.** Run `python solution.py` in this folder (the recorded run is at the end of `outputs/ch06.txt`).

| Training window | MAE (bikes per hour) |
|---|---|
| all past hours | 53.2 |
| last 4 weeks | **51.4** |
| last 8 weeks | 53.9 |
| last 26 weeks | 62.2 |
| last 52 weeks | 55.6 |

- **The 4-week window is the best, but only a little.** The results don't move in one direction: 26 weeks is the worst,
  while 52 weeks and all the past hours are in between. With 26 weeks, the model is trained on May to October 2012
  for most test weeks, so it likely learns the summer and is tested in November and December. The 52-week and full windows
  include the previous winter. The 4-week window is close to the season of the test weeks.
- **The holiday column barely helps** (53.1 against 53.2). The `workingday` column is already 0 on holidays, so the
  model already gives holidays the weekend profile; the extra column can only move every hour of a holiday by the same
  amount. The test weeks have only 72 holiday hours (three days), and Christmas Day was much quieter than a Sunday,
  which one column learned from a few holidays can't capture. Tree models (Chapter 7) can learn such combinations.
