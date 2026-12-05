# Chapter 7, exercise 1

**Task.** Add the product categories (`first_category_id`, `second_category_id`) and the store's city (`city_id`) to the
global FreshRetailNet model as static features. Does the WAPE improve? Then try the direct strategy with `max_horizon=7`.

**Answer.** Run `python solution.py` in this folder (the recorded run is at the end of `outputs/ch07-1.txt`).

| Model | WAPE |
|---|---|
| chapter model (no static features) | 34.27% |
| + city and product categories | **33.90%** |
| + categories, direct strategy (7 models) | 35.41% |

- **The static features help a little** (34.27% -> 33.90%). The model can now learn that some categories or cities sell
  differently, which the lags of one series alone don't show. The ids are passed as plain numbers here; LightGBM can also
  treat them as categories (the `categorical_feature` option), which is worth trying when there are many categories.
- **The direct strategy is worse here** (35.41%) and about six times slower. A likely reason: with only 90 days per series, each of the 7
  direct models learns from the same rows but with less recent lags for the later days, while the recursive model keeps
  using the sales of the day before. As on the electricity load, test both on your own data.
- The static feature names go in `static_features=` in `.fit()`, and `X_df` in `.predict()` then holds only the dynamic
  exogenous variables: MLForecast takes the static values from the training data.
