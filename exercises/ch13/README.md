# Chapter 13 exercise

**Task.** Products have a hierarchy too. Build the product hierarchy of FreshRetailNet, adding up the sales of all stores:
the total, the 7 management groups, the first, second and third categories. Forecast it with AutoETS, reconcile with
bottom-up, top-down and the three MinT variants, and compare the WAPE at each level, as in the chapter. Does MinT shrink
still win?

**Answer.** Run `python solution.py` in this folder (the data comes from `python get_data.py freshretailnet` in `data/`,
as in the chapter). The recorded run is at the end of `outputs/ch13.txt`. The hierarchy has 357 series: 1 total,
7 groups, 32 first, 84 second and 233 third categories. WAPE (%) on the test week:

| Level | Base | Bottom-up | Top-down | MinT ols | MinT wls | MinT shrink |
|---|---|---|---|---|---|---|
| Total | 6.38 | 4.27 | 6.38 | 5.64 | **3.88** | 4.58 |
| Groups | 5.94 | **5.74** | 7.62 | 7.98 | 5.76 | 6.02 |
| First categories | 7.29 | **7.20** | 9.29 | 9.88 | 7.50 | 7.54 |
| Second categories | **9.01** | 9.18 | 10.77 | 12.27 | 9.38 | 9.14 |
| Third categories | 13.11 | 13.11 | 14.05 | 17.00 | 13.92 | **12.77** |

**No, MinT shrink doesn't win at every level here.** It is the best at the bottom (12.77% against 13.11% for the base
forecasts), but MinT wls is the best for the total (3.88%), and bottom-up for the groups and the first categories. At the
second categories, no reconciliation beats the base forecasts, though MinT shrink comes close (9.14% against 9.01%).

As in the chapter, every reconciled forecast of the total except top-down beats the base forecast (6.38%), and top-down
and MinT ols are the worst at the lower levels. MinT shrink has to estimate the covariance of 357 series from 90 days of
in-sample errors, and with only one test week, differences of a few tenths of a percent between the good methods are
within what another week could change.

**What to take from it.** No reconciliation method is the best everywhere. Bottom-up, MinT wls and MinT shrink are all
safe choices, and all beat the base forecasts for the total; top-down and MinT ols are not. Choose with a backtest over
several weeks, and score the levels that the teams actually plan with.
