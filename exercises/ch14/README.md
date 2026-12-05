# Chapter 14 exercise

**Task.** The daily job only stores one number per hour, but Chapter 7 showed that a range is more useful. Add an 80%
interval to the daily job with conformal prediction: the width of the interval of each hour of the day comes from the
errors of the last 28 days of stored forecasts, which the job can read from its own forecast store. Store the interval,
and measure its coverage over 2025 with the backfill.

**Answer.** `solution.py` has the function the job needs, `conformal_interval()`. At the cutoff, it takes the absolute
errors of the stored forecasts of the last 28 days (only hours whose actual load is known by then), and uses their 80%
quantile as the half-width of the interval: forecast ± width. In `daily_job.py`, call it in `run()` before `store()`,
and add two columns, `low_mw` and `high_mw`, to the `forecasts` table. The script replays it on the chapter's backfill
(run `python daily_job.py 2025-01-01 2025-12-31` in `ch14/` first), from February, when 28 days of errors exist. The
recorded run is at the end of `outputs/ch14.txt`:

| Width | Coverage (target 80%) | Average width |
|---|---|---|
| One for each hour of the day (28 errors each) | 78.1% | 879 MW |
| One for all hours (672 errors) | 79.9% | 930 MW |

Coverage by month, width per hour of the day: Feb 82%, Mar 72%, Apr 74%, May 93%, Jun 76%, Jul 84%, Aug 69%, Sep 69%,
Oct 78%, Nov 80%, Dec 81%.

**Over the year, both intervals are close to 80%**, as conformal prediction promises when the errors of the recent past
look like the errors to come. The width per hour of the day is a little narrower (879 MW against 930 MW), because the
night hours are easier to forecast than the morning ramp, but with only 28 errors per hour, its 80% quantile is noisy,
and it covers 78.1% instead of 80%. One width for all hours uses 672 errors and lands on 79.9%.

**Month by month, the coverage moves a lot**, from 69% in August and September to 93% in May. The interval follows the
errors of the last 28 days, so it is too narrow when the errors grow (a calm month followed by a harder one) and too
wide when they shrink. This is the price of a window: a longer one is more stable but slower to react.

**What to take from it.** Storing the forecasts gives the job everything it needs for intervals: the past errors are in
its own database. Monitor the coverage like the MAE, month by month, not only over the year.
