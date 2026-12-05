# Chapter 10, exercise 2

**Task.** We fine-tuned Chronos-2 for 100 steps. Fine-tune it for 300 steps with the same settings and run the 56-day
backtest again. Does the MAE improve? What about the coverage of the 80% interval? How would you choose the number of
steps without looking at the test days?

**Answer.** Run `python solution.py` in this folder (it takes about 35 minutes on a laptop's CPU). The recorded run is
at the end of `outputs/ch10-2.txt`.

**More steps made it worse.** On the 56 test days, with the temperature and the calendar:

| Chronos-2 | MAE (MW) | 80% interval covers | Fine-tuning time |
|---|---|---|---|
| Zero-shot (chapter) | 312.1 | 71.9% | none |
| Fine-tuned, 100 steps (chapter) | 309.1 | 79.6% | under 5 minutes |
| Fine-tuned, 300 steps (exercise) | 321.1 | 76.5% | about 13 minutes |

With 300 steps, the MAE is worse than the zero-shot model, and the coverage falls back. We fine-tune on a single series,
so the model starts to fit the details of the training years instead of what carries over to new days: it overfits,
as our networks did in Part IV.

**Choosing the number of steps.** Use a validation period before the test days, as with early stopping in Chapter 8.
The script fine-tunes on the load up to 8 October 2025 only, and scores the zero-shot model, 100 steps and 300 steps on
the 28 days from 9 October to 5 November 2025 (the calibration days of Chapter 7):

| Chronos-2, validation days | MAE (MW) | 80% interval covers |
|---|---|---|
| Zero-shot | 263.6 | 77.1% |
| Fine-tuned, 100 steps | 263.7 | 81.5% |
| Fine-tuned, 300 steps | 267.0 | 80.4% |

The validation days reject 300 steps, as the test days did. They also show that 100 steps don't improve the MAE: the
gain of fine-tuning here is the coverage of the intervals, not the accuracy of the median. So on this series, we would
fine-tune for about 100 steps if we need good ranges, and use the zero-shot model if we only need the median forecast.
