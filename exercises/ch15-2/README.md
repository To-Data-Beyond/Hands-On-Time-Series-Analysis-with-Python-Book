# Chapter 15, exercise 2

**Task.** The solar power that is used on roofs lowers the load at noon, and our load model only knows the radiation.
Add the solar generation as a feature of the load model: the measured solar generation for the training hours, and our
LightGBM solar forecast (share of the capacity with the 28-day correction) for the hours we forecast. Does it improve the
load MAE on the validation year?

**Answer.** Run `python solution.py` in this folder (the recorded run is at the end of `outputs/ch15-2.txt`). It uses
`ch15/energy.py`, computes the chapter's day-ahead solar forecasts for every day of 2024, then trains the chapter's load
model three times on the validation year (February to December 2024), retrained on the first day of each month. For the
hours after the cutoff (the last known hour starts at 08:00 UTC), the load model gets the day-ahead solar forecast, which was made the day before and so
exists at the cutoff.

| Load model on the validation year | MAE | Bias | MAE, summer 10:00-15:59 German time |
|---|---|---|---|
| The chapter's model | 1,378 MW | +92 MW | 1,544 MW |
| + the solar generation | 1,363 MW | +42 MW | 1,474 MW |
| The solar generation instead of the radiation | 1,368 MW | +40 MW | 1,468 MW |

- **Yes, a little: 15 MW over the year, and 70 MW in the summer middays,** where the solar power used on roofs lowers
  the load. The bias is halved too. The solar forecast is off by 909 MW on these hours, and still it helps.
- The solar generation can replace the radiation: both models are within 6 MW of each other. The solar forecast already
  contains the radiation, turned into MW of panels.
- One forecast can feed another: here the solar model's output became an input of the load model. The training hours
  use the measured solar generation, and the forecast hours the solar forecast, the same split as for the weather.
