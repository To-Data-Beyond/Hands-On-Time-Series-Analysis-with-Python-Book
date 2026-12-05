# Chapter 3 exercise

**Task.** Is the daily electricity load of Finland stationary? Run the ADF and KPSS tests on the daily load from
Section 1.2, then on its weekly difference (`.diff(7)`), and explain the results with the table in Section 2.4. Then
plot the ACF of the daily load for 60 lags. Which lags stand out, and why?

**Answer.** Run `python solution.py` in this folder; it prints the numbers below and saves `acf.png` (the recorded run
is in `outputs/ch03.txt`).

- **Daily load:** ADF p-value 0.033 (below 0.05, so no unit root) and KPSS p-value 0.10 (above 0.05, so no evidence
  against stationarity). This is the first case of the table: the tests call the series stationary. That may
  surprise you, because the load has a strong yearly season. The two tests look for a unit root or a trend, not for a
  season: a series that goes up every winter and comes back down every summer keeps returning to the same average,
  so it passes. "Stationary" by these tests doesn't mean "has no pattern".
- **Weekly difference:** ADF p-value close to 0 and KPSS 0.10: both say stationary, more clearly than for the daily
  load.
- **ACF:** the autocorrelation is very high at lag 1 (0.96) and falls slowly (0.69 at lag 30, 0.37 at lag 60), because
  the weather and the season change slowly: a cold day is followed by another cold day. On top of that slow decay,
  lag 7 (0.88) is a little higher than lags 6 (0.87) and 8 (0.85), and lag 14 shows the same bump: this is the weekly
  season, the same day of the week a week earlier.
