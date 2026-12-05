# Chapter 12, exercise 1

**Task.** Toto was built for server and sensor metrics. Use it on the machine temperature: forecast each day (288
readings) from the 2,048 readings before it, compute the same score as for the taxi data, and check the alerts against
the four NAB windows with thresholds 1, 2 and 3. How does it compare with the robust z-score?

**Answer.** Run `python solution.py` in this folder (it downloads Toto 2.0 22m the first time, as in the chapter). The
recorded run is at the end of `outputs/ch12-1.txt`. The first 2,048 readings (about a week) are only history, so scoring
starts on 9 December 2013 at 23:55; the robust z-score is checked on the same period.

| Detector | Alerts | False alarms | Windows found |
|---|---|---|---|
| Toto score > 1 | 22 | 20 | 2/4 (15 Dec, 27 Jan) |
| Toto score > 2 | 2 | 2 | 0/4 |
| Toto score > 3 | 0 | 0 | 0/4 |
| Robust \|z\| > 3 | 41 | 37 | 3/4 (15 Dec, 27 Jan, 9 Feb) |
| Robust \|z\| > 4 | 24 | 22 | 2/4 (15 Dec, 9 Feb) |

**Toto is weaker here than on the taxi data.** Its intervals are well calibrated (77.5% of the readings fall inside the
80% interval), but even with a score above 1 it finds only two windows, and it misses the failure in February. With a
score above 2, it finds nothing. The robust z-score with a threshold of 3 finds three windows, with more alerts.

**Why the difference with the taxi data.** The taxi series has a strong, regular weekly cycle, so a normal day is easy
to forecast and an unusual day stands far outside a narrow interval. The machine temperature has no such cycle, and its
history is full of drops that the labels call normal. A forecaster that has seen many drops in the last week gives wide
intervals, probably wide enough to hold the next drop too. A good forecast makes a good detector only when normal
behavior is predictable.

**What to take from it.** No detector wins on every series, which is why we compared each new method with a simple
one in the chapter. For a new sensor, try a robust z-score and a forecast-based score side by side on the known
incidents before choosing.
