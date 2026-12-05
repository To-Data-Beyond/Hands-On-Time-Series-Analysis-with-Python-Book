# Chapter 12, exercise 2

**Task.** C-MAPSS has a second dataset with one operating condition, FD003, whose engines can fail in two ways: the
compressor fault of FD001 or a fan fault. Apply the LightGBM RUL model trained on FD001 to the last window of each FD003
test engine. How does it compare with a model trained on the FD003 training engines, and with one trained on both?

**Answer.** Run `python solution.py` in this folder (the data comes from `python get_data.py cmapss` in `data/`, as in
the chapter). It uses the chapter's 15 sensors, 30-cycle windows, 90 features, RUL capped at 125 and LightGBM settings.
The recorded run is at the end of `outputs/ch12-2.txt`.

| Trained on | Tested on | RMSE (cycles) | PHM08 score | Mean error |
|---|---|---|---|---|
| FD001 | FD001 | 13.1 | 243 | +1.3 |
| FD001 | FD003 | 18.5 | 757 | +6.8 |
| FD003 | FD003 | 13.4 | 276 | +0.2 |
| FD001 + FD003 | FD003 | 13.6 | 280 | +0.6 |

**The FD001 model is much worse on FD003.** Its RMSE goes from 13.1 cycles on its own test engines to 18.5, and its
score triples, from 243 to 757. Its mean error is +6.8 cycles: on average, it predicts too many cycles left, which is the
dangerous direction (late alarms). This fits what the model learned: it only saw engines whose compressor wears out, so
an engine with a fan fault probably doesn't look worn to it in the sensors it relies on.

**Trained on FD003 engines, the model is as good as on FD001** (13.4). Training on both datasets gives almost the same
result on FD003 (13.6), so adding the FD001 engines doesn't hurt: one model can cover both fault modes, as long as it
has seen both.

**What to take from it.** A model only knows the failures it has seen. When a fleet gets a new fault mode, a new
operating condition or a new engine type, check the model on the new engines before trusting its alarms, and collect
run-to-failure data for them. Watch the mean error, not only the RMSE: a model that is late on average is the expensive
kind of wrong.
