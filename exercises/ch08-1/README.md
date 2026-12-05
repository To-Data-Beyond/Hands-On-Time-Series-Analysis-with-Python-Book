# Chapter 8, exercise 1

**Task.** Try two changes to the MLP forecaster, one at a time, each with 5 seeds and the average of their forecasts:
(1) train with `nn.MSELoss()` instead of `nn.L1Loss()`; (2) give the network two weeks of history (336 hours) instead of
one. Does each change help, and how sure can you be with five seeds and 56 test days?

**Answer.** Run `python solution.py` in this folder (the recorded run is at the end of `outputs/ch08-1.txt`).

| Model | MAE of each seed (MW) | MAE of the average (MW) |
|---|---|---|
| chapter model (L1 loss, 168 hours) | 317.6, 331.3, 308.5, 309.8, 309.6 | 310.0 |
| (1) MSE loss | 311.3, 308.2, 317.4, 309.7, 312.3 | 306.3 |
| (2) two weeks of history (336 hours) | 313.0, 313.6, 309.2, 304.5, 316.5 | **303.9** |

- **Both changes lower the error of the average a little**: 3.7 MW with the MSE loss and 6.1 MW with two weeks of history.
- **The MSE loss** is a surprise at first: we judge the forecast by the MAE, so the L1 loss looks like the right choice.
  But the MSE gives larger gradients for large errors, and the five MSE networks are closer to each other (308.2 to
  317.4 MW, against 308.5 to 331.3 MW). A loss that trains more steadily can beat the loss that matches the metric.
- **Two weeks of history**: a likely reason is that the network can compare the same weekday in the last two weeks, which helps when one of them
  was unusual (a holiday or a cold spell).
- **How sure?** Not very. The seeds alone move a single network by more than 20 MW, and the gains here are 4 to 6 MW on
  56 days in one winter. Before keeping a change in production, test it on more seeds and on more backtest periods (for
  example the same 56 days of 2024); a difference smaller than the spread between seeds may be luck.
- The two weeks of history start the training one week later (each window needs 336 hours before it); the 56 test days
  are the same.
