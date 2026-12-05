# Chapter 7, exercise 2

**Task.** A lost sale of a fresh product costs the store 4 times more than a unit thrown away. Which quantile should it
order, according to the newsvendor formula? Train the global FreshRetailNet model for the quantiles 0.5, 0.6, 0.7, 0.8,
0.9 and 0.95, and compute the total cost on the test week for each (4 per unit of lost sales, 1 per unit thrown away).
Which quantile has the lowest cost, and does it match the formula?

**Answer.** Run `python solution.py` in this folder (the recorded run is at the end of `outputs/ch07-2.txt`).

The formula gives q = 4 / (4 + 1) = **0.80**.

| Quantile | Days sold out | Lost sales | Thrown away | Total cost |
|---|---|---|---|---|
| 0.5 | 52.9% | 80,637 | 60,686 | 383,233 |
| 0.6 | 41.1% | 56,700 | 88,039 | 314,837 |
| 0.7 | 28.3% | 35,214 | 130,105 | **270,961** |
| 0.8 | 15.7% | 18,254 | 199,513 | 272,530 |
| 0.9 | 5.6% | 6,260 | 345,028 | 370,067 |
| 0.95 | 2.1% | 2,394 | 529,550 | 539,124 |

- **The lowest cost is at 0.7, just ahead of 0.8.** The formula is right about the decision, but it assumes that the
  quantile forecasts are calibrated. Look at the "days sold out" column: the 0.8 model should sell out on about 20% of
  the days and sells out on 15.7%; the 0.7 model should sell out on 30% and sells out on 28.3%. The models' quantiles are
  a little too high in this test week (as the 0.9 model was in the chapter), so a lower nominal quantile lands close to
  the 0.8 the formula asks for.
- **The cost curve is flat near its lowest point** (270,961 and 272,530 differ by less than 1%), and steep at the ends:
  stocking the median costs 41% more, stocking the 0.95 quantile almost twice as much. Getting close to the right
  quantile matters much more than finding it exactly.
- In practice, check the calibration of the quantile models on a backtest (the share of days sold out against the
  target), then pick the quantile by cost, as here. Remember that these sales are censored by stock-outs (Chapter 13).
