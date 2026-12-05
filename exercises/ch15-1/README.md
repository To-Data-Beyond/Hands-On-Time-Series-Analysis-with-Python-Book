# Chapter 15, exercise 1

**Task.** The 0.7 quantile was the cheapest for all products together, but the categories differ: some sell out more
than others. Choose the quantile for each of the 32 first categories on the validation week (the cheapest of 0.5, 0.6,
0.7 and 0.8), then compute the cost of the test week with these quantiles. Does choosing per category beat one quantile
for all?

**Answer.** Run `python solution.py` in this folder (the recorded run is at the end of `outputs/ch15-1.txt`). It uses
`ch15/retail.py` and trains the chapter's LightGBM quantile models twice: up to 18 June for the validation week, and up
to 25 June for the test week.

On the validation week, 21 of the 32 categories choose 0.7, 4 choose 0.5, 3 choose 0.6 and 4 choose 0.8.

| Orders on the test week | Cost |
|---|---|
| 0.7 for all categories | 256,624 |
| Quantile chosen per category on validation | 257,286 (+0.3%) |
| Best quantile per category, known only after the week | 254,044 (-1.0%) |

- **No, choosing per category doesn't help here: it costs 0.3% more.** The categories that chose another quantile
  are mostly small ones, where one week of validation is too little data to tell 0.6 from 0.7. The biggest of them,
  category 21 (12% of the demand), chose 0.8 on validation and paid for it on the test week (19,716 against 17,848 at
  0.7); category 28, which chose 0.5, saved a little (10,006 against 11,488).
- **Even a perfect choice per category would save only 1%,** and nobody knows the best choice in advance. One quantile
  from the costs, checked on validation, is the robust choice.
- Choosing per segment pays off when the segments really differ, for example in their costs (a product that keeps for a
  week versus one that keeps for a day), and when there is enough validation data for each segment: several weeks, not
  one.
