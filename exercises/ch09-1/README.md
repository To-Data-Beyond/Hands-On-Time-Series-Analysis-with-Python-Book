# Chapter 9, exercise 1

**Task.** Two things to try with the chapter's daily Transformer (5 seeds each): remove the positional encoding (so
attention can't tell the days apart), and use one encoder block instead of two. How do the validation MAEs change? What
does the first result tell you about the positional encoding?

**Answer.** Run `python solution.py` in this folder (the recorded run is at the end of `outputs/ch09-1.txt`). In the
solution, "no positions" keeps the positional encoding at a fixed zero, so everything else (and the random seeds) stays
the same.

| Daily Transformer | Validation MAE (MW) | Test MAE of the average of 5 (MW) |
|---|---|---|
| 2 blocks, positions (chapter) | 213.3 | 287.0 |
| 2 blocks, no positions | 212.2 | 283.1 |
| 1 block, positions | **209.0** | 295.3 |

- **Without the positional encoding, nothing gets worse** (212.2 against 213.3 MW on validation, a difference within
  the noise between seeds). So this model doesn't need to know which day is which. That is possible here because we read
  the forecast from the last token, which still carries its own day (the last 24 hours) through the residual connections,
  and the other days come in as a set: "a week that contained these days" is enough information. The attention to the
  same weekday last week that we saw in the chapter is something the model used, not something it needed. On longer
  windows, or when we read all the tokens at once, the order matters more, so keep the positional encoding as the
  default.
- **One block has the lowest validation MAE, 209.0 MW, and it is the simpler model, so it is the one to choose.** Its
  test MAE, 295.3 MW, is worse than the chapter's 287.0 MW. That is the test period disagreeing with the validation
  period, as in Chapter 8; the seeds of the chapter's model already spread from 278.2 to 321.9 MW on the test days, so
  differences of a few MW between variants are mostly noise. We report the 295.3 MW honestly; we don't go back and pick
  the two blocks because the test looked better.
