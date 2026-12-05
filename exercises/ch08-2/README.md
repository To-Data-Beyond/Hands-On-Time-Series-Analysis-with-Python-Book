# Chapter 8, exercise 2

**Task.** The first convolution of the chapter's CNN has filters of 24 hours. Try filters of 6 and of 48 hours (everything
else the same, 5 seeds each). Compare the validation MAE and the test MAE of the average. Which filter length would you
choose, and on which of the two numbers do you base that choice?

**Answer.** Run `python solution.py` in this folder (the recorded run is at the end of `outputs/ch08-2.txt`).

| First filters | Validation MAE (MW) | Test MAE of the average of 5 (MW) |
|---|---|---|
| 6 hours | 223.0 | 292.9 |
| 24 hours (chapter) | **219.9** | 295.4 |
| 48 hours | 220.4 | 299.0 |

- **Choose 24 hours**, because the choice is made on the validation period: 219.9 MW is the lowest validation MAE. The
  test period is there to report how well the chosen model does, not to choose it. If we looked at the test numbers to
  choose, the 292.9 MW of the 6-hour filters would no longer be an honest estimate of the error on new days.
- The two periods rank the models differently, and all three are within about 3 MW on validation and 6 MW on the test:
  less than the spread between seeds of one model (296.5 to 303.7 MW for the 24-hour CNN). Filter length matters little
  here, probably because the pooling layers and the second convolution let the network look further than its first filters.
