# Chapter 8, exercise 3

**Task.** Try two changes to the chapter's daily LSTM (5 seeds each): a GRU instead of the LSTM, and two stacked LSTM
layers with a dropout of 0.2 between them (`num_layers=2, dropout=0.2`). Which of the three would you choose, and why?

**Answer.** Run `python solution.py` in this folder (the recorded run is at the end of `outputs/ch08-3.txt`).

| Daily model | Validation MAE (MW) | Test MAE of the average of 5 (MW) |
|---|---|---|
| LSTM, 1 layer (chapter) | 215.3 | 288.2 |
| GRU, 1 layer | 214.1 | 288.1 |
| LSTM, 2 layers, dropout 0.2 | **214.0** | 296.4 |

- **On validation, the three are tied:** they are within 1.3 MW of each other, much less than the spread between seeds of
  one model (287.3 to 300.1 MW on the test days for the chapter's LSTM). The two-layer LSTM is "best" by 0.1 MW, which
  means nothing.
- **So choose the simplest: the one-layer GRU.** It has the fewest weights of the three and trains fastest, and nothing on
  validation says the extra layer or the LSTM's extra gate is worth it. This is the rule we used for the CNN: when models
  differ by less than the noise, prefer the simplest.
- The test days happen to agree here: the GRU's 288.1 MW is as good as the LSTM's, and the stacked LSTM is 8 MW worse. We
  look at the test only to report the chosen model, not to choose it.
- `model.train()` and `model.eval()` matter in this solution: dropout is on while training and off for the validation
  loss and the forecasts.
