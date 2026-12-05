# Chapter 10, exercise 1

**Task.** In the forecast prompt, Claude didn't know the weather or the calendar. Add the temperature of the next 24
hours and the day of the week of the forecast day to the prompt, and run the 56-day backtest again. Does Claude get
better? Does it beat the seasonal naive forecast? Keep track of the cost.

**Answer.** Run `python solution.py` in this folder (it needs `ANTHROPIC_API_KEY` in a `.env` file, as in the chapter).
The recorded runs are in `outputs/ch10-1.txt`. The prompt now ends with the day of the week of the forecast day ("The next
24 hours are on Wednesday 31 December 2025 (UTC)") and the 24 hourly temperatures.

LLM answers change from run to run, so we recorded the chapter's prompt three times and the exercise's prompt twice:

| Claude Haiku 5.5, 56-day backtest | MAE of each run (MW) | Average (MW) |
|---|---|---|
| Last 168 hours only (chapter) | 676.5, 610.7, 631.8 | 639.7 |
| + temperature and day of the week (exercise) | 619.6, 631.0 | 625.3 |
| Seasonal naive (Chapter 4) | 541.2 | 541.2 |

- **The extra inputs don't clearly help.** On average, the temperature and the weekday lower the MAE by about 14 MW,
  but single runs of the same prompt differ by up to 66 MW, so this is within the noise. The networks of Part IV used the
  temperature to cut their error by tens of MW; Claude, given the same numbers as text, doesn't reliably use them.
- **Claude never beats the seasonal naive forecast** (541.2 MW), with or without the weather.
- **Cost:** each 56-day backtest took about 5 minutes and cost about 4 cents with Claude Haiku 5.5. It is cheap, but
  every forecast costs money and time, while the seasonal naive forecast is free and instant.

To compare two prompts fairly, run each one several times and compare the averages, as we did with seeds for the
networks in Part IV.
