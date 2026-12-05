# Chapter 2 exercise

**Task.** Make a seasonal plot and a day-by-hour heatmap of the hourly bike rentals in
`data/bike_sharing_hourly.csv` (the `cnt` column). How does the daily pattern of rentals on working days differ
from weekends?

**Answer.** Run `python solution.py` in this folder; it saves `seasonal_plot.png` and `heatmap.png` and prints the
numbers below (the recorded run is in `outputs/ch02.txt`).

- **Working days** have two peaks: the evening commute (17:00 and 18:00 are the two busiest hours) and the
  morning commute (8:00). Most riders use the bikes to get to and from work.
- **Weekends and holidays** have one wide peak in the early afternoon (13:00, 12:00 and 14:00 are the busiest
  hours), the pattern of people riding for leisure.
- The heatmap shows both: two dark bands at 8:00 and 17:00-18:00 in the rows for Monday to Friday, and a block
  around midday in the rows for Saturday and Sunday. The seasonal plot shows more rentals in 2012 than in 2011 in
  every month, and a high season from about May to October in both years.
