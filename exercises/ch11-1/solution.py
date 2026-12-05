"""Chapter 11 exercise: the worst-week stress test with blocks of 24, 168 and 720 hours."""
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import MSTL
from statsmodels.tsa.stattools import acf

# Hourly load of Finland in 2024, decomposed as in the chapter
load = pd.read_csv('../../data/fi_electricity_load.csv',
                   parse_dates=['timestamp_utc'], index_col='timestamp_utc')
load = load['load_mw'].resample('h').mean()
load.index = load.index.tz_localize(None)
y = load['2024']
residual = MSTL(y, periods=(24, 168)).fit().resid
base = y - residual


def block_bootstrap(values, block, rng):
    """Glue random blocks of consecutive values until the series is as long
    as the original one"""
    n = len(values)
    starts = rng.integers(0, n - block + 1, size=n // block + 1)
    blocks = [values[start:start + block] for start in starts]
    return np.concatenate(blocks)[:n]


def worst_week(series):
    # The highest average load over 168 consecutive hours
    return series.rolling(168).mean().max()


# How fast the dependence between hours fades in the real residual
lags = acf(residual, nlags=720)
print('Real residual autocorrelation, lag 1, 24, 168, 720:',
      lags[[1, 24, 168, 720]].round(2))
print('Real 2024 worst week: %.0f MW' % worst_week(y))
for block in [24, 168, 720]:
    rng = np.random.default_rng(1)
    values = [worst_week(base + block_bootstrap(residual.values, block, rng))
              for i in range(500)]
    low, mid, high = np.percentile(values, [5, 50, 95])
    print('Blocks of %3d hours: 5%%: %.0f   median: %.0f   95%%: %.0f MW'
          '   (range %.0f MW)' % (block, low, mid, high, high - low))
