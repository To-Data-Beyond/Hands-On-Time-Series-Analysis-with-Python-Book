"""Chapter 3 exercise: is the daily electricity load of Finland stationary?

Run from this folder:  python solution.py   (saves acf.png next to this script)
"""
import warnings
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.tsa.stattools import acf, adfuller, kpss

warnings.simplefilter('ignore')   # KPSS warns when its p-value is outside its look-up table

# Daily electricity load of Finland (MW), in Finnish days, as in Section 1.2
load = pd.read_csv('../../data/fi_electricity_load.csv', parse_dates=['timestamp_utc'],
                   index_col='timestamp_utc')
daily = load['load_mw'].tz_convert('Europe/Helsinki').resample('D').mean()

for name, series in [('daily load', daily), ('weekly difference', daily.diff(7).dropna())]:
    adf_p = adfuller(series, result_object=True).pvalue
    kpss_p = kpss(series, regression='c', nlags='auto', result_object=True).pvalue
    print(f'{name:18s} ADF p-value: {adf_p:.4f}   KPSS p-value: {kpss_p:.2f}')

# ACF of the daily load for 60 lags
values = acf(daily, nlags=60)
for k in (1, 6, 7, 8, 14, 30, 60):
    print(f'ACF at lag {k:2d}: {values[k]:.2f}')
plot_acf(daily, lags=60)
plt.savefig('acf.png', bbox_inches='tight')
