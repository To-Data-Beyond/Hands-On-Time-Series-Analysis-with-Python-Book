"""Chapter 5 exercise: AutoARIMA vs the seasonal naive forecast on the monthly US natural gas consumption.

Run from this folder:  python solution.py
"""
from functools import partial

import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import AutoARIMA, SeasonalNaive
from utilsforecast.evaluation import evaluate
from utilsforecast.losses import mae, mase

gas = pd.read_csv('../../data/natural_gas_consumption_monthly.csv', parse_dates=['date'])
df = pd.DataFrame({'unique_id': 'gas', 'ds': gas['date'], 'y': gas['gas_consumption']})

sf = StatsForecast(models=[AutoARIMA(season_length=12), SeasonalNaive(season_length=12)], freq='MS')
# The same backtest as the Chapter 4 exercise: forecasts for 2021, ..., 2025
cv = sf.cross_validation(df=df, h=12, step_size=12, n_windows=5)

train = df[df['ds'] < cv['ds'].min()]
mase12 = partial(mase, seasonality=12)
mase12.__name__ = 'mase'
scores = evaluate(cv.drop(columns='cutoff'), metrics=[mae, mase12], train_df=train)
print(scores.set_index('metric').drop(columns='unique_id').T.round(3))

# Error of each yearly forecast
cv['year'] = cv['ds'].dt.year
for model in ['AutoARIMA', 'SeasonalNaive']:
    cv['abs_err_' + model] = (cv[model] - cv['y']).abs()
print(cv.groupby('year')[['abs_err_AutoARIMA', 'abs_err_SeasonalNaive']].mean().round(1))
