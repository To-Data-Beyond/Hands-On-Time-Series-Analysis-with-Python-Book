"""Chapter 4 exercise: backtest the baselines on the monthly US natural gas consumption.

Run from this folder:  python solution.py
"""
from functools import partial

import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import HistoricAverage, Naive, SeasonalNaive, RandomWalkWithDrift
from utilsforecast.evaluation import evaluate
from utilsforecast.losses import mae, mase

gas = pd.read_csv('../../data/natural_gas_consumption_monthly.csv', parse_dates=['date'])
df = pd.DataFrame({'unique_id': 'gas', 'ds': gas['date'], 'y': gas['gas_consumption']})

models = [HistoricAverage(), Naive(), SeasonalNaive(season_length=12), RandomWalkWithDrift()]
sf = StatsForecast(models=models, freq='MS')
# 5 windows of 12 months, a new forecast every 12 months: forecasts for 2021, 2022, ..., 2025
cv = sf.cross_validation(df=df, h=12, step_size=12, n_windows=5)
print('Cutoffs:', sorted(cv['cutoff'].dt.strftime('%Y-%m').unique()))

# MASE needs the training data of each window; with the training data before the
# first window the scale is the MAE of "same month last year" in the past
train = df[df['ds'] < cv['ds'].min()]
mase12 = partial(mase, seasonality=12)
mase12.__name__ = 'mase'
scores = evaluate(cv.drop(columns='cutoff'), metrics=[mae, mase12], train_df=train)
print(scores.set_index('metric').drop(columns='unique_id').T.round(3))
