"""Chapter 15: N-HiTS day-ahead forecasts of the load and the solar
generation, retrained on the first day of each month, in their own process.
Run in this folder:  python neural_forecast.py 2024-02-01 2024-12-31
"""
import logging
import sys
import time

import pandas as pd
from neuralforecast import NeuralForecast
from neuralforecast.models import NHITS

from energy import (HORIZON as H, cutoff_for, days_between, make_features,
                    read_data, target_hours, weather_until_day)

logging.getLogger('pytorch_lightning').setLevel(logging.ERROR)
logging.getLogger('lightning_fabric').setLevel(logging.ERROR)

INPUT = 336                        # two weeks of history
COVARIATES = {'load_mw': ['temperature', 'radiation', 'holiday', 'hour',
                          'dayofweek'],
              'solar_mw': ['radiation', 'hour_utc', 'dayofyear']}


def training_data(df, until, target):
    """All hours up to `until`, with the measured weather"""
    history = df.loc[:until]
    X = make_features(history.index, history['temperature'],
                      history['radiation'])
    X['y'] = history[target].values
    return X[['unique_id', 'ds', 'y'] + COVARIATES[target]].dropna()


def windows(df, days, target):
    """One series per forecast day: INPUT hours up to the cutoff, and the
    covariates of the H hours after it (weather forecast)"""
    past, future = [], []
    for day in days:
        cutoff = cutoff_for(day)
        temperature, radiation = weather_until_day(df, day)
        hours = pd.date_range(cutoff - pd.Timedelta(hours=INPUT - 1),
                              cutoff + pd.Timedelta(hours=H), freq='h')
        X = make_features(hours, temperature, radiation)
        X['unique_id'] = str(day.date())
        X['y'] = df[target].reindex(hours).values
        X = X[['unique_id', 'ds', 'y'] + COVARIATES[target]]
        past.append(X.iloc[:INPUT])
        future.append(X.iloc[INPUT:].drop(columns='y'))
    return pd.concat(past), pd.concat(future)


start_day, end_day = sys.argv[1], sys.argv[2]
df = read_data()
result = []
start = time.time()
for month_start in pd.date_range(start_day, end_day, freq='MS'):
    month_end = min(month_start + pd.offsets.MonthEnd(0),
                    pd.Timestamp(end_day))
    days = days_between(month_start, month_end)
    for target in ['load_mw', 'solar_mw']:
        model = NHITS(h=H, input_size=INPUT,
                      futr_exog_list=COVARIATES[target], max_steps=1000,
                      scaler_type='robust', random_seed=0, accelerator='cpu',
                      enable_progress_bar=False, logger=False,
                      enable_model_summary=False)
        nf = NeuralForecast(models=[model], freq='h')
        nf.fit(training_data(df, cutoff_for(month_start), target))
        past, future = windows(df, days, target)
        forecast = nf.predict(df=past, futr_df=future)
        for day in days:
            part = forecast[forecast['unique_id'] == str(day.date())]
            part = part[part['ds'].isin(target_hours(day))]
            result.append(pd.DataFrame({'target': target, 'ds': part['ds'],
                                        'median': part['NHITS']}))
    print(f'{month_start:%B %Y} done, {time.time() - start:.0f} s')
out = pd.concat(result)
solar = out['target'] == 'solar_mw'
out.loc[solar, 'median'] = out.loc[solar, 'median'].clip(lower=0)
name = f'nhits_{start_day[:4]}.parquet'
out.to_parquet(name)
print(f'{len(out):,} forecasts written to {name}')
