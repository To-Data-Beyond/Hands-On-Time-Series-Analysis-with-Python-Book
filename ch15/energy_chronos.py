"""Chapter 15: Chronos-2 day-ahead forecasts of the load and the solar
generation, for every day of a period, in their own process (as in Project 1).
Run in this folder:  python energy_chronos.py 2024-02-01 2024-12-31
"""
import sys
import time

import pandas as pd
from chronos import Chronos2Pipeline

from energy import (HORIZON as H, cutoff_for, days_between, make_features,
                    read_data, target_hours, weather_until_day)

CONTEXT = 2048                     # hours of history for each forecast
COVARIATES = {'load_mw': ['temperature', 'radiation', 'holiday', 'hour',
                          'dayofweek'],
              'solar_mw': ['radiation', 'hour_utc', 'dayofyear']}


def windows(df, days, target):
    """One series per forecast day: CONTEXT hours up to the cutoff, and the
    covariates of the H hours after it"""
    past, future = [], []
    for day in days:
        cutoff = cutoff_for(day)
        temperature, radiation = weather_until_day(df, day)
        hours = pd.date_range(cutoff - pd.Timedelta(hours=CONTEXT - 1),
                              cutoff + pd.Timedelta(hours=H), freq='h')
        X = make_features(hours, temperature, radiation)
        X['unique_id'] = str(day.date())
        X['y'] = df[target].reindex(hours).values
        X = X[['unique_id', 'ds', 'y'] + COVARIATES[target]]
        past.append(X.iloc[:CONTEXT])
        future.append(X.iloc[CONTEXT:].drop(columns='y'))
    return pd.concat(past), pd.concat(future)


start_day, end_day = sys.argv[1], sys.argv[2]
df = read_data()
days = days_between(start_day, end_day)
pipeline = Chronos2Pipeline.from_pretrained('amazon/chronos-2',
                                            device_map='cpu')
result = []
for target in ['load_mw', 'solar_mw']:
    past, future = windows(df, days, target)
    start = time.time()
    forecast = pipeline.predict_df(past, future_df=future,
                                   prediction_length=H,
                                   quantile_levels=[0.1, 0.5, 0.9],
                                   id_column='unique_id',
                                   timestamp_column='ds', target='y')
    print(f'{target}: {len(days)} days in {time.time() - start:.0f} s')
    forecast = forecast.rename(columns={'0.1': 'q10', '0.5': 'median',
                                        '0.9': 'q90'})
    forecast['target'] = target
    # Keep the hours of each German day
    keep = pd.concat([pd.DataFrame({'unique_id': str(d.date()),
                                    'ds': target_hours(d)}) for d in days])
    forecast = keep.merge(forecast, on=['unique_id', 'ds'])
    result.append(forecast[['target', 'ds', 'q10', 'median', 'q90']])
out = pd.concat(result)
# Solar can't be negative
solar = out['target'] == 'solar_mw'
out.loc[solar, ['q10', 'median', 'q90']] = out.loc[
    solar, ['q10', 'median', 'q90']].clip(lower=0)
name = f'chronos_{start_day[:4]}.parquet'
out.to_parquet(name)
print(f'{len(out):,} forecasts written to {name}')
