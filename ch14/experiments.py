"""The choices behind the daily job, measured on every day of 2025:
weather forecast or measured temperature, model age, retraining, late data.
    python experiments.py
"""
import time

import pandas as pd

import forecaster as fc

HOUR = pd.Timedelta(hours=1)
DAYS = pd.date_range('2025-01-01', '2025-12-31')


def replay(load, measured, temperature, trained_until, retrain_every=None,
           late=0):
    """Forecast every day of 2025 at 23:00 UTC; MAE in MW"""
    fcst = fc.train(load, measured, trained_until)
    errors = []
    for i, day in enumerate(DAYS):
        cutoff = day - HOUR
        if retrain_every and i > 0 and i % retrain_every == 0:
            fcst = fc.train(load, measured, cutoff)
        known = load.drop(pd.date_range(day - late * HOUR, cutoff,
                                        freq='h')) if late else load
        pred = fc.forecast_day(fcst, known, measured, temperature, cutoff)
        errors.append((pred - load.reindex(pred.index)).abs())
    return pd.concat(errors).mean()


load, measured, temp_forecast = fc.read_data()
end_2024 = pd.Timestamp('2024-12-31 23:00')

# 1. How good is the weather forecast?
hours = temp_forecast.loc['2025'].index
error = (temp_forecast.loc[hours] - measured.reindex(hours)).abs().mean()
print(f'Temperature forecast made a day ahead, 2025: MAE {error:.2f} C')

# 2. Measured temperature (Chapter 7) or the weather forecast?
print('\nTemperature of the next day   MAE in 2025')
for name, temperature in [('measured (Chapter 7)', measured),
                          ('weather forecast', temp_forecast)]:
    mae = replay(load, measured, temperature, end_2024)
    print(f'  {name:27} {mae:.1f} MW')

# 3. How fast does a model age?
print('\nModel trained up to       MAE in 2025')
for year in range(2020, 2025):
    mae = replay(load, measured, temp_forecast,
                 pd.Timestamp(f'{year}-12-31 23:00'))
    print(f'  end of {year}             {mae:.1f} MW')

# 4. How often to retrain?
print('\nRetraining      models  MAE in 2025  time')
for name, every in [('never', None), ('every 28 days', 28),
                    ('every 7 days', 7)]:
    start = time.time()
    mae = replay(load, measured, temp_forecast, end_2024, every)
    count = 1 + (len(DAYS) - 1) // every if every else 1
    seconds = time.time() - start
    print(f'  {name:14} {count:5}  {mae:8.1f} MW  {seconds:4.0f} s')

# 5. What if the last hours of load arrive late?
print('\nLoad data late by   MAE in 2025')
for late in [0, 1, 3, 6, 24, 48]:
    mae = replay(load, measured, temp_forecast, end_2024, late=late)
    print(f'  {late:2} h               {mae:.1f} MW')
naive = pd.concat([fc.seasonal_naive(load, day - HOUR) for day in DAYS])
mae = (naive - load.reindex(naive.index)).abs().mean()
print(f'  seasonal naive     {mae:.1f} MW')
