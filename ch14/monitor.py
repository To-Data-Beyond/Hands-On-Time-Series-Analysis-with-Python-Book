"""Accuracy report from the forecast store.
    python monitor.py 2025-12-31     # the report on that evening
"""
import sqlite3
import sys

import pandas as pd

import forecaster as fc
from daily_job import DB

ALERT_RATIO = 1.5      # alert when the week's MAE is 1.5 times the usual


def report(day):
    with sqlite3.connect(DB) as con:
        df = pd.read_sql('SELECT * FROM forecasts', con,
                         parse_dates=['issued_at', 'ds'])
    # The latest forecast of each hour, and what really happened
    df = df.sort_values('issued_at').groupby('ds').last()
    load, _, _ = fc.read_data()
    df['actual'] = load.reindex(df.index)
    df['naive'] = load.shift(168, freq='h').reindex(df.index)
    df = df.loc[:day + pd.Timedelta(hours=23)].dropna()
    df['error'] = (df['load_mw'] - df['actual']).abs()
    df['naive_error'] = (df['naive'] - df['actual']).abs()

    daily = df.resample('D').agg({'error': 'mean', 'naive_error': 'mean',
                                  'model': 'last'})
    weekly = daily[['error', 'naive_error']].rolling(7).mean()
    usual = daily['error'].iloc[-365:].mean()
    alert = ((weekly['error'] > ALERT_RATIO * usual)
             | (weekly['error'] > weekly['naive_error']))
    print(f'Forecasts from {daily.index[0]:%Y-%m-%d} to {day:%Y-%m-%d}')
    print(f'Usual MAE (mean of the last 365 days): {usual:.1f} MW')
    models = daily['model']
    print(f'Model versions used: {models.nunique()}, days with the '
          f"fallback: {(models == 'seasonal-naive').sum()}")
    print('\nLast 14 days')
    last = daily.iloc[-14:].assign(week_mae=weekly['error'].iloc[-14:],
                                   alert=alert.iloc[-14:])
    print(last.round(1).to_string())
    print('\nWeeks with an alert (7-day MAE, MW)')
    alerts = weekly[alert]
    # One line per run of consecutive alert days
    runs = (alerts.index.to_series().diff() != pd.Timedelta(days=1)).cumsum()
    for _, part in alerts.groupby(runs.values):
        print(f'{part.index[0]:%Y-%m-%d} to {part.index[-1]:%Y-%m-%d}: '
              f'up to {part["error"].max():.0f} '
              f'(seasonal naive {part["naive_error"].max():.0f})')


if __name__ == '__main__':
    report(pd.Timestamp(sys.argv[1]))
