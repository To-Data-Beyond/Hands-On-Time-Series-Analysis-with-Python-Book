"""Chapter 14 exercise: an 80% conformal interval for the daily job, from
the errors of the last 28 days of stored forecasts.

Run the backfill of the chapter first (in ch14/):
    python daily_job.py 2025-01-01 2025-12-31
then, in this folder:
    python solution.py
"""
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CH22 = Path(__file__).parent.parent.parent / 'ch14'
sys.path.insert(0, str(CH22))
import forecaster as fc  # noqa: E402

DB = CH22 / 'forecasts.db'
LEVEL = 0.8
WINDOW = 28          # days of past errors


def conformal_interval(errors, pred, cutoff, by_hour=True):
    """Interval for the 24 hours after `cutoff`. `errors` holds the absolute
    errors of the stored forecasts, indexed by hour (UTC); only the hours
    known at the cutoff are used."""
    past = errors.loc[cutoff - pd.Timedelta(days=WINDOW) + pd.Timedelta(
        hours=1):cutoff].dropna()
    if by_hour:      # one width for each hour of the day
        width = past.groupby(past.index.hour).quantile(LEVEL)
        width = width.reindex(pred.index.hour).to_numpy()
    else:            # one width for every hour
        width = past.quantile(LEVEL)
    return pred - width, pred + width


def main():
    with sqlite3.connect(DB) as con:
        df = pd.read_sql('SELECT * FROM forecasts', con,
                         parse_dates=['issued_at', 'ds'])
    df = df.sort_values('issued_at').groupby('ds').last()
    load, _, _ = fc.read_data()
    actual = load.reindex(df.index)
    errors = (df['load_mw'] - actual).abs()

    # The job would call conformal_interval() before store(); here we replay
    # it for every day from February, when 28 days of errors exist
    days = pd.date_range('2025-02-01', '2025-12-31')
    for by_hour, name in [(True, 'width per hour of the day'),
                          (False, 'one width for all hours')]:
        inside, widths = [], []
        for day in days:
            cutoff = day - pd.Timedelta(hours=1)
            pred = df['load_mw'].loc[day:day + pd.Timedelta(hours=23)]
            low, high = conformal_interval(errors, pred, cutoff, by_hour)
            y = actual.loc[pred.index]
            inside.append(((y >= low) & (y <= high)).to_numpy())
            widths.append((high - low).to_numpy())
        inside, widths = np.concatenate(inside), np.concatenate(widths)
        print(f'{name:26} coverage {inside.mean():.1%}   '
              f'average width {widths.mean():.0f} MW')

    # Coverage by month, for the width per hour of the day
    monthly = []
    for day in days:
        cutoff = day - pd.Timedelta(hours=1)
        pred = df['load_mw'].loc[day:day + pd.Timedelta(hours=23)]
        low, high = conformal_interval(errors, pred, cutoff)
        y = actual.loc[pred.index]
        monthly.append(pd.Series(((y >= low) & (y <= high)).to_numpy(),
                                 index=pred.index))
    by_month = pd.concat(monthly).groupby(lambda t: t.strftime('%b')).mean()
    order = [d.strftime('%b') for d in pd.date_range('2025-02', '2025-12',
                                                     freq='MS')]
    print('Coverage by month:', ', '.join(
        f'{m} {by_month[m]:.0%}' for m in order))


if __name__ == '__main__':
    main()
