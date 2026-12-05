"""The daily job: at 23:00 UTC, forecast the load of the next day.
    python daily_job.py 2025-12-31               # the forecast for one day
    python daily_job.py 2025-01-01 2025-12-31    # every day: a backfill
    python daily_job.py 2025-12-31 --late 3      # the last 3 hours late
"""
import argparse
import logging
import sqlite3
from pathlib import Path

import pandas as pd

import forecaster as fc

RETRAIN_AFTER_DAYS = 28    # retrain when the model is 4 weeks old
MAX_LATE_HOURS = 48        # load later than this: use the fallback
DB = Path(__file__).parent / 'forecasts.db'
HOUR = pd.Timedelta(hours=1)

log = logging.getLogger('daily_job')


def check_data(load, temp_forecast, cutoff):
    """Problems that make the model's forecast unsafe"""
    problems = []
    late = int((cutoff - load.loc[:cutoff].last_valid_index()) / HOUR)
    if late > MAX_LATE_HOURS:
        problems.append(f'load data {late} h late')
    future = pd.date_range(cutoff + HOUR, periods=24, freq='h')
    missing = temp_forecast.reindex(future).isna().sum()
    if missing:
        problems.append(f'{missing} h of temperature forecast missing')
    week = load.loc[cutoff - pd.Timedelta(days=7):cutoff]
    if week.min() < 3000 or week.max() > 16000:
        problems.append('load outside 3,000-16,000 MW')
    return late, problems


def retrain(load, measured, temp_forecast, cutoff):
    """Train a new model, but keep it only if it passes a quality gate:
    on the last 14 days, it must beat the seasonal naive forecast"""
    days = pd.date_range(end=cutoff - 23 * HOUR, periods=14, freq='D')
    candidate = fc.train(load, measured, days[0] - HOUR)
    mae = fc.backtest(candidate, load, measured, temp_forecast, days)
    naive = pd.concat([fc.seasonal_naive(load, d - HOUR) for d in days])
    naive_mae = float((naive - load.reindex(naive.index)).abs().mean())
    if mae >= naive_mae:
        log.warning(f'new model rejected: MAE {mae:.1f} MW, '
                    f'seasonal naive {naive_mae:.1f} MW')
        return
    model = fc.train(load, measured, cutoff)       # now on all the data
    version = fc.save_model(model, cutoff, {
        'mae_last_14_days': round(mae, 1),
        'naive_mae_last_14_days': round(naive_mae, 1)})
    log.info(f'new model {version}: MAE {mae:.1f} MW, '
             f'seasonal naive {naive_mae:.1f} MW')


def store(pred, cutoff, version):
    """Save the forecast; running a day again replaces its forecast"""
    rows = [(str(cutoff), str(ds), round(value, 1), version)
            for ds, value in pred.items()]
    with sqlite3.connect(DB) as con:
        con.execute('CREATE TABLE IF NOT EXISTS forecasts (issued_at TEXT, '
                    'ds TEXT, load_mw REAL, model TEXT, '
                    'PRIMARY KEY (issued_at, ds))')
        con.executemany('INSERT OR REPLACE INTO forecasts '
                        'VALUES (?, ?, ?, ?)', rows)


def run(day, load, measured, temp_forecast):
    cutoff = day - HOUR                            # 23:00 the day before
    late, problems = check_data(load, temp_forecast, cutoff)
    model, meta = fc.latest_model(cutoff)
    age = cutoff - pd.Timestamp(meta['trained_until']) if meta else None
    if model is None or age >= pd.Timedelta(days=RETRAIN_AFTER_DAYS):
        if not problems:
            retrain(load, measured, temp_forecast, cutoff)
            model, meta = fc.latest_model(cutoff)
    if problems or model is None:
        reason = '; '.join(problems) or 'no model'
        log.warning(f'{day:%Y-%m-%d}: {reason}: seasonal naive used')
        pred, version = fc.seasonal_naive(load, cutoff), 'seasonal-naive'
    else:
        pred = fc.forecast_day(model, load, measured, temp_forecast, cutoff)
        version = meta['version']
    store(pred, cutoff, version)
    note = f', load {late} h late' if late else ''
    log.debug(f'{day:%Y-%m-%d}: forecast stored, model {version}{note}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('first_day')
    parser.add_argument('last_day', nargs='?')
    parser.add_argument('--late', type=int, default=0,
                        help='hide the last hours of load, to test')
    parser.add_argument('--verbose', action='store_true')
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)s %(message)s', datefmt='%H:%M:%S',
        handlers=[logging.FileHandler(Path(__file__).parent / 'job.log'),
                  logging.StreamHandler()])
    if args.verbose:                     # every step of the job itself
        log.setLevel(logging.DEBUG)
    load, measured, temp_forecast = fc.read_data()
    days = pd.date_range(args.first_day, args.last_day or args.first_day)
    for day in days:
        # The data files hold every hour up to the end of 2025; the job
        # only ever reads the hours up to its cutoff
        known = load.drop(pd.date_range(day - args.late * HOUR, day - HOUR,
                                        freq='h')) if args.late else load
        run(day, known, measured, temp_forecast)
    log.info(f'{len(days)} day(s) done')
