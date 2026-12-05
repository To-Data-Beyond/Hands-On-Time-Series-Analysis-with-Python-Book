"""Day-ahead forecast of the Finnish electricity load: data, features,
training, forecasting and model versions (Chapter 14)."""
import json
from datetime import datetime, timezone
from pathlib import Path

import holidays
import lightgbm as lgb
import pandas as pd
from mlforecast import MLForecast
from mlforecast.target_transforms import Differences

DATA = Path(__file__).parent.parent / 'data'
MODELS = Path(__file__).parent / 'models'
COLUMNS = ['hour', 'dayofweek', 'temperature', 'holiday',
           'temp_change_1', 'temp_change_24']
FINNISH_HOLIDAYS = holidays.Finland(years=range(2019, 2027))


# --- Data -----------------------------------------------------------------
def read_hourly(name, column=None):
    df = pd.read_csv(DATA / name, parse_dates=['timestamp_utc'],
                     index_col='timestamp_utc')
    if column:                                   # one column
        return df[column].resample('h').mean()
    return df.mean(axis=1)                       # average of the cities


def read_data():
    """Load (MW), measured temperature and temperature forecast (deg C)"""
    load = read_hourly('fi_electricity_load.csv', 'load_mw')
    load.index = load.index.tz_localize(None)
    measured = read_hourly('finland_temperature_hourly.csv')
    forecast = read_hourly('finland_temperature_forecast.csv')
    return load, measured, forecast


# --- Features -------------------------------------------------------------
def make_features(index, temperature):
    """Calendar features in Finnish time, holidays and temperature"""
    df = pd.DataFrame({'unique_id': 'FI', 'ds': index})
    local = df['ds'].dt.tz_localize('UTC').dt.tz_convert('Europe/Helsinki')
    df['hour'] = local.dt.hour
    df['dayofweek'] = local.dt.dayofweek
    df['holiday'] = local.dt.date.map(lambda d: int(d in FINNISH_HOLIDAYS))
    temp = temperature.reindex(index)
    df['temperature'] = temp.values
    df['temp_change_1'] = temp.diff(1).values
    df['temp_change_24'] = temp.diff(24).values
    return df


# --- Training -------------------------------------------------------------
def train(load, measured, until):
    """LightGBM of Chapter 7, trained on all hours up to `until`"""
    history = load.loc[:until]
    df = make_features(history.index, measured)
    df['y'] = history.values
    model = lgb.LGBMRegressor(n_estimators=500, learning_rate=0.05,
                              num_leaves=63, random_state=0, verbose=-1)
    fcst = MLForecast(models={'LightGBM': model}, freq='h',
                      lags=[1, 2, 24, 168],
                      target_transforms=[Differences([1])])
    fcst.fit(df.dropna(), static_features=[])
    return fcst


# --- Forecasting ----------------------------------------------------------
def forecast_day(fcst, load, measured, temp_forecast, cutoff):
    """The 24 hours after `cutoff` (23:00 UTC), from the load known at the
    cutoff. If the last hours of load are late, forecast them too."""
    last = load.loc[:cutoff].last_valid_index()
    history = load.loc[last - pd.Timedelta(days=30):last]
    end = cutoff + pd.Timedelta(hours=24)
    future = pd.date_range(last + pd.Timedelta(hours=1), end, freq='h')
    # Measured temperature for the past, the weather forecast for the future
    temperature = pd.concat([measured.reindex(history.index),
                             temp_forecast.reindex(future)])
    features = make_features(history.index.append(future), temperature)
    past = features.iloc[:len(history)].assign(y=history.values)
    pred = fcst.predict(h=len(future), new_df=past,
                        X_df=features.iloc[len(history):])
    return pred.set_index('ds')['LightGBM'].iloc[-24:]


def seasonal_naive(load, cutoff):
    """Fallback: the same 24 hours one week before"""
    week_ago = load.loc[cutoff - pd.Timedelta(hours=167):
                        cutoff - pd.Timedelta(hours=144)]
    index = pd.date_range(cutoff + pd.Timedelta(hours=1), periods=24,
                          freq='h')
    return pd.Series(week_ago.values, index=index)


def backtest(fcst, load, measured, temp_forecast, days):
    """MAE of the day-ahead forecasts for a list of days"""
    errors = []
    for day in days:
        cutoff = day - pd.Timedelta(hours=1)
        pred = forecast_day(fcst, load, measured, temp_forecast, cutoff)
        errors.append((pred - load.reindex(pred.index)).abs())
    return float(pd.concat(errors).mean())


# --- Model versions -------------------------------------------------------
def save_model(fcst, until, metrics):
    """Save the model in models/<version>/ with a description of it"""
    version = 'lgbm-' + until.strftime('%Y%m%d')
    folder = MODELS / version
    fcst.save(folder)
    meta = {'version': version, 'trained_until': str(until),
            'saved_at': datetime.now(timezone.utc).isoformat(
                timespec='seconds'),
            'features': COLUMNS, 'lightgbm': lgb.__version__, **metrics}
    (folder / 'meta.json').write_text(json.dumps(meta, indent=1))
    return version


def latest_model(cutoff):
    """The newest saved model trained on data up to `cutoff` or before"""
    metas = [json.loads(p.read_text())
             for p in MODELS.glob('*/meta.json')]
    metas = [m for m in metas if pd.Timestamp(m['trained_until']) <= cutoff]
    if not metas:
        return None, None
    meta = max(metas, key=lambda m: m['trained_until'])
    return MLForecast.load(MODELS / meta['version']), meta
