"""Chapter 15 exercise: add the solar generation to the load model, measured
for the training hours and forecast for the hours we forecast.

Run in this folder:
    python solution.py
"""
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from mlforecast import MLForecast

sys.path.insert(0, str(Path(__file__).parent.parent.parent / 'ch15'))
from energy import (backtest, cutoff_for, make_features, read_data,  # noqa
                    target_hours, weather_until_day)

VALID = ('2024-01-01', '2024-12-31')       # January only to warm up
LAGS = [48, 72, 96, 120, 144, 168, 336]
FEATURES = ['hour', 'dayofweek', 'holiday', 'temperature', 'radiation',
            'temp_change_24', 'dayofyear']
SOLAR = ['hour_utc', 'dayofyear', 'radiation']


def lgbm():
    return lgb.LGBMRegressor(n_estimators=500, learning_rate=0.05,
                             num_leaves=63, random_state=0, verbose=-1)


# --- The chapter's solar model: share of the capacity, 28-day correction ---
def train_solar(df, until):
    history = df.loc[:until]
    X = make_features(history.index, history['temperature'],
                      history['radiation'])[SOLAR]
    share = history['solar_mw'] / (history['capacity_gw'] * 1000)
    return lgbm().fit(X, share)


def predict_solar(model, df, hours, temperature, radiation):
    X = make_features(hours, temperature, radiation)[SOLAR]
    share = model.predict(X).clip(0, 1)
    return pd.Series(share * df.loc[hours, 'capacity_gw'].values * 1000,
                     index=hours)


def forecast_solar(model, df, day):
    temperature, radiation = weather_until_day(df, day)
    pred = predict_solar(model, df, target_hours(day), temperature, radiation)
    cutoff = cutoff_for(day)
    past = df.loc[cutoff - pd.Timedelta(hours=28 * 24 - 1):cutoff]
    fitted = predict_solar(model, df, past.index, past['temperature'],
                           past['radiation'])
    return pred * past['solar_mw'].sum() / fitted.sum()


# --- The chapter's load model, with or without a solar feature ---------
def load_model(features, solar_forecast=None):
    columns = ['unique_id', 'ds'] + features

    def inputs(df, hours, temperature, radiation, solar):
        X = make_features(hours, temperature, radiation)
        if solar is not None:
            X['solar'] = solar.reindex(hours).values
        return X[columns]

    def train(df, until):
        history = df.loc[:until]
        X = inputs(df, history.index, history['temperature'],
                   history['radiation'], history['solar_mw'])
        fcst = MLForecast(models={'LightGBM': lgbm()}, freq='h', lags=LAGS)
        fcst.fit(X.assign(y=history['load_mw'].values).dropna(),
                 static_features=[])
        return fcst

    def forecast(fcst, df, day):
        cutoff, hours = cutoff_for(day), target_hours(day)
        history = df.loc[cutoff - pd.Timedelta(days=30):cutoff]
        future = pd.date_range(cutoff + pd.Timedelta(hours=1), hours[-1],
                               freq='h')
        temperature, radiation = weather_until_day(df, day)
        solar = None
        if solar_forecast is not None:
            # Measured solar up to the cutoff, the day-ahead forecast after
            solar = pd.concat([history['solar_mw'],
                               solar_forecast.reindex(future)])
        X = inputs(df, history.index.append(future), temperature, radiation,
                   solar)
        past = X.iloc[:len(history)].assign(y=history['load_mw'].values)
        pred = fcst.predict(h=len(future), new_df=past,
                            X_df=X.iloc[len(history):])
        return pred.set_index('ds')['LightGBM'].loc[hours]

    return train, forecast


def scores(name, forecast, df):
    error = forecast - df.loc[forecast.index, 'load_mw']
    local = forecast.index.tz_localize('UTC').tz_convert('Europe/Berlin')
    summer_noon = local.month.isin([5, 6, 7, 8]) & local.hour.isin(
        range(10, 16))
    print(f'{name:30} MAE {error.abs().mean():6.0f} MW, bias '
          f'{error.mean():5.0f} MW, summer 10:00-15:59 MAE '
          f'{error[summer_noon].abs().mean():5.0f} MW')


def main():
    df = read_data()
    # Day-ahead solar forecasts for every hour, January to December 2024
    solar = backtest(df, *VALID, train_solar, forecast_solar)
    start = '2024-02-01'                 # the chapter's validation year
    base = backtest(df, start, VALID[1], *load_model(FEATURES))
    scores('Chapter model', base, df)
    with_solar = backtest(df, start, VALID[1],
                          *load_model(FEATURES + ['solar'], solar))
    scores('With the solar generation', with_solar, df)
    without_rad = backtest(df, start, VALID[1],
                           *load_model([f for f in FEATURES
                                        if f != 'radiation'] + ['solar'],
                                       solar))
    scores('Solar instead of radiation', without_rad, df)
    error = solar.loc[base.index] - df.loc[base.index, 'solar_mw']
    print(f'Solar forecast MAE in these hours: {np.abs(error).mean():.0f} MW')


if __name__ == '__main__':
    main()
