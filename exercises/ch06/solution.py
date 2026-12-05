"""Chapter 6 exercise: training windows and a holiday feature for the day-ahead bike forecast.

Run from this folder:  python solution.py
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit

# The hourly data and the features of the case study
bikes = pd.read_csv('../../data/bike_sharing_hourly.csv', parse_dates=['dteday'])
bikes.index = bikes['dteday'] + pd.to_timedelta(bikes['hr'], unit='h')
bikes['temp_c'] = bikes['temp'] * 41
hourly_df = bikes[['cnt', 'temp_c', 'hum', 'windspeed', 'weathersit', 'workingday', 'holiday']].asfreq('h')
hourly_df['cnt'] = hourly_df['cnt'].fillna(0)
hourly_df = hourly_df.ffill()

features = pd.DataFrame(index=hourly_df.index)
features['lag_24'] = hourly_df['cnt'].shift(24)
features['lag_168'] = hourly_df['cnt'].shift(168)
for col in ['temp_c', 'hum', 'windspeed']:
    features[col] = hourly_df[col]
features['bad_weather'] = (hourly_df['weathersit'] >= 3).astype(int)
day_type = np.where(hourly_df['workingday'] == 1, 'work', 'weekend')
hour_of_day = pd.Series(day_type, index=hourly_df.index) + '_' + hourly_df.index.hour.astype(str)
features = features.join(pd.get_dummies(hour_of_day, dtype=int)).dropna()
target = hourly_df['cnt'].loc[features.index]


def backtest(X, max_train_size=None):
    """Average MAE over the 8 test weeks of the case study."""
    cv = TimeSeriesSplit(n_splits=8, test_size=24 * 7, max_train_size=max_train_size)
    errors = []
    for tr, tt in cv.split(X):
        forecast = Ridge().fit(X.iloc[tr], target.iloc[tr]).predict(X.iloc[tt])
        errors.append(np.mean(np.abs(forecast - target.iloc[tt])))
    return np.mean(errors)


print('Training window          MAE (bikes per hour)')
print('all past hours           %.1f' % backtest(features))
for weeks in [4, 8, 26, 52]:
    print('last %2d weeks            %.1f' % (weeks, backtest(features, max_train_size=24 * 7 * weeks)))

# Add the holiday column (1 on public holidays)
with_holiday = features.copy()
with_holiday['holiday'] = hourly_df['holiday'].loc[features.index]
print('\nWith the holiday column, all past hours: %.1f' % backtest(with_holiday))
print('Holiday hours in the test weeks:', int(with_holiday['holiday'].iloc[-8 * 168:].sum()))
