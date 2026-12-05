"""Chapter 15: day-ahead forecasts of Germany's electricity load and solar
generation. Data, calendar, features and the day-ahead backtest."""
from pathlib import Path

import holidays
import pandas as pd

DATA = Path(__file__).parent.parent / 'data'
# The 16 German states, for the regional holidays
STATES = ['BB', 'BE', 'BW', 'BY', 'HB', 'HE', 'HH', 'MV', 'NI', 'NW', 'RP',
          'SH', 'SL', 'SN', 'ST', 'TH']


CALENDARS = [holidays.Germany(subdiv=s, years=range(2018, 2027))
             for s in STATES]


def holiday_share(dates):
    """Share of the 16 states that have a public holiday on each date"""
    return pd.Series([sum(d in c for c in CALENDARS) / 16 for d in dates],
                     index=dates)


def read_csv(name):
    return pd.read_csv(DATA / name, parse_dates=['timestamp_utc'],
                       index_col='timestamp_utc')


def read_data():
    """One hourly table in UTC: load and solar (MW), solar capacity (GW),
    measured weather and the weather forecast made 48 hours before"""
    df = read_csv('germany_power.csv')
    weather = read_csv('germany_weather.csv')
    forecast = read_csv('germany_weather_forecast.csv')
    # Averages of the eight cities
    df['temperature'] = weather.filter(like='temp_').mean(axis=1)
    df['temp_forecast'] = forecast.filter(regex='^temp2_').mean(axis=1)
    # Open-Meteo labels the radiation with the END of its hour, the power
    # data with the START: move the radiation one hour back to match
    df['radiation'] = weather.filter(like='rad_').mean(axis=1).shift(
        -1, freq='h')
    df['rad_forecast'] = forecast.filter(regex='^rad2_').mean(
        axis=1).shift(-1, freq='h')
    # Installed solar capacity at the end of the month before last: the
    # value of the month before is still being counted when we forecast
    cap = pd.read_csv(DATA / 'germany_solar_capacity.csv',
                      parse_dates=['month'], index_col='month')['solar_gw']
    month = df.index.to_period('M').to_timestamp()
    df['capacity_gw'] = cap.shift(2).reindex(month).values
    return df


def make_features(index, temperature, radiation):
    """Calendar features (German time for the load, UTC for the sun),
    holidays and weather for a list of hours"""
    local = index.tz_localize('UTC').tz_convert('Europe/Berlin')
    df = pd.DataFrame({'unique_id': 'DE', 'ds': index})
    df['hour'] = local.hour
    df['dayofweek'] = local.dayofweek
    share = holiday_share(sorted(set(local.date)))
    df['holiday'] = share.reindex(local.date).values
    df['hour_utc'] = index.hour
    df['dayofyear'] = index.dayofyear
    temp = temperature.reindex(index)
    df['temperature'] = temp.values
    df['temp_change_24'] = temp.diff(24).values
    df['radiation'] = radiation.reindex(index).values
    return df


def target_hours(day):
    """The hours (UTC) of one German calendar day: 23, 24 or 25"""
    start = pd.Timestamp(day).tz_localize('Europe/Berlin')
    end = (pd.Timestamp(day) + pd.Timedelta(days=1)).tz_localize(
        'Europe/Berlin')
    hours = pd.date_range(start.tz_convert('UTC'), end.tz_convert('UTC'),
                          freq='h', inclusive='left')
    return hours.tz_localize(None)


# From the cutoff to the last hour of the German day: at most 38 hours
HORIZON = 38


def cutoff_for(day):
    """The last hour we know when we forecast at 09:00 UTC the day before
    (before the market closes at 12:00 CET). Hours are labeled by their
    start, so it is the hour from 08:00 to 09:00 UTC"""
    return pd.Timestamp(day) - pd.Timedelta(hours=16)


def weather_until_day(df, day):
    """Temperature and radiation as known at the cutoff of `day`: measured
    up to the cutoff, the 48-hour forecast for the HORIZON hours after it"""
    cutoff = cutoff_for(day)
    hours = df.index[df.index <= cutoff + pd.Timedelta(hours=HORIZON)]
    measured = hours <= cutoff
    temperature = df.loc[hours, 'temperature'].where(
        measured, df.loc[hours, 'temp_forecast'])
    radiation = df.loc[hours, 'radiation'].where(
        measured, df.loc[hours, 'rad_forecast'])
    return temperature, radiation


def days_between(start, end):
    return pd.date_range(start, end, freq='D')


def backtest(df, start, end, train, forecast):
    """Day-ahead forecasts of every day from `start` to `end`, with the model
    retrained on the first day of each month on all data before it"""
    out = []
    for month_start in pd.date_range(start, end, freq='MS'):
        model = train(df, cutoff_for(month_start))
        month_end = min(month_start + pd.offsets.MonthEnd(0),
                        pd.Timestamp(end))
        for day in days_between(month_start, month_end):
            out.append(forecast(model, df, day))
    return pd.concat(out)
