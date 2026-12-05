"""Chapter 10 exercise: Claude's day-ahead forecast with the temperature and the day of the week in the prompt.

Needs ANTHROPIC_API_KEY in a .env file (see the chapter). Run from this folder:  python solution.py
"""
import time

import anthropic
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()
client = anthropic.Anthropic()
price_input, price_output = 0.10, 0.50 # Claude Haiku 5.5, dollars per million tokens, 19 November 2026

load = pd.read_csv('../../data/fi_electricity_load.csv', parse_dates=['timestamp_utc'],
                   index_col='timestamp_utc')['load_mw'].resample('h').mean()
load.index = load.index.tz_localize(None)
temperature = pd.read_csv('../../data/finland_temperature_hourly.csv', parse_dates=['timestamp_utc'],
                          index_col='timestamp_utc').mean(axis=1)
temperature.index = temperature.index.tz_localize(None)


class Forecast(BaseModel):
    load_mw: list[float] # the 24 hourly values


test_days = pd.date_range('2025-11-06', '2025-12-31')
forecasts = []
tokens_in = tokens_out = 0
start = time.time()
for day in test_days:
    history = load[:day - pd.Timedelta(hours=1)].iloc[-168:] # up to 23:00 the day before
    hours = pd.date_range(day, periods=24, freq='h')
    prompt = ('Hourly electricity load of Finland in MW for the last 168 hours, oldest first, '
              'ending at %s UTC:\n' % history.index[-1] +
              ', '.join(str(round(value)) for value in history) +
              '\n\nThe next 24 hours are on %s (UTC). ' % day.strftime('%A %d %B %Y') +
              'Average temperature in Finland for each of the next 24 hours, in degrees C:\n' +
              ', '.join('%.1f' % value for value in temperature[hours]) +
              '\n\nForecast the load of the next 24 hours.')
    response = client.messages.parse(model='claude-haiku-5-5', max_tokens=8000, output_format=Forecast,
                                     messages=[{'role': 'user', 'content': prompt}])
    tokens_in += response.usage.input_tokens
    tokens_out += response.usage.output_tokens
    forecasts.append(pd.Series(response.parsed_output.load_mw[:24], index=hours))

llm = pd.concat(forecasts)
actual = load[llm.index]
naive = load.shift(24)[llm.index]
print('Claude Haiku with temperature and weekday: MAE %.1f MW' % np.mean(np.abs(llm - actual)))
print('Seasonal naive: MAE %.1f MW' % np.mean(np.abs(naive - actual)))
print('%.0f seconds, %.2f dollars' % (time.time() - start,
                                     (tokens_in * price_input + tokens_out * price_output) / 1e6))
