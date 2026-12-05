"""Chapter 9 exercise: N-BEATSx with the inputs of N-HiTS, and N-HiTS averaged over 5 seeds.

Run from this folder:  python solution.py
"""
import logging
import time

import holidays
import numpy as np
import pandas as pd
from neuralforecast import NeuralForecast
from neuralforecast.models import NHITS, NBEATSx

# Keep the training logs of PyTorch Lightning quiet
for logger_name in ['pytorch_lightning', 'lightning_fabric']:
    logging.getLogger(logger_name).setLevel(logging.ERROR)

if __name__ == '__main__':
    # Data, as in the chapter
    load = pd.read_csv('../../data/fi_electricity_load.csv', parse_dates=['timestamp_utc'],
                       index_col='timestamp_utc')['load_mw'].resample('h').mean()
    load.index = load.index.tz_localize(None)
    df_load = pd.DataFrame({'unique_id': 'FI', 'ds': load.index, 'y': load.values})
    temperature = pd.read_csv('../../data/finland_temperature_hourly.csv', parse_dates=['timestamp_utc'],
                              index_col='timestamp_utc')
    df_load['temperature'] = temperature.mean(axis=1).reindex(load.index).values
    local_time = df_load['ds'].dt.tz_localize('UTC').dt.tz_convert('Europe/Helsinki')
    df_load['hour'] = local_time.dt.hour
    df_load['dayofweek'] = local_time.dt.dayofweek
    finnish_holidays = holidays.Finland(years=range(2019, 2026))
    df_load['holiday'] = local_time.dt.date.map(lambda day: int(day in finnish_holidays))

    settings = dict(h=24, input_size=168, max_steps=1000, scaler_type='robust', accelerator='cpu',
                    enable_progress_bar=False, logger=False, enable_model_summary=False)
    calendar_weather = ['temperature', 'hour', 'dayofweek', 'holiday']

    # 1. N-BEATSx with the same inputs and seed as the chapter's N-HiTS
    # 2. N-HiTS with 5 seeds, trained together in one NeuralForecast object (one alias per seed)
    models = [NBEATSx(alias='N-BEATSx', futr_exog_list=calendar_weather, random_seed=0, **settings)]
    seeds = [0, 1, 2, 3, 4]
    models += [NHITS(alias='N-HiTS seed %d' % seed, futr_exog_list=calendar_weather, random_seed=seed, **settings)
               for seed in seeds]
    nf = NeuralForecast(models=models, freq='h')
    start = time.time()
    cv = nf.cross_validation(df_load, n_windows=56, step_size=24, refit=False)
    print('Trained 6 models in %.0f seconds' % (time.time() - start))

    def mae(column):
        return np.mean(np.abs(cv[column] - cv['y']))

    print('N-BEATSx: MAE %.1f MW' % mae('N-BEATSx'))
    seed_columns = ['N-HiTS seed %d' % seed for seed in seeds]
    for column in seed_columns:
        print('%s: MAE %.1f MW' % (column, mae(column)))
    cv['N-HiTS average of 5'] = cv[seed_columns].mean(axis=1)
    print('N-HiTS, average of 5 seeds: MAE %.1f MW' % mae('N-HiTS average of 5'))
