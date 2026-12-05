"""Chapter 15: Chronos-2 forecasts of the validation week, run on their own.

PyTorch and LightGBM can't share one process on some machines (Chapter 12),
so this script writes its forecasts to a file that the notebook reads.
Run in this folder:  python retail_chronos.py
"""
import time

import pandas as pd
from chronos import Chronos2Pipeline

from retail import EXOG, VALID_START, load_freshretailnet

df = load_freshretailnet('../data/freshretailnet/')
train = df[df['ds'] < VALID_START]
valid = df[(df['ds'] >= VALID_START)
           & (df['ds'] < VALID_START + pd.Timedelta(days=7))]

pipeline = Chronos2Pipeline.from_pretrained('amazon/chronos-2',
                                            device_map='cpu')
columns = dict(id_column='unique_id', timestamp_column='ds', target='y',
               freq='D')
start = time.time()
# The 83 days of demand with their covariates, and the covariates of the
# validation week
forecast = pipeline.predict_df(
    train[['unique_id', 'ds', 'demand'] + EXOG].rename(
        columns={'demand': 'y'}),
    future_df=valid[['unique_id', 'ds'] + EXOG], prediction_length=7,
    **columns)
print(f'Chronos-2 with covariates: {time.time() - start:.0f} s')
forecast = forecast.rename(columns={'predictions': 'Chronos-2'})
forecast[['unique_id', 'ds', 'Chronos-2']].to_parquet('chronos_valid.parquet')
print(f'{len(forecast):,} forecasts written to chronos_valid.parquet')
