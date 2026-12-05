"""Chapter 10 exercise: fine-tune Chronos-2 for 300 steps instead of 100, and choose the number of steps on a
validation period before the test days."""
import time
import numpy as np
import pandas as pd
import holidays
from chronos import Chronos2Pipeline
from chronos.chronos2.preprocess import from_data_frame

# Hourly load, temperature and calendar of Finland, as in the chapter
load = pd.read_csv('../../data/fi_electricity_load.csv', parse_dates=['timestamp_utc'],
                   index_col='timestamp_utc')['load_mw'].resample('h').mean()
load.index = load.index.tz_localize(None)
temperature = pd.read_csv('../../data/finland_temperature_hourly.csv',
                          parse_dates=['timestamp_utc'], index_col='timestamp_utc')
df = pd.DataFrame({'item_id': 'FI', 'timestamp': load.index, 'target': load.values})
df['temperature'] = temperature.mean(axis=1).reindex(load.index).values
local_time = df['timestamp'].dt.tz_localize('UTC').dt.tz_convert('Europe/Helsinki')
df['hour'] = local_time.dt.hour
df['dayofweek'] = local_time.dt.dayofweek
finnish_holidays = holidays.Finland(years=range(2019, 2026))
df['holiday'] = local_time.dt.date.map(lambda day: int(day in finnish_holidays))
covariates = ['temperature', 'hour', 'dayofweek', 'holiday']
hour = pd.Timedelta(hours=1)

# Test days of the chapter, and 28 validation days just before them (as in Chapter 7)
test_cutoffs = pd.date_range('2025-11-05 23:00', '2025-12-30 23:00', freq='D')
validation_cutoffs = pd.date_range('2025-10-08 23:00', '2025-11-04 23:00', freq='D')


def backtest(pipeline, cutoffs):
    """MAE and 80% coverage of Chronos-2 with covariates and 2,048 hours of history."""
    past, future = [], []
    for cutoff in cutoffs:
        stamps = df['timestamp']
        in_past = (stamps > cutoff - 2048 * hour) & (stamps <= cutoff)
        in_future = (stamps > cutoff) & (stamps <= cutoff + 24 * hour)
        past.append(df[in_past].assign(item_id=str(cutoff)))
        future.append(df[in_future].assign(item_id=str(cutoff)))
    past, future = pd.concat(past), pd.concat(future)
    forecast = pipeline.predict_df(past[['item_id', 'timestamp', 'target'] + covariates],
                                   future_df=future[['item_id', 'timestamp'] + covariates],
                                   prediction_length=24, quantile_levels=[0.1, 0.5, 0.9])
    actual = future['target'].values
    mae = np.abs(forecast['0.5'].values - actual).mean()
    coverage = ((actual >= forecast['0.1'].values) & (actual <= forecast['0.9'].values)).mean()
    return mae, coverage


def finetune(pipeline, last_training_hour, steps):
    """Fine-tune with the settings of the chapter on the load up to last_training_hour."""
    train = df[df['timestamp'] <= last_training_hour]
    inputs = from_data_frame(train[['item_id', 'timestamp', 'target'] + covariates],
                             target_columns=['target'], prediction_length=24,
                             known_covariates_names=covariates)
    return pipeline.fit(inputs, prediction_length=24, context_length=2048,
                        num_steps=steps, batch_size=16, learning_rate=1e-6,
                        output_dir='chronos-2-finetuned', report_to='none',
                        save_strategy='no', disable_tqdm=True,
                        remove_printer_callback=True)


pipeline = Chronos2Pipeline.from_pretrained('amazon/chronos-2', device_map='cpu')

# 1. The exercise: 300 steps on the training data of the chapter, scored on the test days
start = time.time()
model = finetune(pipeline, test_cutoffs[0], 300)
print('Fine-tuned for 300 steps in %.0f seconds' % (time.time() - start))
mae, coverage = backtest(model, test_cutoffs)
print('Test, 300 steps: MAE %.1f MW, 80%% interval covers %.1f%%' % (mae, coverage * 100))

# 2. Choosing the number of steps without the test days: fine-tune on the load up to the first
#    validation day only, and compare zero-shot, 100 and 300 steps on the 28 validation days
mae, coverage = backtest(pipeline, validation_cutoffs)
print('Validation, zero-shot:  MAE %.1f MW, 80%% interval covers %.1f%%' % (mae, coverage * 100))
for steps in [100, 300]:
    model = finetune(pipeline, validation_cutoffs[0], steps)
    mae, coverage = backtest(model, validation_cutoffs)
    print('Validation, %d steps: MAE %.1f MW, 80%% interval covers %.1f%%'
          % (steps, mae, coverage * 100))
