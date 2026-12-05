"""Chapter 12 exercise: Toto 2.0 as an anomaly detector on the machine temperature."""
import json
import time

import numpy as np
import pandas as pd
import torch
from toto2 import Toto2Model

# The machine temperature and its NAB windows, as in the chapter
temp = pd.read_csv('../../data/nab_machine_temperature.csv',
                   parse_dates=['timestamp'], index_col='timestamp')['value']
temp = temp[~temp.index.duplicated(keep='first')]
labels = json.load(open('../../data/nab_labels.json'))
machine_windows = [(pd.Timestamp(start), pd.Timestamp(end))
                   for start, end in labels['nab_machine_temperature.csv']]


def alerts(flags, gap):
    """Start times of the alerts: flagged points closer than `gap` to the
    previous flagged point belong to the same alert"""
    times = flags.index[flags.values]
    new_alert = times.to_series().diff() > pd.Timedelta(gap)
    new_alert.iloc[:1] = True   # the first flagged point starts an alert
    return times[new_alert.values]


def check_alerts(flags, windows, gap, name):
    starts = alerts(flags, gap)
    inside = [any(a <= t <= b for a, b in windows) for t in starts]
    first = []
    for a, b in windows:
        hits = starts[(starts >= a) & (starts <= b)]
        first.append(hits[0].strftime('%d %b %H:%M') if len(hits) else '-')
    print('%-20s alerts %3d  false %3d  windows found %d/%d  first: %s'
          % (name, len(starts), len(starts) - sum(inside),
             sum(f != '-' for f in first), len(windows), ', '.join(first)))


# One forecast per day: the 2,048 readings before each day, then the day
context, horizon = 2048, 288
cutoffs = range(context, len(temp) - horizon + 1, horizon)
histories = np.stack([temp.values[c - context:c] for c in cutoffs])
target = torch.tensor(histories, dtype=torch.float32)[:, None, :]
inputs = {'target': target,
          'target_mask': torch.ones_like(target, dtype=torch.bool),
          'series_ids': torch.zeros(len(cutoffs), 1, dtype=torch.long)}
start = time.time()
model = Toto2Model.from_pretrained('Datadog/Toto-2.0-22m').eval()
with torch.no_grad():
    quantiles = model.forecast(inputs, horizon=horizon, decode_block_size=768,
                               has_missing_values=False)
quantiles = quantiles[:, :, 0, :].numpy()
print('%d daily forecasts in %.1f seconds' % (len(cutoffs),
                                             time.time() - start))
index = np.concatenate([temp.index[c:c + horizon] for c in cutoffs])
ranges = pd.DataFrame({'low': quantiles[0].ravel(),
                       'high': quantiles[8].ravel()}, index=index)
ranges['actual'] = temp[index]
inside = ranges['actual'].between(ranges['low'], ranges['high'])
print('Scored from', index[0], ' inside the 80%% interval: %.1f%%'
      % (100 * inside.mean()))
outside = np.maximum(ranges['low'] - ranges['actual'],
                     ranges['actual'] - ranges['high']).clip(lower=0)
score = outside / (ranges['high'] - ranges['low'])
for threshold in [1, 2, 3]:
    flags = (score > threshold).reindex(temp.index, fill_value=False)
    check_alerts(flags, machine_windows, '1h', f'Toto score > {threshold}')

# The robust z-score of the chapter, on the same scored period
median = temp.rolling(288).median().shift(1)
mad = (temp - median).abs().rolling(288).median().shift(1)
robust_z = ((temp - median) / (1.4826 * mad))[index[0]:]
for threshold in [3, 4]:
    check_alerts(robust_z.abs() > threshold, machine_windows, '1h',
                 f'robust |z| > {threshold}')
