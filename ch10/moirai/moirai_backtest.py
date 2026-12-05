import numpy as np
import pandas as pd
from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module
# Hourly load of Finland and the 56 forecast days of the backtest
load = pd.read_csv('../../data/fi_electricity_load.csv',
                   parse_dates=['timestamp_utc'], index_col='timestamp_utc')
load = load['load_mw'].resample('h').mean()
load.index = load.index.tz_localize(None)
cutoffs = pd.date_range('2025-11-05 23:00', '2025-12-30 23:00', freq='D')
hour = pd.Timedelta(hours=1)
contexts = [load[:cutoff].values[-2048:].astype('float32')
            for cutoff in cutoffs]
actual = np.stack([load[cutoff + hour:cutoff + 24 * hour].values
                   for cutoff in cutoffs])
# Moirai 2.0 small, with 2,048 hours of history and no covariates
module = Moirai2Module.from_pretrained('Salesforce/moirai-2.0-R-small')
model = Moirai2Forecast(module=module, prediction_length=24,
                        context_length=2048, target_dim=1,
                        feat_dynamic_real_dim=0,
                        past_feat_dynamic_real_dim=0)
print('Weights: %d' % sum(p.numel() for p in model.parameters()))
# Shape (days, 9 quantiles 0.1 to 0.9, hours)
quantiles = model.predict(contexts)
q10, median, q90 = quantiles[:, 0], quantiles[:, 4], quantiles[:, 8]
mae = np.abs(median - actual).mean()
coverage = ((actual >= q10) & (actual <= q90)).mean()
print('Moirai 2.0 small: MAE %.1f MW, 80%% interval covers %.1f%%'
      % (mae, coverage * 100))
