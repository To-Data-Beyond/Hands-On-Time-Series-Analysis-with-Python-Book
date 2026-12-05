"""Chapter 7 exercise: static features and the direct strategy for the global FreshRetailNet model.

Run from this folder:  python solution.py
"""
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from mlforecast import MLForecast
from mlforecast.lag_transforms import RollingMean

exog = ['discount', 'holiday_flag', 'activity_flag', 'precpt', 'avg_temperature']
static = ['city_id', 'first_category_id', 'second_category_id']
cols = ['store_id', 'product_id', 'dt', 'sale_amount'] + exog + static


def load_freshretailnet(file):
    df = pd.read_parquet('../../data/freshretailnet/' + file, columns=cols)
    out = pd.DataFrame({'unique_id': df['store_id'].astype(str) + '_' + df['product_id'].astype(str),
                        'ds': pd.to_datetime(df['dt']), 'y': df['sale_amount']})
    for col in exog + static:
        out[col] = df[col].values
    return out


train_df = load_freshretailnet('train.parquet')
test_df = load_freshretailnet('eval.parquet')


def run(name, static_features, max_horizon=None):
    model = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=63, random_state=0, verbose=-1)
    fcst = MLForecast(models={'LightGBM': model}, freq='D', lags=[1, 7, 14],
                      lag_transforms={1: [RollingMean(window_size=7), RollingMean(window_size=28)]},
                      date_features=['dayofweek'])
    columns = ['unique_id', 'ds', 'y'] + exog + static_features
    start = time.time()
    fcst.fit(train_df[columns], static_features=static_features, max_horizon=max_horizon)
    # static features are taken from the training data, so X_df holds only the dynamic ones
    forecast = fcst.predict(h=7, X_df=test_df[['unique_id', 'ds'] + exog])
    results = test_df[['unique_id', 'ds', 'y']].merge(forecast, on=['unique_id', 'ds'])
    wape = np.abs(results['LightGBM'] - results['y']).sum() / results['y'].sum() * 100
    print('%-40s WAPE %.2f%%  (%.0f s)' % (name, wape, time.time() - start))


if __name__ == '__main__':
    run('chapter model (no static features)', [])
    run('+ city and product categories', static)
    run('+ categories, direct strategy (7 models)', static, max_horizon=7)
