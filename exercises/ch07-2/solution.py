"""Chapter 7 exercise: which quantile of the demand should a store order when a lost sale costs 4 times more than a
unit thrown away?

Run from this folder:  python solution.py
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from mlforecast import MLForecast
from mlforecast.lag_transforms import RollingMean

exog = ['discount', 'holiday_flag', 'activity_flag', 'precpt', 'avg_temperature']
cols = ['store_id', 'product_id', 'dt', 'sale_amount'] + exog
COST_SHORT, COST_OVER = 4, 1


def load_freshretailnet(file):
    df = pd.read_parquet('../../data/freshretailnet/' + file, columns=cols)
    out = pd.DataFrame({'unique_id': df['store_id'].astype(str) + '_' + df['product_id'].astype(str),
                        'ds': pd.to_datetime(df['dt']), 'y': df['sale_amount']})
    for col in exog:
        out[col] = df[col].values
    return out


if __name__ == '__main__':
    print('Newsvendor formula: q = %d / (%d + %d) = %.2f' % (COST_SHORT, COST_SHORT, COST_OVER,
                                                         COST_SHORT / (COST_SHORT + COST_OVER)))
    train_df = load_freshretailnet('train.parquet')
    test_df = load_freshretailnet('eval.parquet')
    quantiles = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
    # One LightGBM model per quantile, all trained in one MLForecast object
    models = {'q%d' % round(q * 100): lgb.LGBMRegressor(objective='quantile', alpha=q, n_estimators=300,
                                                         learning_rate=0.05, num_leaves=63, random_state=0, verbose=-1)
              for q in quantiles}
    fcst = MLForecast(models=models, freq='D', lags=[1, 7, 14],
                      lag_transforms={1: [RollingMean(window_size=7), RollingMean(window_size=28)]},
                      date_features=['dayofweek'])
    fcst.fit(train_df, static_features=[])
    forecast = fcst.predict(h=7, X_df=test_df.drop(columns='y'))
    results = test_df[['unique_id', 'ds', 'y']].merge(forecast, on=['unique_id', 'ds'])
    rows = []
    for name in models:
        stock = results[name].clip(lower=0)
        lost = np.maximum(results['y'] - stock, 0).sum()
        thrown = np.maximum(stock - results['y'], 0).sum()
        rows.append({'quantile': name, 'days sold out (%)': (results['y'] > stock).mean() * 100,
                     'lost sales': lost, 'thrown away': thrown, 'total cost': COST_SHORT * lost + COST_OVER * thrown})
    table = pd.DataFrame(rows).set_index('quantile')
    print(table.round(1))
    print('Lowest cost:', table['total cost'].idxmin())
