"""Chapter 5 exercise: forecast all eight US retail categories at once and compare four models.

Run from this folder:  python solution.py
"""
from functools import partial

import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import AutoARIMA, AutoETS, AutoTheta, SeasonalNaive
from utilsforecast.evaluation import evaluate
from utilsforecast.losses import mase

if __name__ == '__main__':
    retail = pd.read_csv('../../data/retail_sales_monthly.csv', parse_dates=['date'])
    # long format: one series per category
    df = retail.drop(columns='total_retail').melt(id_vars='date', var_name='unique_id', value_name='y')
    df = df.rename(columns={'date': 'ds'})
    models = [AutoETS(season_length=12), AutoTheta(season_length=12), AutoARIMA(season_length=12),
              SeasonalNaive(season_length=12)]
    sf = StatsForecast(models=models, freq='MS', n_jobs=-1)
    # 3 windows of 12 months: forecasts for 2023, 2024 and 2025
    cv = sf.cross_validation(df=df, h=12, step_size=12, n_windows=3)

    train = df[df['ds'] < cv['ds'].min()]
    mase12 = partial(mase, seasonality=12)
    mase12.__name__ = 'mase'
    per_category = evaluate(cv.drop(columns='cutoff'), metrics=[mase12], train_df=train)
    per_category = per_category.drop(columns='metric').set_index('unique_id')
    print('Average MASE over the eight categories:')
    print(per_category.mean().round(3).sort_values())
    print('\nMASE per category:')
    print(per_category.round(2))
    print('\nBest model per category:')
    print(per_category.idxmin(axis=1))
