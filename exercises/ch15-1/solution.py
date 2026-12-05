"""Chapter 15 exercise: choose the quantile to order for each first category
on the validation week, and compare the cost of the test week with one
quantile for all products.

Run in this folder:
    python solution.py
"""
import sys
from pathlib import Path

import lightgbm as lgb
import pandas as pd
from mlforecast import MLForecast
from mlforecast.lag_transforms import RollingMean

CH23 = Path(__file__).parent.parent.parent / 'ch15'
sys.path.insert(0, str(CH23))
from retail import EXOG, STATIC, VALID_START, load_freshretailnet  # noqa

DATA = str(Path(__file__).parent.parent.parent / 'data' / 'freshretailnet')
LOST, WASTE = 2, 1
QUANTILES = [0.5, 0.6, 0.7, 0.8]


def quantile_orders(history, future):
    """The chapter's global LightGBM, one model per quantile."""
    models = {q: lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05,
                                   num_leaves=63, random_state=0, verbose=-1,
                                   objective='quantile', alpha=q)
              for q in QUANTILES}
    fcst = MLForecast(models=models, freq='D', lags=[1, 7, 14],
                      lag_transforms={1: [RollingMean(window_size=7),
                                          RollingMean(window_size=28)]},
                      date_features=['dayofweek'])
    cols = ['unique_id', 'ds', 'demand'] + EXOG + STATIC
    fcst.fit(history[cols].rename(columns={'demand': 'y'}),
             static_features=STATIC)
    orders = fcst.predict(h=7, X_df=future[['unique_id', 'ds'] + EXOG])
    orders.columns = [float(c) if c not in ('unique_id', 'ds') else c
                      for c in orders.columns]
    return future[['unique_id', 'ds', 'first_category_id', 'demand']].merge(
        orders, on=['unique_id', 'ds'])


def cost_by_category(m):
    """Cost of ordering each quantile, for each first category."""
    out = {}
    for q in QUANTILES:
        order = m[q].clip(lower=0)
        cost = (LOST * (m['demand'] - order).clip(lower=0)
                + WASTE * (order - m['demand']).clip(lower=0))
        out[q] = cost.groupby(m['first_category_id']).sum()
    return pd.DataFrame(out)


def main():
    df = load_freshretailnet(DATA + '/')
    test_start = VALID_START + pd.Timedelta(days=7)
    train = df[df['ds'] < VALID_START]
    valid = df[(df['ds'] >= VALID_START) & (df['ds'] < test_start)]
    history = df[df['ds'] < test_start]
    test = df[df['ds'] >= test_start]

    valid_cost = cost_by_category(quantile_orders(train, valid))
    test_cost = cost_by_category(quantile_orders(history, test))

    # The quantile chosen for each category on the validation week
    chosen = valid_cost.idxmin(axis=1)
    print('Quantiles chosen on the validation week:',
          chosen.value_counts().sort_index().to_dict())
    one = test_cost[0.7].sum()
    per_category = sum(test_cost.loc[c, q] for c, q in chosen.items())
    best = test_cost.min(axis=1).sum()
    print(f'Test week cost, 0.7 for all:          {one:9,.0f}')
    print(f'Test week cost, chosen per category:  {per_category:9,.0f} '
          f'({per_category / one - 1:+.1%})')
    print(f'Test week cost, best per category (known only afterwards): '
          f'{best:,.0f} ({best / one - 1:+.1%})')
    # Where the choice differs from 0.7: the categories and their costs
    diff = chosen[chosen != 0.7].index
    table = pd.DataFrame({'chosen': chosen[diff],
                          'test cost at 0.7': test_cost.loc[diff, 0.7],
                          'test cost chosen': [test_cost.loc[c, chosen[c]]
                                               for c in diff]})
    table[['test cost at 0.7', 'test cost chosen']] = table[
        ['test cost at 0.7', 'test cost chosen']].round(0).astype(int)
    print(table.sort_values('test cost at 0.7', ascending=False))


if __name__ == '__main__':
    main()
