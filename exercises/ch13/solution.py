"""Chapter 13 exercise: reconcile the product hierarchy of FreshRetailNet
(total -> management group -> first, second and third category)."""
import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import AutoETS
from hierarchicalforecast.utils import aggregate
from hierarchicalforecast.core import HierarchicalReconciliation
from hierarchicalforecast.methods import BottomUp, TopDown, MinTrace

LEVELS = ['management_group_id', 'first_category_id', 'second_category_id',
          'third_category_id']


def category_sales(path):
    """Daily sales of each third category, adding up all stores"""
    df = pd.read_parquet(path, columns=LEVELS + ['dt', 'sale_amount'])
    df = df.groupby(LEVELS + ['dt'], as_index=False)['sale_amount'].sum()
    out = pd.DataFrame({'total': 'Total'}, index=df.index)
    for name, column in zip(['group', 'cat1', 'cat2', 'cat3'], LEVELS):
        out[name] = name + df[column].astype(str)
    out['ds'] = pd.to_datetime(df['dt'])
    out['y'] = df['sale_amount']
    return out


def main():
    train = category_sales('../../data/freshretailnet/train.parquet')
    test = category_sales('../../data/freshretailnet/eval.parquet')
    spec = [['total'], ['total', 'group'], ['total', 'group', 'cat1'],
            ['total', 'group', 'cat1', 'cat2'],
            ['total', 'group', 'cat1', 'cat2', 'cat3']]
    Y_train, S, tags = aggregate(train, spec)
    Y_test, _, _ = aggregate(test, spec)
    names = ['Total', 'Groups', 'First cat.', 'Second cat.', 'Third cat.']
    for name, ids in zip(names, tags.values()):
        print(f'{name:12} {len(ids):4} series')

    sf = StatsForecast(models=[AutoETS(season_length=7)], freq='D',
                       n_jobs=-1)
    base = sf.forecast(df=Y_train, h=7, fitted=True)
    fitted = sf.forecast_fitted_values()
    hrec = HierarchicalReconciliation(reconcilers=[
        BottomUp(),
        TopDown(method='forecast_proportions'),
        MinTrace(method='ols'),
        MinTrace(method='wls_struct'),
        MinTrace(method='mint_shrink')])
    rec = hrec.reconcile(Y_hat_df=base, Y_df=fitted, S_df=S, tags=tags)
    methods = ['Base', 'Bottom-up', 'Top-down', 'MinT ols', 'MinT wls',
               'MinT shrink']
    rec.columns = ['unique_id', 'ds'] + methods

    # WAPE (%) of each method at each level, on the test week
    results = rec.merge(Y_test, on=['unique_id', 'ds'])
    table = {}
    for level, name in zip(tags, names):
        part = results[results['unique_id'].isin(tags[level])]
        errors = part[methods].sub(part['y'], axis=0).abs().sum()
        table[name] = errors / part['y'].sum() * 100
    print(pd.DataFrame(table).T.round(2))


if __name__ == '__main__':
    main()
