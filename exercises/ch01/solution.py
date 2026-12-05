"""Chapter 1 exercise: rebuild the retail index with all eight categories and 2022 as the base year.

Run from this folder:  python solution.py
"""
import pandas as pd

# Load monthly US retail sales by category (million USD)
retail = pd.read_csv('../../data/retail_sales_monthly.csv', parse_dates=['date'],
                     index_col='date')
categories = retail.columns.drop('total_retail')

# Weights from 2019 (as in the chapter, but with all eight categories) and from 2022
weights = pd.DataFrame({
    'weight_2019': retail.loc['2019', categories].sum(),
    'weight_2022': retail.loc['2022', categories].sum(),
})
weights = weights.div(weights.sum()).mul(100).round(1)
weights['change'] = weights.weight_2022 - weights.weight_2019
print('Weights in percent:')
print(weights.sort_values('weight_2022', ascending=False))

# Index with 2022 = 100
sales = retail.loc['2022':, categories]
agg_sales = sales.sum(axis=1)
index = agg_sales.div(agg_sales.loc['2022'].mean()).mul(100)
print('\nAverage index level in 2025 (2022 = 100):', round(index.loc['2025'].mean(), 1))

# Which category added the most sales between December 2022 and December 2025?
change = sales.loc[['2022-12-01', '2025-12-01']].diff().iloc[-1].sort_values(ascending=False)
print('\nChange in monthly sales, Dec 2022 -> Dec 2025 (million USD):')
print(change)
