"""Chapter 15: load FreshRetailNet-50K and recover the demand hidden by
stock-outs (the method of Chapter 13)."""
import numpy as np
import pandas as pd

# Columns that describe the store and the product, and never change
STATIC = ['city_id', 'store_id', 'management_group_id', 'first_category_id',
          'second_category_id', 'third_category_id', 'product_id']
# Columns assumed known for the days we forecast: price, flags, weather
EXOG = ['discount', 'holiday_flag', 'activity_flag', 'precpt',
        'avg_temperature']
# The validation week starts here; the days before it are for training
VALID_START = pd.Timestamp('2024-06-19')


def load_freshretailnet(folder):
    """The 90 training days and the 7 test days in one table, one row per
    store, product and day, with the demand recovered from the stock-outs."""
    cols = STATIC + ['dt', 'sale_amount', 'hours_sale',
                     'hours_stock_status'] + EXOG
    df = pd.concat([pd.read_parquet(folder + name, columns=cols)
                    for name in ['train.parquet', 'eval.parquet']])
    df = df.sort_values(['store_id', 'product_id', 'dt'], ignore_index=True)
    df.insert(0, 'unique_id', df['store_id'].astype(str) + '_'
              + df['product_id'].astype(str))
    df.insert(1, 'ds', pd.to_datetime(df.pop('dt')))
    # Opening hours, 6:00 to 22:00: hourly sales and stock-out flags
    hourly = np.stack(df.pop('hours_sale').to_numpy())[:, 6:22]
    out = np.stack(df.pop('hours_stock_status').to_numpy())[:, 6:22] == 1
    df['stock_out'] = out.any(axis=1)
    # Hourly profiles from the in-stock days before the validation week,
    # so the weeks we test on don't help to recover their own demand
    use = (~df['stock_out'] & (df['ds'] < VALID_START)).to_numpy()
    profile = hourly_profile(hourly, use, df['unique_id'])
    demand = recover_demand(df['sale_amount'].to_numpy(), hourly, out,
                            profile)
    # A few values are -1e-16 from rounding: make them zero
    df['demand'] = np.maximum(demand, 0)
    return df


def hourly_profile(hourly, use, series):
    # Each product's share of the day's sales in each hour, from the days
    # in `use` (days in stock); products without such days get the
    # profile of all products
    codes, names = pd.factorize(series)
    sums = np.zeros((len(names), hourly.shape[1]))
    np.add.at(sums, codes[use], hourly[use])
    overall = hourly[use].sum(axis=0) / hourly[use].sum()
    totals = sums.sum(axis=1, keepdims=True)
    profile = np.where(totals > 0, sums / np.maximum(totals, 1e-9),
                       overall)
    return profile[codes]


def recover_demand(day_sales, hourly, out, profile, floor=0.2):
    # Share of a normal day's sales that falls in the in-stock hours
    share = (profile * ~out).sum(axis=1)
    seen = (hourly * ~out).sum(axis=1)
    # Opening hours: seen / share; night hours: as recorded
    night = day_sales - hourly.sum(axis=1)
    demand = night + seen / np.maximum(share, floor)
    return np.where(out.any(axis=1), demand, day_sales)
