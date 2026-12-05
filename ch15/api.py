"""Chapter 15: serve the order plan of each store and day."""
import os
from datetime import date

import pandas as pd
from fastapi import FastAPI, HTTPException

app = FastAPI(title='Store orders')
# The plan written by the notebook: one row per store, product and day
orders = pd.read_parquet(os.environ.get('ORDERS', 'orders.parquet'))


@app.get('/orders/{store_id}/{day}')
def store_orders(store_id: int, day: date):
    """What one store should receive on one day, largest orders first."""
    rows = orders[(orders['store_id'] == store_id)
                  & (orders['ds'] == day.isoformat())]
    if rows.empty:
        raise HTTPException(404, f'No orders for store {store_id} on {day}')
    rows = rows.sort_values('order', ascending=False)
    return {'store_id': store_id, 'day': day.isoformat(),
            'products': len(rows),
            'total_order': round(float(rows['order'].sum()), 1),
            'orders': rows[['product_id', 'forecast', 'order']]
            .round(2).to_dict('records')}
