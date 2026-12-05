"""Serve the stored forecasts over HTTP.
    uvicorn api:app --port 8000
"""
import os
import sqlite3
from datetime import date

from fastapi import FastAPI, HTTPException

DB = os.environ.get('FORECAST_DB', 'forecasts.db')
app = FastAPI(title='Finland load forecast')


def query(sql, *params):
    with sqlite3.connect(f'file:{DB}?mode=ro', uri=True) as con:
        con.row_factory = sqlite3.Row
        return [dict(row) for row in con.execute(sql, params)]


@app.get('/health')
def health():
    """When the job last ran, and how many forecasts are stored"""
    return query('SELECT MAX(issued_at) AS last_run, '
                 'COUNT(*) AS hours FROM forecasts')[0]


@app.get('/forecast/{day}')
def forecast(day: date):
    """The latest forecast of the 24 hours (UTC) of a day"""
    rows = query('SELECT ds, load_mw, model, issued_at FROM forecasts '
                 'WHERE date(ds) = ? AND issued_at = (SELECT MAX(issued_at)'
                 ' FROM forecasts WHERE date(ds) = ?) ORDER BY ds',
                 str(day), str(day))
    if not rows:
        raise HTTPException(status_code=404,
                            detail=f'no forecast for {day}')
    return {'day': str(day), 'model': rows[0]['model'],
            'issued_at': rows[0]['issued_at'],
            'load_mw': [row['load_mw'] for row in rows]}
