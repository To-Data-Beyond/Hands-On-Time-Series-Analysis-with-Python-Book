"""Chapter 2 exercise: a seasonal plot and a day-by-hour heatmap of the hourly bike rentals.

Run from this folder:  python solution.py   (saves the two plots as PNG files next to this script)
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# Load the hourly rentals and build a timestamp from the date and the hour
bikes = pd.read_csv('../../data/bike_sharing_hourly.csv', parse_dates=['dteday'])
bikes.index = bikes['dteday'] + pd.to_timedelta(bikes['hr'], unit='h')
rentals = bikes['cnt']

# Seasonal plot: average rentals per hour in each month, one line per year
monthly = rentals.resample('MS').mean()
seasonal = monthly.groupby([monthly.index.month, monthly.index.year]).mean().unstack()
ax = seasonal.plot()
ax.set(xlabel='Month', ylabel='Average rentals per hour')
plt.savefig('seasonal_plot.png', bbox_inches='tight')
plt.close()

# Heatmap: average rentals by day of the week (0 = Monday) and hour of the day
profile = rentals.groupby([rentals.index.day_of_week, rentals.index.hour]).mean().unstack()
ax = sns.heatmap(profile, cmap='Blues')
ax.set(xlabel='Hour of the day', ylabel='Day of the week')
plt.savefig('heatmap.png', bbox_inches='tight')
plt.close()

# The numbers behind the answer
working = rentals[bikes['workingday'] == 1].groupby(lambda t: t.hour).mean()
weekend = rentals[bikes['workingday'] == 0].groupby(lambda t: t.hour).mean()
print('Busiest hours on working days:', working.nlargest(3).index.tolist())
print('Busiest hours on weekends and holidays:', weekend.nlargest(3).index.tolist())
print('Average rentals per hour, working days vs weekends:',
      round(working.mean(), 1), round(weekend.mean(), 1))
