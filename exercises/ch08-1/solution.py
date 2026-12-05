"""Chapter 8 exercise: the MLP forecaster with the MSE loss, and with two weeks of history.

Run from this folder:  python solution.py
"""
import copy

import holidays
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

# Hourly load, temperature and calendar, as in the chapter
load = pd.read_csv('../../data/fi_electricity_load.csv', parse_dates=['timestamp_utc'],
                   index_col='timestamp_utc')['load_mw'].resample('h').mean()
hourly = pd.DataFrame({'load': load.values}, index=load.index.tz_localize(None))
temperature = pd.read_csv('../../data/finland_temperature_hourly.csv', parse_dates=['timestamp_utc'],
                          index_col='timestamp_utc')
hourly['temperature'] = temperature.mean(axis=1).reindex(hourly.index).values
local_time = hourly.index.tz_localize('UTC').tz_convert('Europe/Helsinki')
hourly['dayofweek'] = local_time.dayofweek
finnish_holidays = holidays.Finland(years=range(2019, 2026))
hourly['holiday'] = [int(day in finnish_holidays) for day in local_time.date]

load_mw = hourly['load'].values
temp = hourly['temperature'].values
dayofweek = hourly['dayofweek'].values
holiday = hourly['holiday'].values
first_test = hourly.index.get_loc(pd.Timestamp('2025-11-05 23:00'))
load_mean, load_std = load_mw[:first_test].mean(), load_mw[:first_test].std()
temp_mean, temp_std = temp[:first_test].mean(), temp[:first_test].std()


class LoadWindows(Dataset):
    def __init__(self, origins, history):
        self.origins, self.history = origins, history

    def __len__(self):
        return len(self.origins)

    def __getitem__(self, i):
        t = self.origins[i]
        last = load_mw[t]
        inputs = np.concatenate([
            (load_mw[t - self.history + 1:t + 1] - last) / load_std,
            (temp[t + 1:t + 25] - temp_mean) / temp_std,
            np.eye(7)[dayofweek[t + 1]],
            [holiday[t + 1], (last - load_mean) / load_std]])
        target = (load_mw[t + 1:t + 25] - last) / load_std
        return torch.tensor(inputs, dtype=torch.float32), torch.tensor(target, dtype=torch.float32)


def experiment(name, history=168, loss_fn=nn.L1Loss(), seeds=range(5)):
    """Train 5 MLPs (as in the chapter) and print each test MAE and the MAE of their average."""
    origins = np.where(hourly.index.hour == 23)[0]
    # Each origin needs `history` hours before it; the 56 test days are the same in every experiment
    origins = origins[(origins >= max(history, 168) - 1) & (origins + 24 < len(hourly))]
    train_origins = origins[origins <= first_test - 24]
    test_origins = origins[origins >= first_test]
    n_valid = len(train_origins) // 10
    fit_loader = DataLoader(LoadWindows(train_origins[:-n_valid], history), batch_size=32, shuffle=True)
    valid_x, valid_y = next(iter(DataLoader(LoadWindows(train_origins[-n_valid:], history), batch_size=n_valid)))
    test_x, test_y = next(iter(DataLoader(LoadWindows(test_origins, history), batch_size=len(test_origins))))
    last_values = load_mw[test_origins].reshape(-1, 1)
    actual = test_y.numpy() * load_std + last_values
    forecasts = []
    for seed in seeds:
        torch.manual_seed(seed)
        model = nn.Sequential(nn.Linear(valid_x.shape[1], 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(),
                              nn.Linear(64, 24))
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        best_loss, waited = np.inf, 0
        for epoch in range(300):
            model.train()
            for batch_x, batch_y in fit_loader:
                optimizer.zero_grad()
                loss = loss_fn(model(batch_x), batch_y)
                loss.backward()
                optimizer.step()
            model.eval()
            with torch.no_grad():
                valid_loss = loss_fn(model(valid_x), valid_y).item()
            if valid_loss < best_loss:
                best_loss, best_weights, waited = valid_loss, copy.deepcopy(model.state_dict()), 0
            else:
                waited += 1
                if waited == 20:
                    break
        model.load_state_dict(best_weights)
        with torch.no_grad():
            forecasts.append(model(test_x).numpy() * load_std + last_values)
    maes = ['%.1f' % np.mean(np.abs(f - actual)) for f in forecasts]
    print('%-34s seeds: %s  average: %.1f MW' % (name, ', '.join(maes),
                                                 np.mean(np.abs(np.mean(forecasts, axis=0) - actual))))


if __name__ == '__main__':
    experiment('chapter model (L1 loss, 168 h)')
    experiment('(1) MSE loss', loss_fn=nn.MSELoss())
    experiment('(2) two weeks of history (336 h)', history=336)
