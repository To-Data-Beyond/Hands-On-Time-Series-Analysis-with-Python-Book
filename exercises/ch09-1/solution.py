"""Chapter 9 exercise: the daily Transformer without positional encoding, and with one encoder block.

Run from this folder:  python solution.py
"""
import copy

import holidays
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

# Data and windows, as in the chapter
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
origins = np.where(hourly.index.hour == 23)[0]
origins = origins[(origins >= 167) & (origins + 24 < len(hourly))]
first_test = hourly.index.get_loc(pd.Timestamp('2025-11-05 23:00'))
train_origins = origins[origins <= first_test - 24]
test_origins = origins[origins >= first_test]
load_mean, load_std = load_mw[:first_test].mean(), load_mw[:first_test].std()
temp_mean, temp_std = temp[:first_test].mean(), temp[:first_test].std()


class LoadSequences(Dataset):
    def __init__(self, origins):
        self.origins = origins

    def __len__(self):
        return len(self.origins)

    def __getitem__(self, i):
        t = self.origins[i]
        last = load_mw[t]
        past = np.stack([(load_mw[t - 167:t + 1] - last) / load_std,
                         (temp[t - 167:t + 1] - temp_mean) / temp_std])
        future = np.concatenate([(temp[t + 1:t + 25] - temp_mean) / temp_std,
                                 np.eye(7)[dayofweek[t + 1]],
                                 [holiday[t + 1], (last - load_mean) / load_std]])
        target = (load_mw[t + 1:t + 25] - last) / load_std
        return (torch.tensor(past, dtype=torch.float32), torch.tensor(future, dtype=torch.float32),
                torch.tensor(target, dtype=torch.float32))


n_valid = len(train_origins) // 10
fit_loader = DataLoader(LoadSequences(train_origins[:-n_valid]), batch_size=32, shuffle=True)
valid_past, valid_future, valid_y = next(iter(DataLoader(LoadSequences(train_origins[-n_valid:]),
                                                         batch_size=n_valid)))
test_past, test_future, test_y = next(iter(DataLoader(LoadSequences(test_origins), batch_size=len(test_origins))))
last_values = load_mw[test_origins].reshape(-1, 1)
actual = test_y.numpy() * load_std + last_values


class Forecaster(nn.Module):
    def __init__(self, body):
        super().__init__()
        self.body = body
        with torch.no_grad():
            n_features = body(torch.zeros(1, 2, 168)).shape[1]
        self.head = nn.Sequential(nn.Linear(n_features + 33, 64), nn.ReLU(), nn.Linear(64, 24))

    def forward(self, past, future):
        return self.head(torch.cat([self.body(past), future], dim=1))


def by_day(past):
    batch = past.shape[0]
    return past.reshape(batch, 2, 7, 24).permute(0, 2, 1, 3).reshape(batch, 7, 48)


class EncoderBlock(nn.Module):
    def __init__(self, d_model=32, num_heads=4, d_feedforward=64):
        super().__init__()
        self.attention = nn.MultiheadAttention(d_model, num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.feedforward = nn.Sequential(nn.Linear(d_model, d_feedforward), nn.ReLU(),
                                         nn.Linear(d_feedforward, d_model))
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x):
        attended, self.weights = self.attention(x, x, x)
        x = self.norm1(x + attended)
        return self.norm2(x + self.feedforward(x))


class DailyTransformerBody(nn.Module):
    def __init__(self, d_model=32, num_blocks=2, positions=True):
        super().__init__()
        self.embedding = nn.Linear(48, d_model)
        # Without positions, the positional encoding is a fixed zero: attention can't tell the days apart
        position = 0.1 * torch.randn(7, d_model) if positions else torch.zeros(7, d_model)
        self.position = nn.Parameter(position, requires_grad=positions)
        self.blocks = nn.Sequential(*[EncoderBlock(d_model) for _ in range(num_blocks)])

    def forward(self, past):
        return self.blocks(self.embedding(by_day(past)) + self.position)[:, -1]
def train_network(make_model, seed, patience=20, max_epochs=300):
    torch.manual_seed(seed)
    model = make_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.L1Loss()
    best_loss, waited = np.inf, 0
    for epoch in range(max_epochs):
        model.train() # dropout on
        for past, future, target in fit_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(past, future), target)
            loss.backward()
            optimizer.step()
        model.eval() # dropout off
        with torch.no_grad():
            valid_loss = loss_fn(model(valid_past, valid_future), valid_y).item()
        if valid_loss < best_loss:
            best_loss, best_weights, waited = valid_loss, copy.deepcopy(model.state_dict()), 0
        else:
            waited += 1
            if waited == patience:
                break
    model.load_state_dict(best_weights)
    return model, best_loss


if __name__ == '__main__':
    variants = [('2 blocks, positions (chapter)', lambda: Forecaster(DailyTransformerBody())),
                ('2 blocks, no positions', lambda: Forecaster(DailyTransformerBody(positions=False))),
                ('1 block, positions', lambda: Forecaster(DailyTransformerBody(num_blocks=1)))]
    for name, make_model in variants:
        forecasts, valid_maes = [], []
        for seed in range(5):
            model, valid_loss = train_network(make_model, seed)
            with torch.no_grad():
                forecasts.append(model(test_past, test_future).numpy() * load_std + last_values)
            valid_maes.append(valid_loss * load_std)
        print('%-30s validation MAE %.1f MW, test MAE of the average %.1f MW'
              % (name + ':', np.mean(valid_maes), np.mean(np.abs(np.mean(forecasts, axis=0) - actual))))
