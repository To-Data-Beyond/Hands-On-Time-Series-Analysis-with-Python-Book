"""Chapter 12 exercise: does the FD001 RUL model work on FD003, whose engines
can also fail with a fan fault?"""
import lightgbm as lgb
import numpy as np
import pandas as pd

names = ['T2', 'T24', 'T30', 'T50', 'P2', 'P15', 'P30', 'Nf', 'Nc', 'epr',
         'Ps30', 'phi', 'NRf', 'NRc', 'BPR', 'farB', 'htBleed', 'Nf_dmd',
         'PCNfR_dmd', 'W31', 'W32']
columns = ['unit', 'cycle', 'setting1', 'setting2', 'setting3'] + names


def load(dataset):
    """Train and test engines of one C-MAPSS dataset, with the RUL"""
    path = '../../data/cmapss/'
    train = pd.read_csv(path + f'train_{dataset}.txt', sep=r'\s+',
                        header=None, names=columns)
    test = pd.read_csv(path + f'test_{dataset}.txt', sep=r'\s+',
                       header=None, names=columns)
    true_rul = pd.read_csv(path + f'RUL_{dataset}.txt', header=None)[0]
    train['rul'] = (train.groupby('unit')['cycle'].transform('max')
                    - train['cycle'])
    test['rul'] = (true_rul.values[test['unit'] - 1] - test['cycle']
                   + test.groupby('unit')['cycle'].transform('max'))
    return train, test


fd001_train, fd001_test = load('FD001')
fd003_train, fd003_test = load('FD003')
print('FD003: %d training engines, %d test engines'
      % (fd003_train['unit'].nunique(), fd003_test['unit'].nunique()))

# The chapter's 15 sensors, standardized with the FD001 training data
sensors = [name for name in names if fd001_train[name].std() >= 0.001]
mean, std = fd001_train[sensors].mean(), fd001_train[sensors].std()
window, cap = 30, 125
t = np.arange(window) - (window - 1) / 2


def window_features(data, last_only=False):
    """The chapter's 90 features of every 30-cycle window (or of the last
    window of each engine), and the RUL at the end of the window"""
    F, rul = [], []
    for unit, engine in data.groupby('unit'):
        values = ((engine[sensors] - mean) / std).to_numpy(np.float32)
        ends = [len(engine)] if last_only else range(window, len(engine) + 1)
        for end in ends:
            X = values[end - window:end]
            slope = (X * t[:, None]).sum(axis=0) / (t ** 2).sum()
            F.append(np.concatenate([X.mean(axis=0), X.std(axis=0), slope,
                                     X[-1], X.min(axis=0), X.max(axis=0)]))
            rul.append(engine['rul'].iloc[end - 1])
    return np.array(F), np.array(rul)


def fit(F, rul):
    model = lgb.LGBMRegressor(n_estimators=500, learning_rate=0.03,
                              num_leaves=15, min_child_samples=50,
                              n_jobs=1, verbose=-1, random_state=0)
    return model.fit(F, np.minimum(rul, cap))


def report(model, test, name):
    F, true = window_features(test, last_only=True)
    d = model.predict(F) - true
    rmse = np.sqrt(np.mean(d ** 2))
    score = np.sum(np.where(d < 0, np.exp(-d / 13), np.exp(d / 10)) - 1)
    # Mean error: above 0 = predictions too late on average
    print('%-34s RMSE %5.1f   score %5.0f   mean error %+5.1f'
          % (name, rmse, score, d.mean()))


F1, rul1 = window_features(fd001_train)
F3, rul3 = window_features(fd003_train)
model_001 = fit(F1, rul1)
model_003 = fit(F3, rul3)
model_both = fit(np.concatenate([F1, F3]), np.r_[rul1, rul3])
report(model_001, fd001_test, 'Trained on FD001, tested on FD001')
report(model_001, fd003_test, 'Trained on FD001, tested on FD003')
report(model_003, fd003_test, 'Trained on FD003, tested on FD003')
report(model_both, fd003_test, 'Trained on both, tested on FD003')
