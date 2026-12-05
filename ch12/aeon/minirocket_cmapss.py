import time
import numpy as np
import pandas as pd
from aeon.classification.convolution_based import MiniRocketClassifier
from aeon.transformations.collection.convolution_based import MiniRocket
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
# FD001 and the windows of the chapter
names = ['T2', 'T24', 'T30', 'T50', 'P2', 'P15', 'P30', 'Nf', 'Nc', 'epr',
         'Ps30', 'phi', 'NRf', 'NRc', 'BPR', 'farB', 'htBleed', 'Nf_dmd',
         'PCNfR_dmd', 'W31', 'W32']
columns = ['unit', 'cycle', 'setting1', 'setting2', 'setting3'] + names

def read(name):
    return pd.read_csv('../../data/cmapss/' + name, sep=r'\s+',
                       header=None, names=columns)

train, test = read('train_FD001.txt'), read('test_FD001.txt')
true_rul = pd.read_csv('../../data/cmapss/RUL_FD001.txt', header=None)[0]
train['rul'] = (train.groupby('unit')['cycle'].transform('max')
                - train['cycle'])
test['rul'] = (true_rul.values[test['unit'] - 1] - test['cycle']
               + test.groupby('unit')['cycle'].transform('max'))
sensors = [name for name in names if train[name].std() >= 0.001]
mean, std = train[sensors].mean(), train[sensors].std()

def make_windows(data, window=30, horizon=30):
    X, labels = [], []
    for unit, engine in data.groupby('unit'):
        values = ((engine[sensors] - mean) / std).to_numpy(np.float32)
        for end in range(window, len(engine) + 1):
            X.append(values[end - window:end].T)  # (sensors, cycles)
            labels.append(int(engine['rul'].iloc[end - 1] <= horizon))
    return np.stack(X), np.array(labels)

X_train, y_train = make_windows(train)
X_test, y_test = make_windows(test)
print('aeon input:', X_train.shape)
# 1. The ready-made classifier: MiniRocket + a ridge classifier
start = time.time()
warning = MiniRocketClassifier(random_state=0).fit(X_train, y_train) \
    .predict(X_test)
print('MiniRocketClassifier   recall %.3f   false alarms %.4f   (%.0f s)'
      % (warning[y_test == 1].mean(), warning[y_test == 0].mean(),
         time.time() - start))
# 2. The MiniRocket features + a logistic regression
start = time.time()
minirocket = MiniRocket(random_state=0)
M_train = minirocket.fit_transform(X_train)
M_test = minirocket.transform(X_test)
logistic = make_pipeline(StandardScaler(),
                         LogisticRegression(C=0.01, max_iter=3000))
p = logistic.fit(M_train, y_train).predict_proba(M_test)[:, 1]
print('MiniRocket + logistic  recall %.3f   false alarms %.4f   (%.0f s)'
      % ((p > 0.5)[y_test == 1].mean(), (p > 0.5)[y_test == 0].mean(),
         time.time() - start))
print('Features: %d, AP %.3f' % (M_train.shape[1],
                                 average_precision_score(y_test, p)))
