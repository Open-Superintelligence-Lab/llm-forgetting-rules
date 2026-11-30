"""Copy this file to start a new formula, then score it:

    cp formulas/template.py formulas/my_idea.py
    python3 score.py formulas/my_idea.py

Change fit() and predict(). Keep CONSTANTS equal to the number of values fit() learns.
predict() sees only the setting columns listed in forgetting.SETTINGS (known before training).
The most useful one is row["lr"]: the learning rate at every step after the facts. sum(row["lr"]) is S.
"""
import numpy as np
from scipy.optimize import least_squares

CONSTANTS = 2


def features(row):
    return np.array([1.0, np.log(row["width"])])


def fit(rows, y):
    X = np.array([features(r) for r in rows])
    y = np.array(y)
    res = least_squares(lambda th: X @ th - y, np.zeros(X.shape[1]))
    return res.x


def predict(params, row):
    return float(features(row) @ params)
