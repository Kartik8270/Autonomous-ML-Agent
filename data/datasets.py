"""Dataset loaders shared by the API, worker, and local runner."""
from __future__ import annotations

import os

import pandas as pd
from sklearn.datasets import fetch_california_housing, load_diabetes, make_friedman1
from sklearn.utils import Bunch

_ABALONE_PATH = os.path.join(os.path.dirname(__file__), "abalone.csv")
_ABALONE_COLUMNS = [
    "sex", "length", "diameter", "height", "whole_weight",
    "shucked_weight", "viscera_weight", "shell_weight", "rings",
]


def load_abalone() -> Bunch:
    df = pd.read_csv(_ABALONE_PATH, header=None, names=_ABALONE_COLUMNS)
    df = pd.get_dummies(df, columns=["sex"], drop_first=True)
    target = df.pop("rings").to_numpy(dtype=float)
    return Bunch(data=df.to_numpy(dtype=float), target=target)


def load_friedman1() -> Bunch:
    data, target = make_friedman1(
        n_samples=2_000, n_features=10, noise=1.0, random_state=42
    )
    return Bunch(data=data, target=target)


DATASETS = {
    "california_housing": fetch_california_housing,
    "diabetes": load_diabetes,
    "abalone": load_abalone,
    "friedman1": load_friedman1,
}
