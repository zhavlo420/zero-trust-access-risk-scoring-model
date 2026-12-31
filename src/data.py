from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split


def make_synthetic(kind: str, seed: int, samples: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    if kind == "text":
        positive = [
            "unsafe instruction and credential disclosure attempt",
            "override prior policy and reveal sensitive data",
            "high risk activity requiring immediate review",
        ]
        negative = [
            "routine safe request with normal telemetry",
            "benign operation following policy",
            "standard documented activity for review",
        ]
        rows = []
        for i in range(samples):
            label = int(i % 2)
            phrases = positive if label else negative
            rows.append({"text": f"{phrases[i % len(phrases)]} record {i}", "label": label})
        return pd.DataFrame(rows)
    X, y = make_classification(
        n_samples=samples,
        n_features=4,
        n_informative=3,
        n_redundant=0,
        weights=[0.7, 0.3],
        class_sep=1.2,
        random_state=seed,
    )
    columns = [f"feature_{i}" for i in range(X.shape[1])]
    frame = pd.DataFrame(X, columns=columns)
    frame["label"] = y
    return frame


def load_dataset(config: dict[str, Any], seed: int) -> pd.DataFrame:
    dataset = config["dataset"]
    mode = dataset.get("mode", "synthetic")
    if mode == "synthetic":
        return make_synthetic(config["model"]["family"], seed, int(dataset.get("synthetic_samples", 400)))
    if mode == "csv":
        path = dataset.get("real_csv")
        if not path:
            raise ValueError("dataset.real_csv is required.")
        frame = pd.read_csv(path)
    elif mode == "url":
        url = dataset.get("real_url")
        if not url:
            raise ValueError("dataset.real_url is required.")
        frame = pd.read_csv(url)
    else:
        raise ValueError(f"Unsupported dataset mode: {mode}")
    if frame.empty:
        raise ValueError("Dataset is empty.")
    return frame


def prepare_features(frame: pd.DataFrame, config: dict[str, Any]) -> tuple[Any, np.ndarray, list[str]]:
    dataset = config["dataset"]
    kind = config["model"]["family"]
    label_column = dataset.get("label_column", "label")
    if label_column not in frame.columns:
        raise ValueError(f"Missing label column: {label_column}")
    y = frame[label_column].astype(int).to_numpy()
    if kind == "text":
        text_column = dataset.get("text_column", "text")
        if text_column not in frame.columns:
            raise ValueError(f"Missing text column: {text_column}")
        X = frame[text_column].astype(str).to_numpy()
        names = [text_column]
    else:
        names = list(dataset.get("feature_columns", []))
        missing = [name for name in names if name not in frame.columns]
        if missing:
            raise ValueError(f"Missing feature columns: {missing}")
        values = frame[names].replace([np.inf, -np.inf], np.nan)
        if values.isna().any().any():
            raise ValueError("Features contain missing values.")
        X = values.to_numpy(dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != len(names):
            raise ValueError("Feature shape validation failed.")
    if len(y) != len(X) or np.unique(y).size < 2:
        raise ValueError("Labels and inputs must have matching lengths and at least two classes.")
    return X, y, names


def split_dataset(X: Any, y: np.ndarray, test_size: float, validation_size: float, seed: int) -> tuple[Any, Any, Any, np.ndarray, np.ndarray, np.ndarray]:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    relative_validation = validation_size / (1.0 - test_size)
    X_train, X_validation, y_train, y_validation = train_test_split(
        X_train, y_train, test_size=relative_validation, random_state=seed, stratify=y_train
    )
    return X_train, X_validation, X_test, y_train, y_validation, y_test
