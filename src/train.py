from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.data import load_dataset, prepare_features, split_dataset
from src.model import ProjectModel


def load_config(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a mapping.")
    return config


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def train(config_path: str, seed: int | None = None) -> dict[str, Any]:
    config = load_config(config_path)
    seed = int(seed if seed is not None else config.get("seed", 42))
    seed_everything(seed)
    config["model"]["random_state"] = seed
    frame = load_dataset(config, seed)
    X, y, names = prepare_features(frame, config)
    split = split_dataset(
        X, y,
        float(config["training"]["test_size"]),
        float(config["training"]["validation_size"]),
        seed,
    )
    X_train, X_validation, X_test, y_train, y_validation, y_test = split
    model = ProjectModel(config["model"]["family"], config["model"]).fit(X_train, y_train)
    model.save(config["training"]["checkpoint_path"])
    summary = {
        "seed": seed,
        "feature_names": names,
        "train_shape": [len(X_train), X_train.shape[1] if getattr(X_train, "ndim", 1) > 1 else 1],
        "validation_shape": [len(X_validation), X_validation.shape[1] if getattr(X_validation, "ndim", 1) > 1 else 1],
        "test_shape": [len(X_test), X_test.shape[1] if getattr(X_test, "ndim", 1) > 1 else 1],
        "checkpoint": config["training"]["checkpoint_path"],
    }
    Path("artifacts").mkdir(exist_ok=True)
    Path("artifacts/train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/params.yaml")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    print(json.dumps(train(args.config, args.seed), indent=2))


if __name__ == "__main__":
    main()
