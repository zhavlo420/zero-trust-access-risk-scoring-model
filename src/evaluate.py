from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from src.data import load_dataset, prepare_features, split_dataset
from src.model import ProjectModel
from src.train import load_config, seed_everything


def evaluate(config_path: str, seed: int | None = None) -> dict[str, Any]:
    config = load_config(config_path)
    seed = int(seed if seed is not None else config.get("seed", 42))
    seed_everything(seed)
    frame = load_dataset(config, seed)
    X, y, names = prepare_features(frame, config)
    split = split_dataset(X, y, config["training"]["test_size"], config["training"]["validation_size"], seed)
    _, _, X_test, _, _, y_test = split
    model = ProjectModel.load(config["training"]["checkpoint_path"])
    started = time.perf_counter()
    predictions = model.predict(X_test)
    elapsed = time.perf_counter() - started
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, predictions, average="binary", zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()
    metrics = {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else 0.0,
        "mean_latency_ms": float(elapsed * 1000 / max(len(X_test), 1)),
        "throughput_records_per_second": float(len(X_test) / elapsed) if elapsed else 0.0,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "failure_slices": {"missing_values": int(np.isnan(X_test.astype(float)).sum()) if config["model"]["family"] != "text" else 0},
        "sample_count": int(len(X_test)),
    }
    Path("artifacts").mkdir(exist_ok=True)
    Path(config["evaluation"]["metrics_path"]).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    samples = []
    for index in range(min(5, len(X_test))):
        samples.append({
            "input": X_test[index].tolist() if config["model"]["family"] != "text" else str(X_test[index]),
            "actual": int(y_test[index]),
            "predicted": int(predictions[index]),
        })
    Path(config["evaluation"]["samples_path"]).write_text(json.dumps(samples, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/params.yaml")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.config, args.seed), indent=2))


if __name__ == "__main__":
    main()
