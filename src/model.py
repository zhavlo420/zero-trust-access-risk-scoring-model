from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier


class ProjectModel:
    def __init__(self, family: str, params: dict[str, Any]) -> None:
        self.family = family
        seed = int(params.get("random_state", 42))
        if family == "text":
            self.model = Pipeline([
                ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
                ("classifier", LogisticRegression(max_iter=500, random_state=seed)),
            ])
        else:
            self.model = Pipeline([
                ("scale", StandardScaler()),
                ("classifier", RandomForestClassifier(
                    n_estimators=int(params.get("n_estimators", 180)),
                    max_depth=params.get("max_depth"),
                    random_state=seed,
                    n_jobs=-1,
                )),
            ])

    def fit(self, X: Any, y: np.ndarray) -> "ProjectModel":
        self.model.fit(X, y)
        return self

    def predict(self, X: Any) -> np.ndarray:
        return self.model.predict(X).astype(int)

    def predict_proba(self, X: Any) -> np.ndarray:
        return self.model.predict_proba(X)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"family": self.family, "model": self.model}, path)

    @classmethod
    def load(cls, path: str | Path) -> "ProjectModel":
        payload = joblib.load(path)
        instance = cls(payload["family"], {})
        instance.model = payload["model"]
        return instance
