import tempfile
import unittest
from pathlib import Path

from src.data import make_synthetic, prepare_features
from src.model import ProjectModel
from src.train import load_config


class ModelTests(unittest.TestCase):
    def test_checkpoint_round_trip(self) -> None:
        config = load_config("configs/params.yaml")
        frame = make_synthetic(config["model"]["family"], 42)
        X, y, _ = prepare_features(frame, config)
        model = ProjectModel(config["model"]["family"], config["model"]).fit(X, y)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.joblib"
            model.save(path)
            restored = ProjectModel.load(path)
        self.assertEqual(model.predict(X[:5]).tolist(), restored.predict(X[:5]).tolist())


if __name__ == "__main__":
    unittest.main()
