import unittest

from src.data import make_synthetic, prepare_features
from src.train import load_config


class DataTests(unittest.TestCase):
    def test_shape_and_schema(self) -> None:
        config = load_config("configs/params.yaml")
        frame = make_synthetic(config["model"]["family"], 42)
        X, y, names = prepare_features(frame, config)
        self.assertEqual(len(X), len(y))
        self.assertGreater(len(y), 10)
        self.assertGreater(len(names), 0)

    def test_missing_label_is_rejected(self) -> None:
        config = load_config("configs/params.yaml")
        frame = make_synthetic(config["model"]["family"], 42).drop(columns=["label"])
        with self.assertRaises(ValueError):
            prepare_features(frame, config)


if __name__ == "__main__":
    unittest.main()
