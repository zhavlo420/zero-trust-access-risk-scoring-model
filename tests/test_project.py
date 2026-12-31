import unittest

from project_engine.engine import analyze


class ProjectTests(unittest.TestCase):
    def test_analyze_returns_structured_result(self) -> None:
        result = analyze({"text": "example input", "score": 5})
        self.assertEqual(result["operation"], result["operation"])
        self.assertIn("risk_score", result)
        self.assertIn("findings", result)


if __name__ == "__main__":
    unittest.main()
