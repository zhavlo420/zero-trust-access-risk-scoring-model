import unittest

from fastapi.testclient import TestClient

from src import serve


class ApiTests(unittest.TestCase):
    def test_contract_and_validation(self) -> None:
        with TestClient(serve.app) as client:
            health = client.get("/health")
            self.assertEqual(health.status_code, 200)
            invalid = client.post("/predict", json={})
            self.assertEqual(invalid.status_code, 422)


if __name__ == "__main__":
    unittest.main()
