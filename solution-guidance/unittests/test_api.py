import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app import app
from logger import _log_path


class ApiTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.client = app.test_client()

    def test_01_home(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)

    def test_02_train(self):
        r = self.client.post("/train", json={"mode": "test"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.get_json()["status"], "trained")

    def test_03_predict_all_countries(self):
        r = self.client.get("/predict?country=all&year=2019&month=05&day=15&mode=test")
        self.assertEqual(r.status_code, 200)
        self.assertIn("y_pred", r.get_json())

    def test_04_predict_one_country(self):
        r = self.client.get("/predict?country=united_kingdom&year=2019&month=05&day=15&mode=test")
        self.assertEqual(r.status_code, 200)
        self.assertIn("y_pred", r.get_json())

    def test_05_predict_missing_parameter(self):
        r = self.client.get("/predict?country=all&year=2019&mode=test")
        self.assertEqual(r.status_code, 400)

    def test_06_predict_unknown_country(self):
        r = self.client.get("/predict?country=atlantis&year=2019&month=05&day=15&mode=test")
        self.assertEqual(r.status_code, 400)

    def test_07_logs(self):
        name = os.path.basename(_log_path("predict", test=True))
        r = self.client.get(f"/logs/{name}")
        self.assertEqual(r.status_code, 200)

    def test_08_missing_log(self):
        r = self.client.get("/logs/does-not-exist.log")
        self.assertEqual(r.status_code, 404)


if __name__ == "__main__":
    unittest.main()
