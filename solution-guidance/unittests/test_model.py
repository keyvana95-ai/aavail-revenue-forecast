import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import model_train, model_load, model_predict, MODEL_DIR


class ModelTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        model_train(test=True)
        cls.all_data, cls.all_models = model_load(prefix="test")

    def test_01_train_saves_test_models(self):
        files = os.listdir(MODEL_DIR)
        self.assertTrue(any(f.startswith("test-all-") for f in files))
        self.assertTrue(any(f.startswith("test-united_kingdom-") for f in files))

    def test_02_load(self):
        self.assertIn("all", self.all_models)
        self.assertTrue(hasattr(self.all_models["all"]["model"], "predict"))

    def test_03_predict_all(self):
        r = model_predict("all", "2019", "05", "15", self.all_data, self.all_models, test=True)
        self.assertLessEqual(r["y_lower"], r["y_pred"])
        self.assertLessEqual(r["y_pred"], r["y_upper"])

    def test_04_predict_country_alias(self):
        r = model_predict("UK", "2019", "05", "15", self.all_data, self.all_models, test=True)
        self.assertIn("y_pred", r)

    def test_05_unknown_country_fails(self):
        with self.assertRaises(Exception):
            model_predict("atlantis", "2019", "05", "15", self.all_data, self.all_models, test=True)

    def test_06_date_out_of_range_fails(self):
        with self.assertRaises(Exception):
            model_predict("all", "2030", "01", "01", self.all_data, self.all_models, test=True)


if __name__ == "__main__":
    unittest.main()
