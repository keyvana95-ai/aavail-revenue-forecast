import os
import sys
import csv
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from logger import update_train_log, update_predict_log, _log_path


class LoggerTest(unittest.TestCase):

    def _last_row(self, path):
        with open(path) as f:
            return list(csv.reader(f))[-1]

    def test_01_train_log(self):
        path = _log_path("train", test=True)
        update_train_log("all", ("2017-11-29", "2019-07-31"), {"rmse": 123}, 0.5, 0.1, "unit test", test=True)
        self.assertTrue(os.path.exists(path))
        row = self._last_row(path)
        self.assertEqual(row[2], "all")
        self.assertIn("unit test", row)

    def test_02_predict_log(self):
        path = _log_path("predict", test=True)
        update_predict_log("all", 1000.0, 900.0, 1100.0, "2019-05-15", 0.01, 0.1, test=True)
        self.assertTrue(os.path.exists(path))
        row = self._last_row(path)
        self.assertEqual(row[2], "all")
        self.assertEqual(row[3], "2019-05-15")

    def test_03_test_logs_are_separate(self):
        self.assertTrue(os.path.basename(_log_path("train", test=True)).startswith("test-"))
        self.assertFalse(os.path.basename(_log_path("train", test=False)).startswith("test-"))


if __name__ == "__main__":
    unittest.main()
