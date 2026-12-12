import os
import csv
import time
import uuid
from datetime import date

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(BASE_DIR, "logs")

TRAIN_HEADER = ["unique_id", "timestamp", "tag", "start_date", "end_date",
                "metrics", "model_version", "model_version_note", "runtime"]
PREDICT_HEADER = ["unique_id", "timestamp", "country", "target_date",
                  "y_pred", "y_lower", "y_upper", "model_version", "runtime"]


def _log_path(kind, test=False):
    os.makedirs(LOG_DIR, exist_ok=True)
    today = date.today()
    prefix = "test-" if test else ""
    return os.path.join(LOG_DIR, f"{prefix}{kind}-{today.year}-{today.month:02d}.log")


def _write(path, header, row):
    new_file = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(header)
        writer.writerow(row)


def update_train_log(tag, dates, metrics, runtime, model_version, model_version_note, test=False):
    row = [uuid.uuid4(), time.time(), tag, dates[0], dates[1],
           metrics, model_version, model_version_note, runtime]
    _write(_log_path("train", test), TRAIN_HEADER, row)


def update_predict_log(country, y_pred, y_lower, y_upper, target_date, runtime, model_version, test=False):
    row = [uuid.uuid4(), time.time(), country, target_date,
           y_pred, y_lower, y_upper, model_version, runtime]
    _write(_log_path("predict", test), PREDICT_HEADER, row)
