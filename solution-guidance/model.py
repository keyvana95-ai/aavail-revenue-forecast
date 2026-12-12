import os
import re
import time
import joblib
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error
from cslib import fetch_ts, engineer_features
from logger import update_train_log, update_predict_log

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR = os.path.join(BASE_DIR, "..", "data", "cs-train")
MODEL_VERSION = 0.1
MODEL_VERSION_NOTE = "Ridge regression (alpha=10), previous_year feature dropped"

ALIASES = {"ireland": "eire", "uk": "united_kingdom", "great_britain": "united_kingdom"}


def _prepare(df, training=True):
    X, y, dates = engineer_features(df, training=training)
    X = X.drop(columns=["previous_year"])
    return X, y, dates


def _build():
    return Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=10))])


def _normalise(country):
    c = re.sub(r"\s+", "_", str(country).strip().lower())
    return ALIASES.get(c, c)


def _train_one(df, tag, test=False):
    start = time.time()
    X, y, dates = _prepare(df)

    tscv = TimeSeriesSplit(n_splits=3, test_size=60, gap=30)
    errors = []
    for tr, te in tscv.split(X):
        m = _build().fit(X.iloc[tr], y[tr])
        errors.append(np.sqrt(mean_squared_error(y[te], m.predict(X.iloc[te]))))
    rmse = float(np.mean(errors))

    model = _build().fit(X, y)
    prefix = "test" if test else "sl"
    version = str(MODEL_VERSION).replace(".", "_")
    path = os.path.join(MODEL_DIR, f"{prefix}-{tag}-{version}.joblib")
    joblib.dump({"model": model, "rmse": rmse}, path)

    runtime = round(time.time() - start, 2)
    update_train_log(tag, (str(dates[0]), str(dates[-1])), {"rmse": round(rmse)},
                     runtime, MODEL_VERSION, MODEL_VERSION_NOTE, test=test)
    print(f"... trained {tag}: cv rmse {rmse:,.0f}")


def model_train(data_dir=DATA_DIR, test=False):
    os.makedirs(MODEL_DIR, exist_ok=True)
    ts = fetch_ts(data_dir)
    for country, df in ts.items():
        if test and country not in ["all", "united_kingdom"]:
            continue
        _train_one(df, country, test=test)


def model_load(prefix="sl", data_dir=DATA_DIR):
    if not os.path.isdir(MODEL_DIR):
        raise Exception("No models folder found - train the models first")
    files = [f for f in os.listdir(MODEL_DIR) if f.startswith(prefix + "-")]
    if not files:
        raise Exception(f"No models with prefix '{prefix}' found - train the models first")
    all_models = {f.split("-")[1]: joblib.load(os.path.join(MODEL_DIR, f)) for f in files}

    all_data = {}
    for country, df in fetch_ts(data_dir).items():
        X, y, dates = _prepare(df, training=False)
        all_data[country] = {"X": X, "dates": np.array([str(d) for d in dates])}
    return all_data, all_models


def model_predict(country, year, month, day, all_data=None, all_models=None, test=False):
    start = time.time()
    if all_data is None or all_models is None:
        all_data, all_models = model_load(prefix="test" if test else "sl")

    country = _normalise(country)
    if country not in all_models:
        raise Exception(f"Model for country '{country}' not found")
    for v in (year, month, day):
        if not str(v).isdigit():
            raise Exception("Invalid year, month or day")

    target = f"{int(year)}-{int(month):02d}-{int(day):02d}"
    data = all_data[country]
    if target not in data["dates"]:
        raise Exception(f"Date {target} not in range {data['dates'][0]} to {data['dates'][-1]}")

    idx = np.where(data["dates"] == target)[0][0]
    query = data["X"].iloc[[idx]]
    entry = all_models[country]
    y_pred = float(entry["model"].predict(query)[0])
    margin = 1.96 * entry["rmse"]
    y_lower, y_upper = max(0.0, y_pred - margin), y_pred + margin

    runtime = round(time.time() - start, 4)
    update_predict_log(country, y_pred, y_lower, y_upper, target, runtime, MODEL_VERSION, test=test)
    return {"y_pred": y_pred, "y_lower": y_lower, "y_upper": y_upper}


if __name__ == "__main__":
    print("TRAINING MODELS")
    model_train()
    print("LOADING MODELS")
    all_data, all_models = model_load()
    print("... models loaded:", ", ".join(sorted(all_models)))
    print("TEST PREDICTION (all countries, 2019-05-15)")
    print(model_predict("all", "2019", "05", "15", all_data, all_models))
