import os
import re
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error
from cslib import fetch_data, convert_to_ts
from model import MODEL_DIR, BASE_DIR, _prepare

TRAIN_DIR = os.path.join(BASE_DIR, "..", "data", "cs-train")
PROD_DIR = os.path.join(BASE_DIR, "..", "data", "cs-production")
REPORT_DIR = os.path.join(BASE_DIR, "..", "reports")
PROD_START = np.datetime64("2019-08-01")

print("... loading training and production data")
df = pd.concat([fetch_data(TRAIN_DIR), fetch_data(PROD_DIR)], ignore_index=True)
df = df.sort_values("invoice_date").reset_index(drop=True)
names = {re.sub(r"\s+", "_", c.lower()): c for c in df["country"].unique()}

models = {f.split("-")[1]: joblib.load(os.path.join(MODEL_DIR, f))
          for f in os.listdir(MODEL_DIR) if f.startswith("sl-")}

rows = []
for tag, entry in sorted(models.items()):
    ts = convert_to_ts(df) if tag == "all" else convert_to_ts(df, country=names[tag])
    X, y, dates = _prepare(ts, training=True)
    prod = dates >= PROD_START
    if prod.sum() == 0:
        continue

    X_p, y_p, d_p = X[prod], y[prod], dates[prod]
    pred = entry["model"].predict(X_p)
    base = X_p["previous_28"].values * 30 / 28
    margin = 1.96 * entry["rmse"]
    inside = np.mean((y_p >= pred - margin) & (y_p <= pred + margin))

    hist = X[~prod]
    rev_change = X_p["previous_28"].mean() / hist["previous_28"].mean() - 1
    views_change = X_p["recent_views"].mean() / hist["recent_views"].mean() - 1

    rows.append({
        "country": tag,
        "days": int(prod.sum()),
        "model_rmse": round(np.sqrt(mean_squared_error(y_p, pred))),
        "baseline_rmse": round(np.sqrt(mean_squared_error(y_p, base))),
        "model_mae": round(mean_absolute_error(y_p, pred)),
        "error_pct_of_revenue": round(100 * mean_absolute_error(y_p, pred) / y_p.mean(), 1),
        "inside_range_pct": round(100 * inside, 1),
        "revenue_drift_pct": round(100 * rev_change, 1),
        "views_drift_pct": round(100 * views_change, 1),
    })

    if tag == "all":
        plt.figure(figsize=(12, 5))
        plt.fill_between(d_p, pred - margin, pred + margin, alpha=0.2, label="Model 95% range")
        plt.plot(d_p, y_p, color="black", linewidth=2, label="Actual")
        plt.plot(d_p, pred, label="Model (Ridge)")
        plt.plot(d_p, base, linestyle="--", label="Baseline")
        plt.title("Production monitoring: next-30-day revenue, all countries (Aug-Dec 2019)")
        plt.xlabel("Date")
        plt.ylabel("Revenue, next 30 days")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(REPORT_DIR, "monitoring_all.png"))
        plt.close()

summary = pd.DataFrame(rows)
summary.to_csv(os.path.join(REPORT_DIR, "monitoring_summary.csv"), index=False)
pd.set_option("display.width", 200)
print(summary.to_string(index=False))
