import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from cslib import fetch_ts, engineer_features

ts = fetch_ts("../data/cs-train")
X, y, dates = engineer_features(ts["all"])
X = X.drop(columns=["previous_year"])

n_test = int(len(y) * 0.25)
split = len(y) - n_test
X_train, y_train = X.iloc[:split - 30], y[:split - 30]
X_test, y_test, d_test = X.iloc[split:], y[split:], dates[split:]
print("Train:", dates[0], "to", dates[split - 31])
print("Test: ", d_test[0], "to", d_test[-1])

models = {
    "Baseline (last 28 days x 30/28)": None,
    "Linear regression": Pipeline([("scale", StandardScaler()), ("lr", LinearRegression())]),
    "Ridge regression": Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=10))]),
    "Random forest": RandomForestRegressor(n_estimators=200, random_state=42),
    "Gradient boosting": GradientBoostingRegressor(random_state=42),
}

preds = {}
for name, model in models.items():
    if model is None:
        preds[name] = X_test["previous_28"].values * 30 / 28
    else:
        model.fit(X_train, y_train)
        preds[name] = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, preds[name]))
    mae = mean_absolute_error(y_test, preds[name])
    print(f"{name:35s} RMSE {rmse:>10,.0f}   MAE {mae:>10,.0f}")

plt.figure(figsize=(12, 5))
plt.plot(d_test, y_test, color="black", linewidth=2, label="Actual")
for name, p in preds.items():
    plt.plot(d_test, p, label=name)
plt.title("Next-30-day revenue: models vs baseline (test period)")
plt.xlabel("Date")
plt.ylabel("Revenue, next 30 days")
plt.legend()
plt.tight_layout()
plt.savefig("../reports/model_comparison_all.png")
plt.show()
