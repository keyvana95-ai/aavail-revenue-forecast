import numpy as np
from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
from cslib import fetch_ts, engineer_features

ts = fetch_ts("../data/cs-train")
X, y, dates = engineer_features(ts["all"])
X = X.drop(columns=["previous_year"])

models = {
    "Baseline (last 28 days x 30/28)": None,
    "Linear regression": Pipeline([("scale", StandardScaler()), ("lr", LinearRegression())]),
    "Ridge regression": Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=10))]),
    "Random forest": RandomForestRegressor(n_estimators=200, random_state=42),
    "Gradient boosting": GradientBoostingRegressor(random_state=42),
}

tscv = TimeSeriesSplit(n_splits=5, test_size=60, gap=30)
results = {name: [] for name in models}

for train_idx, test_idx in tscv.split(X):
    X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
    y_tr, y_te = y[train_idx], y[test_idx]
    print("Test window:", dates[test_idx[0]], "to", dates[test_idx[-1]])
    for name, model in models.items():
        if model is None:
            p = X_te["previous_28"].values * 30 / 28
        else:
            model.fit(X_tr, y_tr)
            p = model.predict(X_te)
        results[name].append(np.sqrt(mean_squared_error(y_te, p)))

print()
for name, r in results.items():
    folds = ", ".join(f"{v:,.0f}" for v in r)
    print(f"{name:35s} mean RMSE {np.mean(r):>9,.0f}   per window: {folds}")

