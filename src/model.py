"""Step 3 (T4, FR-02): baselines + ML models, time-based split, experiment log, error analysis."""
import datetime as dt
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
SEED = 42
TEST_DAYS = 90

# ---------------------------------------------------------------- load
df = pd.read_csv("data/clean_ledger.csv", parse_dates=["service_date"])
gt = pd.read_csv("data/ground_truth_demand.csv", parse_dates=["service_date"])[
    ["service_date", "meal_slot", "item_id", "true_demand"]]
df = df.merge(gt, on=["service_date", "meal_slot", "item_id"], how="left")   # validation only, NOT a feature

# unusual closure days distort demand -> excluded (manager override in the app handles them)
df = df[df["unusual_closure_flag"] == 0].copy()
df = df.sort_values(["item_id", "service_date"]).reset_index(drop=True)

# ---------------------------------------------------------------- features (past information only)
df["dow"] = df["service_date"].dt.dayofweek
df["month"] = df["service_date"].dt.month
g = df.groupby("item_id")["units_sold"]
df["lag1"] = g.shift(1)
df["roll4"] = g.transform(lambda s: s.shift(1).rolling(4, min_periods=1).mean())
df["roll14"] = g.transform(lambda s: s.shift(1).rolling(14, min_periods=3).mean())
df["lag_same_dow"] = df.groupby(["item_id", "dow"])["units_sold"].shift(1)
df["roll4_daytype"] = df.groupby(["item_id", "day_type"])["units_sold"].transform(
    lambda s: s.shift(1).rolling(4, min_periods=1).mean())
df["lag1_censored"] = df.groupby("item_id")["censored"].shift(1)
for c in ["item_id", "meal_slot", "day_type"]:
    df[c] = df[c].astype("category")

CAT = ["item_id", "day_type"]
NUM = ["dow", "month", "event_flag", "rain_mm", "temp_c", "lag1", "roll4", "roll14", "lag_same_dow",
       "roll4_daytype", "lag1_censored"]
FEATURES = CAT + NUM

# ---------------------------------------------------------------- time-based split
cutoff = df["service_date"].max() - pd.Timedelta(days=TEST_DAYS)
train = df[df["service_date"] <= cutoff]
test = df[df["service_date"] > cutoff].copy()
print(f"Train: {train['service_date'].min().date()} to {cutoff.date()} ({len(train)} rows)")
print(f"Test : {test['service_date'].min().date()} to {test['service_date'].max().date()} ({len(test)} rows)")

# ---------------------------------------------------------------- models
preds = {}

# Baseline 1: seasonal mean of past sales by item / day type / weekday
b1 = train.groupby(["item_id", "day_type", "dow"], observed=True)["units_sold"].mean().rename("p")
fallback = train.groupby("item_id", observed=True)["units_sold"].mean()
p = test.join(b1, on=["item_id", "day_type", "dow"])["p"]
preds["B1 seasonal mean"] = p.fillna(test["item_id"].map(fallback).astype(float)).values

# Baseline 2: rolling mean of the last 4 sales of the same item and day type (manager-style)
p = test["roll4_daytype"].copy()
preds["B2 rolling mean (4)"] = p.fillna(pd.Series(preds["B1 seasonal mean"], index=test.index)).values

# ML 1: Poisson regression (interpretable, count data)
pre = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM)])
glm = Pipeline([("pre", pre), ("m", PoissonRegressor(alpha=1e-3, max_iter=2000))])
glm.fit(train[FEATURES], train["units_sold"])
preds["M1 Poisson regression"] = np.clip(glm.predict(test[FEATURES]), 0, None)

# ML 2: gradient boosting with Poisson loss
GBM_PARAMS = dict(loss="poisson", max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                  categorical_features="from_dtype", random_state=SEED)
gbm = HistGradientBoostingRegressor(**GBM_PARAMS)
gbm.fit(train[FEATURES], train["units_sold"])
preds["M2 Gradient boosting"] = np.clip(gbm.predict(test[FEATURES]), 0, None)


# ---------------------------------------------------------------- metrics
def metrics(y, p):
    e = p - y
    return dict(MAE=np.abs(e).mean(), WAPE_pct=np.abs(e).sum() / y.sum() * 100, Bias=e.mean())


unc = (test["censored"] == 0).values
rows = []
for name, p in preds.items():
    a = metrics(test["units_sold"].values, p)                    # vs observed sales (censored)
    b = metrics(test["units_sold"].values[unc], p[unc])          # only rows NOT sold out (sales = true demand)
    c = metrics(test["true_demand"].values, p)                   # synthetic-only check vs true demand
    rows.append({"model": name, "MAE_observed": a["MAE"], "MAE_uncensored_rows": b["MAE"],
                 "MAE_true_demand": c["MAE"], "WAPE_true_demand_pct": c["WAPE_pct"], "Bias_true_demand": c["Bias"]})
res = pd.DataFrame(rows).round(2)
print("\n=== Results on the last 90 days ===")
print(res.to_string(index=False))
res.to_csv("outputs/results_table.csv", index=False)

# ---------------------------------------------------------------- error analysis (best model by true-demand MAE)
best = res.sort_values("MAE_true_demand").iloc[0]["model"]
test["pred"] = preds[best]
test["abs_err_true"] = (test["pred"] - test["true_demand"]).abs()
print(f"\nBest model: {best}")
by_item = test.groupby("item_id", observed=True).agg(
    n=("pred", "size"), mean_true_demand=("true_demand", "mean"), MAE=("abs_err_true", "mean"),
    sellout_rate=("censored", "mean")).round(2)
by_item["WAPE_pct"] = (test.groupby("item_id", observed=True)["abs_err_true"].sum()
                       / test.groupby("item_id", observed=True)["true_demand"].sum() * 100).round(1)
print("\n=== Error by item ===")
print(by_item.sort_values("WAPE_pct", ascending=False).to_string())
by_item.to_csv("outputs/errors_by_item.csv")
by_dt = test.groupby("day_type", observed=True).agg(n=("pred", "size"), MAE=("abs_err_true", "mean")).round(2)
print("\n=== Error by day type ===\n" + by_dt.to_string())
worst = test.sort_values("abs_err_true", ascending=False).head(3)[
    ["service_date", "item_id", "day_type", "units_prepared", "units_sold", "true_demand", "pred", "event_flag", "rain_mm"]]
worst["pred"] = worst["pred"].round(1)
print("\n=== 3 largest errors (use these as your 'error examples') ===\n" + worst.to_string(index=False))
worst.to_csv("outputs/worst_errors.csv", index=False)

# ---------------------------------------------------------------- experiment log + saved model
log = pd.DataFrame([{
    "timestamp": dt.datetime.now().isoformat(timespec="seconds"), "model": m, "split_cutoff": str(cutoff.date()),
    "test_days": TEST_DAYS, "n_train": len(train), "n_test": len(test), "seed": SEED,
    "params": str(GBM_PARAMS) if m.startswith("M2") else "", "MAE_true_demand": res.set_index("model").loc[m, "MAE_true_demand"],
} for m in preds])
try:
    old = pd.read_csv("outputs/experiment_log.csv")
    log = pd.concat([old, log], ignore_index=True)
except FileNotFoundError:
    pass
log.to_csv("outputs/experiment_log.csv", index=False)
joblib.dump({"model": gbm, "features": FEATURES, "cutoff": str(cutoff.date())}, "outputs/model_v1.joblib")
print("\nSaved: results_table.csv, errors_by_item.csv, worst_errors.csv, experiment_log.csv, model_v1.joblib")