"""Shared helpers: data loading, leakage-safe features, negative-binomial demand distribution."""
import numpy as np
import pandas as pd
from scipy import stats

SEED = 42
DAYTYPES = ["weekday", "saturday", "exam_week", "vacation"]
CAT = ["item_id", "day_type"]
NUM = ["dow", "month", "event_flag", "rain_mm", "temp_c", "lag1", "roll4", "roll14", "lag_same_dow",
       "roll4_daytype", "lag1_censored"]
FEATURES = CAT + NUM


def load_ledger(path="data/clean_ledger.csv"):
    df = pd.read_csv(path, parse_dates=["service_date"])
    gt = pd.read_csv("data/ground_truth_demand.csv", parse_dates=["service_date"])[
        ["service_date", "meal_slot", "item_id", "true_demand"]]
    df = df.merge(gt, on=["service_date", "meal_slot", "item_id"], how="left")   # validation only, never a feature
    df = df[df["unusual_closure_flag"] == 0].copy()                              # manager-override days excluded
    return df.sort_values(["item_id", "service_date"]).reset_index(drop=True)


def add_features(df):
    """Every feature uses only PAST rows (shift(1)), so nothing from the day being predicted leaks in."""
    df = df.copy()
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
    df["item_id"] = pd.Categorical(df["item_id"], categories=sorted(df["item_id"].unique()))
    df["day_type"] = pd.Categorical(df["day_type"], categories=DAYTYPES)
    return df


# ---- demand distribution: negative binomial with mean mu and dispersion k (variance = mu + mu^2 / k)
def nb_ppf(q, mu, k):
    mu = np.maximum(np.asarray(mu, dtype=float), 0.01)
    k = np.asarray(k, dtype=float)
    return stats.nbinom.ppf(q, k, k / (k + mu))


def nb_trunc_mean(mu, k, s):
    """E[D | D >= s]: expected true demand when we only know sales s were capped by the prep quantity."""
    out = np.empty(len(mu))
    for i, (m, kk, ss) in enumerate(zip(mu, k, s)):
        m = max(m, 0.01)
        upper = int(stats.nbinom.ppf(0.99999, kk, kk / (kk + m))) + 20
        d = np.arange(int(ss), max(upper, int(ss) + 25))
        pm = stats.nbinom.pmf(d, kk, kk / (kk + m))
        tot = pm.sum()
        out[i] = (d * pm).sum() / tot if tot > 1e-12 else ss * 1.05
    return out