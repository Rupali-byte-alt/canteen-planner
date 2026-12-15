"""Step 4: censoring-aware model (FR-03), uncertainty (FR-05), cost simulator (FR-04), acceptance tests AT-01..03."""
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from common import FEATURES, SEED, add_features, load_ledger, nb_ppf, nb_trunc_mean

warnings.filterwarnings("ignore")
TEST_DAYS, CAL_DAYS, EM_ITERS = 90, 90, 5
GBM = dict(loss="poisson", max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
           categorical_features="from_dtype", random_state=SEED)

df = add_features(load_ledger())
cost = pd.read_csv("data/item_master_cost_matrix.csv").set_index("item_id")
cutoff = df["service_date"].max() - pd.Timedelta(days=TEST_DAYS)
train = df[df["service_date"] <= cutoff].copy()
test = df[df["service_date"] > cutoff].copy()
cal_start = cutoff - pd.Timedelta(days=CAL_DAYS)


def fit_naive(d):
    return HistGradientBoostingRegressor(**GBM).fit(d[FEATURES], d["units_sold"])


def global_k(mu, y, mask):
    """Method-of-moments dispersion from rows that were NOT sold out."""
    mu, y = mu[mask], y[mask]
    denom = np.sum((y - mu) ** 2 - mu)
    return float(np.clip(np.sum(mu ** 2) / denom, 3, 80)) if denom > 0 else 30.0


def fit_aware(d, iters=EM_ITERS):
    """EM-style censoring correction: sold-out rows only tell us demand >= sales, so replace their target
    by the expected demand given that, and refit. Returns model, working target, global k."""
    y_obs = d["units_sold"].values.astype(float)
    cens = d["censored"].values == 1
    y_work = y_obs.copy()
    for _ in range(iters):
        m = HistGradientBoostingRegressor(**GBM).fit(d[FEATURES], y_work)
        mu = m.predict(d[FEATURES])
        k = global_k(mu, y_obs, ~cens)
        y_work[cens] = np.maximum(y_obs[cens], nb_trunc_mean(mu[cens], np.full(cens.sum(), k), y_obs[cens]))
    m = HistGradientBoostingRegressor(**GBM).fit(d[FEATURES], y_work)
    return m, y_work, k


# ------------------------------------------------------------ 1. models: naive vs censoring-aware
naive = fit_naive(train)
aware, y_work, k_glob = fit_aware(train)
test["mu_naive"] = np.clip(naive.predict(test[FEATURES]), 0.5, None)
test["mu_aware"] = np.clip(aware.predict(test[FEATURES]), 0.5, None)
print(f"Global dispersion k = {k_glob:.1f}")
mae = lambda p: np.abs(p - test["true_demand"]).mean()
bias = lambda p: (p - test["true_demand"]).mean()
cmp = pd.DataFrame({"model": ["naive (trained on capped sales)", "censoring-aware (EM)"],
                    "MAE_true_demand": [mae(test["mu_naive"]), mae(test["mu_aware"])],
                    "Bias_true_demand": [bias(test["mu_naive"]), bias(test["mu_aware"])]}).round(2)
print("\n=== FR-03: effect of handling censoring (last 90 days) ===")
print(cmp.to_string(index=False))
cmp.to_csv("outputs/censoring_comparison.csv", index=False)

# ------------------------------------------------------------ 2. per-item dispersion from a calibration block
tr_a = train[train["service_date"] <= cal_start]
cal = train[train["service_date"] > cal_start].copy()
m_a, _, k_a = fit_aware(tr_a)
cal["mu"] = np.clip(m_a.predict(cal[FEATURES]), 0.5, None)
c_m = cal["censored"].values == 1
cal["y_pseudo"] = cal["units_sold"].astype(float)
cal.loc[c_m, "y_pseudo"] = np.maximum(cal.loc[c_m, "units_sold"],
                                      nb_trunc_mean(cal.loc[c_m, "mu"].values, np.full(c_m.sum(), k_a),
                                                    cal.loc[c_m, "units_sold"].values))
k_item = {}
for it, g in cal.groupby("item_id", observed=True):
    mu, y = g["mu"].values, g["y_pseudo"].values
    denom = np.sum((y - mu) ** 2 - mu)
    k_item[it] = float(np.clip(np.sum(mu ** 2) / denom, 3, 80)) if denom > 0 else k_glob
test["k"] = test["item_id"].astype(str).map(k_item).fillna(k_glob)

# ------------------------------------------------------------ 3. FR-05: prediction intervals + coverage check
test["p10"] = nb_ppf(0.10, test["mu_aware"], test["k"])
test["p50"] = nb_ppf(0.50, test["mu_aware"], test["k"])
test["p90"] = nb_ppf(0.90, test["mu_aware"], test["k"])
cov = ((test["true_demand"] >= test["p10"]) & (test["true_demand"] <= test["p90"])).mean()
print(f"\n=== FR-05: P10-P90 interval covers true demand in {cov:.1%} of test rows (target about 80%) ===")
cov_item = test.assign(hit=(test["true_demand"] >= test["p10"]) & (test["true_demand"] <= test["p90"])) \
    .groupby("item_id", observed=True)["hit"].mean().round(2)
cov_item.to_csv("outputs/interval_coverage_by_item.csv")

# ------------------------------------------------------------ 4. FR-04: cost simulator
c = cost.loc[test["item_id"].astype(str)]
test["Co"] = c["waste_cost_per_unit"].values
test["Cu"] = c["shortage_cost_per_unit"].values
CAP_Q = 0.95   # safety cap (NFR-01): never plan above the 95th percentile of demand


def newsvendor(mu, k, Cu, Co, mult=1.0):
    cr = mult * Cu / (mult * Cu + Co)
    q = nb_ppf(np.minimum(cr, 0.999), mu, k)
    return np.minimum(q, nb_ppf(CAP_Q, mu, k))


def simulate(prep, mult=1.0):
    D = test["true_demand"].values
    waste_u = np.maximum(prep - D, 0)
    lost_u = np.maximum(D - prep, 0)
    waste_c = (waste_u * test["Co"].values).sum()
    short_c = (lost_u * test["Cu"].values).sum() * mult
    return dict(prep_units=int(prep.sum()), stockout_rate_pct=100 * (D > prep).mean(),
                waste_pct=100 * waste_u.sum() / max(prep.sum(), 1), waste_cost=waste_c, shortage_cost=short_c,
                total_cost=waste_c + short_c)


p1 = np.round(test["roll4_daytype"].fillna(test["mu_aware"]).values * 1.10)
pols = {
    "P0 actual logged prep (current manager)": test["units_prepared"].values.astype(float),
    "P1 heuristic: rolling mean x 1.10": p1,
    "P2 newsvendor, naive model": newsvendor(test["mu_naive"], test["k"], test["Cu"], test["Co"]),
    "P2 newsvendor, censoring-aware model": newsvendor(test["mu_aware"], test["k"], test["Cu"], test["Co"]),
    "P3 lean (shortage cost x0.5)": newsvendor(test["mu_aware"], test["k"], test["Cu"], test["Co"], 0.5),
}
pc = pd.DataFrame({n: simulate(p) for n, p in pols.items()}).T.round(1)
print(f"\n=== FR-04: cost simulation, {test['service_date'].min().date()} to {test['service_date'].max().date()} "
      f"({test['service_date'].nunique()} service days, {len(test)} item-services) ===")
print("Assumptions: true demand (synthetic) as the outcome; costs from item_master_cost_matrix.csv (INR);")
print("waste = unit_cost - salvage per unsold unit; shortage = lost margin + 30% goodwill per missed unit.\n")
print(pc.to_string())
pc.to_csv("outputs/policy_comparison.csv")
base = pc.loc["P0 actual logged prep (current manager)", "total_cost"]
best = pc["total_cost"].idxmin()
print(f"\nLowest total cost: {best}  ({100 * (1 - pc.loc[best, 'total_cost'] / base):.1f}% below the current manager)")

# ------------------------------------------------------------ 5. AT-01: best-seller sells out early
# Evidence part A (training): on sell-out rows the model does NOT treat sales as demand - it estimates higher demand.
tr_c = (train["censored"].values == 1)
at1 = pd.DataFrame({
    "train_sellout_rows": [int(tr_c.sum())],
    "mean_observed_sales": [train.loc[tr_c, "units_sold"].mean()],
    "mean_estimated_demand": [y_work[tr_c].mean()],
    "mean_true_demand_check": [train.loc[tr_c, "true_demand"].mean()]}).round(1)
print("\n=== AT-01 (A): training rows where the item sold out ===")
print(at1.to_string(index=False))
print(f"Observed sales understate demand by {100 * (1 - at1.loc[0, 'mean_observed_sales'] / at1.loc[0, 'mean_true_demand_check']):.1f}%; "
      f"the censoring-aware target understates it by {100 * (1 - at1.loc[0, 'mean_estimated_demand'] / at1.loc[0, 'mean_true_demand_check']):.1f}%.")
# Evidence part B (test): the three biggest sell-out days, forecast made BEFORE the day
ce = test[test["censored"] == 1]
ex = ce.sort_values("true_demand", ascending=False).head(3)[
    ["service_date", "item_id", "units_prepared", "units_sold", "mu_naive", "mu_aware", "p50", "p90", "true_demand"]].round(1)
print("\n=== AT-01 (B): three biggest sell-out days in the test window (forecast made before the day) ===")
print(ex.to_string(index=False))
print("Sales equal what was prepared, so sales are a floor, not demand. Even the P90 can miss a surprise day.")
at1.to_csv("outputs/at01_censoring.csv", index=False)
ex.to_csv("outputs/at01_examples.csv", index=False)

# ------------------------------------------------------------ 6. AT-02: planned event cancelled
ev = test[test["event_flag"] == 1].copy()
if len(ev) == 0:
    ev = df[(df["event_flag"] == 1) & (df["service_date"] > cutoff - pd.Timedelta(days=180))].copy()
    print("\n(no event rows in the test window; using the previous 180 days - in-sample, for demonstration)")
ev["k"] = ev["item_id"].astype(str).map(k_item).fillna(k_glob)
ev["Co"] = cost.loc[ev["item_id"].astype(str), "waste_cost_per_unit"].values
ev["Cu"] = cost.loc[ev["item_id"].astype(str), "shortage_cost_per_unit"].values
mu_on = np.clip(aware.predict(ev[FEATURES]), 0.5, None)
off = ev.copy()
off["event_flag"] = 0
mu_off = np.clip(aware.predict(off[FEATURES]), 0.5, None)
ev["prep_event_on"] = newsvendor(mu_on, ev["k"].values, ev["Cu"].values, ev["Co"].values)
ev["prep_event_cancelled"] = newsvendor(mu_off, ev["k"].values, ev["Cu"].values, ev["Co"].values)
at2 = ev[["service_date", "item_id", "event_name", "prep_event_on", "prep_event_cancelled"]].copy()
at2["change"] = at2["prep_event_cancelled"] - at2["prep_event_on"]
print(f"\n=== AT-02: same days, event flag 1 -> 0 ({len(at2)} item-services) ===")
print(f"Average recommended prep: {at2['prep_event_on'].mean():.1f} with event, {at2['prep_event_cancelled'].mean():.1f} "
      f"cancelled (change {at2['change'].mean():+.1f} units, {100 * (at2['prep_event_cancelled'].sum() / at2['prep_event_on'].sum() - 1):+.1f}%)")
print(at2.sort_values("change").head(5).round(1).to_string(index=False))
at2.to_csv("outputs/at02_event_cancel.csv", index=False)

# ------------------------------------------------------------ 7. AT-03: mentor changes the shortage penalty
rows = []
for m in [0.5, 1, 2, 3]:
    prep = newsvendor(test["mu_aware"], test["k"], test["Cu"], test["Co"], m)
    r = simulate(prep, mult=m)
    r["shortage_penalty_multiplier"] = m
    r["avg_prep_per_item_service"] = prep.mean()
    rows.append(r)
at3 = pd.DataFrame(rows).set_index("shortage_penalty_multiplier")[
    ["avg_prep_per_item_service", "prep_units", "stockout_rate_pct", "waste_pct", "waste_cost", "shortage_cost", "total_cost"]].round(1)
print("\n=== AT-03: shortage penalty x0.5 / x1 / x2 / x3 (cost evaluated at the same penalty) ===")
print(at3.to_string())
at3.to_csv("outputs/at03_penalty_tradeoff.csv")

# ------------------------------------------------------------ save model bundle for the prototype
joblib.dump({"model": aware, "features": FEATURES, "k_item": k_item, "k_global": k_glob, "cutoff": str(cutoff.date()),
             "cap_quantile": CAP_Q}, "outputs/model_v2.joblib")
print("\nSaved outputs: censoring_comparison, policy_comparison, at01_*, at02_*, at03_*, interval_coverage_by_item, model_v2.joblib")