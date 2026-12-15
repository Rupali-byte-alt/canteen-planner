#!/usr/bin/env python3
"""
Synthetic data generator for ML-05 Smart Canteen Food Waste Planner.

Usage:
    python generate_canteen_data.py                       # default dataset (seed 42, 16 items)
    python generate_canteen_data.py --seed 7 --n-items 12 --out team_7   # team-specific variant

The seed changes item subset, base demand, cost matrix, weather, events and noise,
so every team can get a different variant (Section 08 of the SRS).

Files written:
    canteen_daily_log_raw.csv      messy raw log (keep unchanged; clean it in your own pipeline)
    canteen_daily_log_clean.csv    schema-normalised convenience copy (+ recon_ok, censored_flag)
    item_master_cost_matrix.csv    unit cost, price, shelf life, waste/shortage costs, critical ratio
    cost_policies.csv              three policies + penalty multipliers for AT-03
    event_calendar.csv             planned events with outcome (held / cancelled)
    ground_truth_demand.csv        TRUE demand - validation ONLY, never use as a model feature
"""
import argparse
import os
from collections import defaultdict, deque

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--start", default="2024-08-01")
ap.add_argument("--end", default="2026-09-30")
ap.add_argument("--n-items", type=int, default=16)
ap.add_argument("--out", default=".")
args = ap.parse_args()

rng = np.random.default_rng(args.seed)
os.makedirs(args.out, exist_ok=True)

SLOTS = {"breakfast": ("07:30", 180), "lunch": ("12:00", 150), "snacks": ("15:30", 150)}

# id, name, slot, base demand, unit cost, price (INR), shelf life h, salvage rate,
# rain sens, temp sens, exam sens, event sens, friday sens, launch date
COLS = ["item_id", "item_name", "meal_slot", "base", "unit_cost", "unit_price", "shelf_life_hours",
        "salvage_rate", "rain_s", "temp_s", "exam_s", "event_s", "fri_s", "launch"]
ITEMS = [
    ("IDLI", "Idli (plate)", "breakfast", 120, 12, 30, 4, 0.0, 0.00, -0.03, -0.12, 0.10, 0.00, None),
    ("DOSA", "Masala Dosa", "breakfast", 90, 25, 60, 4, 0.0, 0.00, -0.03, -0.12, 0.15, 0.05, None),
    ("PONGAL", "Ven Pongal", "breakfast", 55, 18, 45, 4, 0.0, 0.05, -0.05, -0.10, 0.10, 0.00, None),
    ("POORI", "Poori Masala", "breakfast", 45, 20, 50, 3, 0.0, 0.03, -0.05, -0.10, 0.10, 0.00, None),
    ("VEG_MEALS", "Veg Meals", "lunch", 220, 42, 80, 5, 0.0, -0.03, 0.00, -0.05, 0.25, -0.05, None),
    ("BIRYANI", "Chicken Biryani", "lunch", 140, 75, 130, 6, 0.0, -0.05, 0.00, 0.00, 0.45, 0.35, None),
    ("CURD_RICE", "Curd Rice", "lunch", 70, 20, 50, 5, 0.0, -0.10, 0.15, 0.00, 0.20, 0.00, None),
    ("EGG_FRIED_RICE", "Egg Fried Rice", "lunch", 75, 45, 90, 5, 0.0, -0.03, 0.00, 0.05, 0.30, 0.10, None),
    ("CHAPATI_KURMA", "Chapati Kurma", "lunch", 60, 28, 60, 4, 0.0, 0.02, -0.05, -0.05, 0.20, 0.00, None),
    ("SAMOSA", "Samosa", "snacks", 110, 6, 15, 5, 0.0, 0.12, -0.10, 0.10, 0.55, 0.00, None),
    ("MEDU_VADA", "Medu Vada", "snacks", 90, 5, 12, 4, 0.0, 0.15, -0.10, 0.10, 0.50, 0.00, None),
    ("VEG_SANDWICH", "Veg Sandwich", "snacks", 50, 26, 50, 24, 0.3, -0.05, 0.05, 0.20, 0.50, 0.05, None),
    ("FRUIT_SALAD", "Fruit Salad Cup", "snacks", 35, 22, 45, 6, 0.0, -0.25, 0.20, 0.10, 0.40, 0.00, "2025-01-20"),
    ("COLD_COFFEE", "Cold Coffee", "snacks", 60, 16, 40, 8, 0.0, -0.30, 0.28, 0.25, 0.60, 0.05, None),
    ("TEA", "Masala Tea", "snacks", 150, 4, 12, 3, 0.0, 0.30, -0.15, 0.30, 0.50, 0.00, None),
    ("BAJJI", "Chilli Bajji", "snacks", 70, 8, 20, 3, 0.0, 0.50, -0.10, 0.05, 0.45, 0.00, None),
]
items = pd.DataFrame(ITEMS, columns=COLS)

# --- team variant: item subset + distinct cost matrix + distinct base demand
if args.n_items < len(items):
    keep = []
    for _, g in items.groupby("meal_slot"):
        k = max(2, round(args.n_items * len(g) / len(items)))
        keep += list(rng.choice(g.index, size=min(k, len(g)), replace=False))
    items = items.loc[sorted(keep)].reset_index(drop=True)
n_it = len(items)
items["base"] = (items["base"] * rng.uniform(0.85, 1.15, n_it)).round().astype(int)
items["unit_cost"] = (items["unit_cost"] * rng.uniform(0.92, 1.08, n_it)).round(1)
items["unit_price"] = (items["unit_price"] * rng.uniform(0.95, 1.05, n_it)).round(0)
items["price_band"] = pd.cut(items["unit_price"], [0, 30, 70, 1e9], labels=["low", "mid", "high"]).astype(str)
items["drift"] = rng.normal(0.05, 0.08, n_it)          # yearly log-trend of popularity
items["buffer"] = rng.uniform(0.10, 0.30, n_it)        # manager's habitual safety buffer
items["launch"] = pd.to_datetime(items["launch"])

# ---------------------------------------------------------------- calendar
dates = pd.date_range(args.start, args.end)
START = dates[0]
HOL = set(pd.to_datetime([
    "2024-08-15", "2024-10-02", "2024-10-31", "2024-12-25", "2025-01-14", "2025-01-15", "2025-01-16",
    "2025-01-26", "2025-03-31", "2025-04-14", "2025-08-15", "2025-10-02", "2025-10-20", "2025-12-25",
    "2026-01-14", "2026-01-15", "2026-01-16", "2026-01-26", "2026-04-14", "2026-08-15"]))
SURPRISE = pd.Timestamp("2026-03-12")      # unannounced inter-college crowd
UNUSUAL = {                                # (date, slot): (demand multiplier, note)
    (pd.Timestamp("2025-09-18"), "lunch"): (0.90, "Power cut from 14:00, canteen closed early"),
    (pd.Timestamp("2025-09-18"), "snacks"): (0.05, "Power cut, snacks counter closed"),
    (pd.Timestamp("2026-08-12"), "lunch"): (0.10, "Water shortage, canteen shut at 12:30"),
    (pd.Timestamp("2026-08-12"), "snacks"): (0.00, "Water shortage, canteen closed"),
}


def in_md(d, a, b):
    return a <= (d.month, d.day) <= b


def day_type(d):
    if in_md(d, (5, 5), (7, 27)) or in_md(d, (11, 17), (12, 31)) or in_md(d, (1, 1), (1, 4)):
        return "vacation"
    if in_md(d, (10, 27), (11, 14)) or in_md(d, (4, 14), (5, 2)):
        return "exam_week"
    return "saturday" if d.dayofweek == 5 else "weekday"


# events
cand = [d for d in dates if d.dayofweek < 5 and d not in HOL and day_type(d) == "weekday" and d != SURPRISE]
ev_names = ["Tech Fest", "Cultural Night", "Sports Day", "Placement Drive", "Guest Lecture", "Alumni Meet",
            "Hackathon", "Club Fair"]
n_ev = max(1, len(cand) // 18)
ev_idx = sorted(rng.choice(len(cand), n_ev, replace=False))
events = {}
ev_rows = []
for i, ix in enumerate(ev_idx):
    d = cand[ix]
    u = rng.random()
    status = "cancelled_prior_day" if u < 0.12 else "cancelled_same_day" if u < 0.24 else "held"
    slots = str(rng.choice(["lunch,snacks", "snacks", "breakfast,lunch,snacks"]))
    strength = float(rng.uniform(0.6, 1.3))
    name = str(rng.choice(ev_names))
    events[d] = (name, slots.split(","), strength, status)
    ev_rows.append(dict(event_id=f"EV{i+1:03d}", event_date=d.date(), event_name=name, slots_affected=slots,
                        status=status))

# weather (Chennai-like)
T_MEAN = {1: 28, 2: 29, 3: 31, 4: 34, 5: 37, 6: 36, 7: 35, 8: 34, 9: 33, 10: 31, 11: 29, 12: 28}
P_RAIN = {1: .05, 2: .03, 3: .03, 4: .05, 5: .08, 6: .12, 7: .12, 8: .14, 9: .15, 10: .35, 11: .40, 12: .30}

# ------------------------------------------------------------- simulation
hist = defaultdict(lambda: deque(maxlen=4))   # manager's memory of observed (censored) sales
rows, truth = [], []
logf = 0.0
DT_F = {"weekday": 1.0, "saturday": 0.65, "exam_week": 0.95, "vacation": 0.30}
DISPOSAL_NOTES = ["staff meal", "spillage", "free tasting", "damaged tray"]


def batch(x):
    x = max(5.0, x)
    return int(round(x / 5) * 5) if x > 40 else int(round(x))


for d in dates:
    logf = 0.6 * logf + rng.normal(0, 0.08)
    if d.dayofweek == 6 or d in HOL:
        continue
    dt = day_type(d)
    temp = float(np.round(T_MEAN[d.month] + rng.normal(0, 1.5), 1))
    rain = float(np.round(rng.exponential(15), 1)) if rng.random() < P_RAIN[d.month] else 0.0
    ev = events.get(d)
    slot_noise = {s: rng.normal(0, 0.05) for s in SLOTS}
    t_years = (d - START).days / 365.0

    for _, it in items.iterrows():
        if pd.notna(it.launch) and d < it.launch:
            continue
        slot = it.meal_slot
        ev_in_slot = ev is not None and slot in ev[1]
        held = ev_in_slot and ev[3] == "held"
        event_flag = int(ev_in_slot and ev[3] != "cancelled_prior_day")   # known at prep time

        lm = np.log(it.base * DT_F[dt])
        if d.dayofweek == 4:
            lm += it.fri_s
        lm += it.rain_s * min(rain, 50) / 10 + it.temp_s * (temp - 32) / 5
        if dt == "exam_week":
            lm += it.exam_s
        if held:
            lm += it.event_s * ev[2]
        lm += logf + slot_noise[slot] + it.drift * t_years
        note = ""
        surprise = 0
        if d == SURPRISE and slot != "breakfast":
            lm += np.log(3.0 if slot == "snacks" else 1.4)
            surprise = 1
        mu = float(np.exp(lm))
        k = 25.0
        demand = int(rng.poisson(rng.gamma(k, mu / k)))

        unusual = 0
        if (d, slot) in UNUSUAL:
            mult, note = UNUSUAL[(d, slot)]
            demand = int(round(demand * mult))
            unusual = 1

        # manager's prep policy: mean of last 4 observed sales for this day type, x habitual buffer
        h = hist[(it.item_id, dt)]
        base_est = np.mean(h) if len(h) else it.base * DT_F[dt] * 0.95
        prep = base_est * (1 + it.buffer) * np.exp(rng.normal(0, 0.07))
        if event_flag:
            prep *= 1 + 0.7 * it.event_s
        prep = batch(prep)

        sold = min(demand, prep)
        left_total = prep - sold
        other = 0
        if left_total > 3 and rng.random() < 0.02:
            other = int(min(left_total, rng.integers(1, 6)))
            note = note or str(rng.choice(DISPOSAL_NOTES))
        leftover = left_total - other

        stock_flag, so_time = 0, ""
        if sold == prep and not unusual:
            if rng.random() < 0.95:                    # 5% of sell-outs not written down
                stock_flag = 1
                start_h, win = SLOTS[slot]
                frac = min(1.0, prep / max(demand, 1)) + rng.normal(0, 0.02)
                m = int(np.clip(frac, 0.2, 1.0) * win)
                hh, mm = map(int, start_h.split(":"))
                tot = hh * 60 + mm + m
                so_time = f"{tot // 60:02d}:{tot % 60:02d}"
        if surprise and not note:
            note = "Unannounced inter-college crowd; sold out early" if stock_flag else "Unannounced inter-college crowd"

        if not held and not unusual:
            # after a sell-out the manager nudges the remembered figure up ~25% (knows demand was higher)
            h.append(sold * 1.25 if sold == prep else sold)

        rows.append(dict(
            service_date=d.date(), day_of_week=d.day_name(), meal_slot=slot, item_id=it.item_id,
            item_name=it.item_name, units_prepared=prep, units_sold=sold, leftover_units=leftover,
            other_disposal_units=other, price_band=it.price_band, unit_price=it.unit_price,
            event_flag=event_flag, event_name=ev[0] if ev_in_slot else "",
            event_status=ev[3] if ev_in_slot else "", day_type=dt, rain_mm=rain, temp_c=temp,
            stockout_flag=stock_flag, sold_out_time=so_time, unusual_closure_flag=unusual, manager_note=note))
        truth.append(dict(service_date=d.date(), meal_slot=slot, item_id=it.item_id, true_demand=demand,
                          true_leftover=leftover, surprise_flag=surprise, entry_error_type=""))

log = pd.DataFrame(rows)
gt = pd.DataFrame(truth)

# ------------------------------------------------- inject realistic raw-data defects
n = len(log)
bad = rng.choice(n, int(0.007 * n), replace=False)
rec_idx, miss_idx = bad[: int(0.005 * n)], bad[int(0.005 * n):]
shift = rng.choice([-3, -2, -1, 1, 2, 3, 4], len(rec_idx))
log.loc[rec_idx, "leftover_units"] = np.maximum(0, log.loc[rec_idx, "leftover_units"].values + shift)
gt.loc[rec_idx, "entry_error_type"] = "reconciliation_error"
log["leftover_units"] = log["leftover_units"].astype("float")
log.loc[miss_idx, "leftover_units"] = np.nan
gt.loc[miss_idx, "entry_error_type"] = "missing_leftover"

raw = log.copy()
v = rng.choice(n, int(0.015 * n), replace=False)
raw.loc[v, "item_name"] = [rng.choice([s.upper(), s.lower(), s + " "]) for s in raw.loc[v, "item_name"]]
w = rng.choice(n, int(0.01 * n), replace=False)
raw.loc[w, "meal_slot"] = raw.loc[w, "meal_slot"].str.capitalize()

clean = log.copy()
clean["recon_ok"] = ((clean.units_prepared == clean.units_sold + clean.leftover_units + clean.other_disposal_units)
                     & clean.leftover_units.notna()).astype(int)
clean["censored_flag"] = (clean.units_sold == clean.units_prepared).astype(int)

# ------------------------------------------------------- cost matrix + policies
im = items[["item_id", "item_name", "meal_slot", "price_band", "unit_cost", "unit_price", "shelf_life_hours",
            "salvage_rate"]].copy()
im["salvage_value"] = (im.salvage_rate * im.unit_price).round(2)
im["waste_cost_per_unit"] = (im.unit_cost - im.salvage_value).round(2)
im["goodwill_penalty_per_unit"] = (0.3 * im.unit_price).round(2)
im["shortage_cost_per_unit"] = (im.unit_price - im.unit_cost + im.goodwill_penalty_per_unit).round(2)
im["critical_ratio"] = (im.shortage_cost_per_unit / (im.shortage_cost_per_unit + im.waste_cost_per_unit)).round(3)

policies = pd.DataFrame([
    dict(policy_id="P1", policy_name="Manager heuristic", rule="mean of last 4 same-day-type sales x 1.10",
         shortage_multiplier=1.0, waste_multiplier=1.0),
    dict(policy_id="P2", policy_name="Newsvendor service level",
         rule="forecast quantile at critical_ratio = Cu/(Cu+Co)", shortage_multiplier=1.0, waste_multiplier=1.0),
    dict(policy_id="P3", policy_name="Lean / waste-averse",
         rule="forecast quantile with shortage cost x0.5 (tolerates more stock-outs)",
         shortage_multiplier=0.5, waste_multiplier=1.0),
    dict(policy_id="AT03_a", policy_name="Mentor penalty x2", rule="P2 with shortage cost x2",
         shortage_multiplier=2.0, waste_multiplier=1.0),
    dict(policy_id="AT03_b", policy_name="Mentor penalty x3", rule="P2 with shortage cost x3",
         shortage_multiplier=3.0, waste_multiplier=1.0),
])

# ------------------------------------------------------------------- write
o = lambda f: os.path.join(args.out, f)
raw.to_csv(o("canteen_daily_log_raw.csv"), index=False)
clean.to_csv(o("canteen_daily_log_clean.csv"), index=False)
im.to_csv(o("item_master_cost_matrix.csv"), index=False)
policies.to_csv(o("cost_policies.csv"), index=False)
pd.DataFrame(ev_rows).to_csv(o("event_calendar.csv"), index=False)
gt.to_csv(o("ground_truth_demand.csv"), index=False)

print(f"rows={n}  service_days={log.service_date.nunique()}  items={n_it}")
print(f"stock-out (sold==prepared): {clean.censored_flag.mean():.1%}")
print(f"waste share (leftover/prepared): {log.leftover_units.sum() / log.units_prepared.sum():.1%}")
print(f"recon mismatches: {(clean.recon_ok == 0).mean():.2%}")
