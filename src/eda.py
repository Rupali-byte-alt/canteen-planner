"""Step 2 (T3): EDA - 3 labelled plots, surprising-day search, leakage notes."""
import matplotlib
matplotlib.use("Agg")                       # save plots to files, no window needed
import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("data/clean_ledger.csv", parse_dates=["service_date"])
out = []

def note(msg):
    print(msg)
    out.append(msg)

# ---------- basic statistics
note("=== Summary statistics (units) ===")
note(df[["units_prepared", "units_sold", "leftover_units"]].describe().round(1).to_string())
note("\nRows per day_type:\n" + df["day_type"].value_counts().to_string())
note("\nRows per meal_slot:\n" + df["meal_slot"].value_counts().to_string())

# ---------- Plot 1: weekly total sold over time, by day type
d = df.copy()
d["week"] = d["service_date"].dt.to_period("W").dt.start_time
wk = d.groupby("week")["units_sold"].sum()
fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(wk.index, wk.values, color="#1f77b4")
vac = d[d["day_type"] == "vacation"].groupby("week").size().index
ex = d[d["day_type"] == "exam_week"].groupby("week").size().index
ax.scatter(vac, wk.loc[vac], s=14, color="#ff7f0e", label="vacation week", zorder=3)
ax.scatter(ex, wk.loc[ex], s=14, color="#2ca02c", label="exam week", zorder=3)
ax.set_title("Plot 1: Weekly total units sold (all items)")
ax.set_xlabel("Week")
ax.set_ylabel("Units sold per week")
ax.legend()
fig.tight_layout()
fig.savefig("outputs/plot1_weekly_sales.png", dpi=150)
plt.close(fig)

# ---------- Plot 2: stock-out rate and waste % by item
g = df.groupby("item_id").agg(prep=("units_prepared", "sum"), left=("leftover_units", "sum"),
                              stockout=("censored", "mean"))
g["waste_pct"] = g["left"] / g["prep"] * 100
g["stockout_pct"] = g["stockout"] * 100
g = g.sort_values("stockout_pct", ascending=False)
fig, ax = plt.subplots(figsize=(11, 5))
x = range(len(g))
ax.bar([i - 0.2 for i in x], g["stockout_pct"], width=0.4, label="Stock-out rate %", color="#d62728")
ax.bar([i + 0.2 for i in x], g["waste_pct"], width=0.4, label="Waste % of prepared", color="#7f7f7f")
ax.set_xticks(list(x))
ax.set_xticklabels(g.index, rotation=60, ha="right")
ax.set_title("Plot 2: Stock-out rate vs waste share by item (current manager policy)")
ax.set_xlabel("Item")
ax.set_ylabel("Percent")
ax.legend()
fig.tight_layout()
fig.savefig("outputs/plot2_stockout_vs_waste.png", dpi=150)
plt.close(fig)
note("\n=== Stock-out % and waste % by item ===\n" + g[["stockout_pct", "waste_pct"]].round(1).to_string())

# ---------- Plot 3: effect of rain on weather-sensitive snacks (regular weekdays only)
w = df[(df["day_type"] == "weekday") & (df["item_id"].isin(["BAJJI", "TEA", "COLD_COFFEE"]))].copy()
w["rain_band"] = pd.cut(w["rain_mm"], [-0.1, 0, 10, 1000], labels=["no rain", "light (0-10mm)", "heavy (>10mm)"])
fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=False)
for ax, item in zip(axes, ["BAJJI", "TEA", "COLD_COFFEE"]):
    s = w[w["item_id"] == item]
    s.boxplot(column="units_sold", by="rain_band", ax=ax, grid=False)
    ax.set_title(item)
    ax.set_xlabel("Rain band")
    ax.set_ylabel("Units sold")
fig.suptitle("Plot 3: Units sold by rain band (weekdays; note sales are capped by prep = censored)")
fig.tight_layout()
fig.savefig("outputs/plot3_rain_effect.png", dpi=150)
plt.close(fig)
note("\nMedian units sold by rain band:\n" + w.groupby(["item_id", "rain_band"], observed=True)["units_sold"].median().unstack().round(1).to_string())

# ---------- Surprising demand day (observed data only; true demand is NOT used)
# Idea: prep is fixed in the morning, so a demand shock shows up as items selling out EARLY and in large numbers.
sn = df[(df["meal_slot"] == "snacks") & (df["unusual_closure_flag"] == 0) & df["sold_out_time"].notna()
        & df["day_type"].isin(["weekday", "saturday", "exam_week"])].copy()
t = pd.to_datetime(sn["sold_out_time"], format="%H:%M")
sn["window_frac"] = ((t.dt.hour * 60 + t.dt.minute) - (15 * 60 + 30)) / 150   # 0 = 15:30 open, 1 = 18:00 close
daily = sn.groupby("service_date").agg(items_sold_out=("item_id", "count"), median_window_frac=("window_frac", "median"))
top = daily[daily["items_sold_out"] >= 5].sort_values("median_window_frac").head(5)
note("\n=== Candidate surprising days (snacks: many items sold out, and early) ===\n" + top.round(2).to_string())
best = top.index[0].date()
note(f"\nMost surprising day: {best}")
nt = df[(df["service_date"] == pd.Timestamp(best)) & (df["meal_slot"] == "snacks")]
note("Manager notes that day: " + "; ".join(sorted(set(nt["manager_note"].dropna()))))
note("Event flag that day (should be 0 = not planned): " + str(sorted(set(nt["event_flag"]))))
note("Earliest sold-out times that day:\n" + nt.sort_values("sold_out_time")[["item_id", "units_prepared", "sold_out_time"]].dropna().head(5).to_string(index=False))

# ---------- Leakage / validity notes
note("""
=== Leakage and validity notes ===
1. event_status (held / cancelled_same_day) is only known AFTER the day -> do NOT use as a feature.
2. units_sold, leftover_units, stockout_flag, sold_out_time are outcomes of the same day -> never use same-day values.
   Lag features must use shift(1) so only past days are used.
3. units_sold is censored (capped by units_prepared) on sell-out rows, so it understates true demand.
4. Split by time (train on early dates, test on the last 90 days), never randomly.
5. ground_truth_demand.csv is for validation only.
6. Unusual closure rows (unusual_closure_flag=1) distort demand; exclude from training or let the manager override mark them.
7. FRUIT_SALAD launched 2025-01-20, so it has no history before that (cold-start).""")

open("outputs/eda_summary.txt", "w", encoding="utf-8").write("\n".join(out))
print("\nSaved 3 plots and outputs/eda_summary.txt")