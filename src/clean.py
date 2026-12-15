"""Step 1: clean raw log, reconcile inventory (FR-01), flag censored days (FR-03 prep)."""
import pandas as pd

RAW = "data/canteen_daily_log_raw.csv"
MASTER = "data/item_master_cost_matrix.csv"
OUT = "data/clean_ledger.csv"
LOG = "outputs/cleaning_log.txt"
BAD = "outputs/reconciliation_mismatches.csv"

raw = pd.read_csv(RAW, parse_dates=["service_date"])   # raw file is only read, never changed
master = pd.read_csv(MASTER)
df = raw.copy()
log = []

def note(msg):
    print(msg)
    log.append(msg)

note(f"Raw rows: {len(df)}, columns: {df.shape[1]}")

# 1. Schema fixes
slot_before = df["meal_slot"].nunique()
df["meal_slot"] = df["meal_slot"].str.strip().str.lower()
note(f"meal_slot: {slot_before} spellings -> {df['meal_slot'].nunique()} after lowercasing")

names_before = df["item_name"].nunique()
df["item_name"] = df["item_id"].map(master.set_index("item_id")["item_name"])
note(f"item_name: {names_before} spellings -> {df['item_name'].nunique()} (rebuilt from item_id + item master)")

# 2. Missing values
missing = df.isna().sum()
missing = missing[missing > 0]
note("Missing values per column:\n" + missing.to_string())
df["leftover_missing"] = df["leftover_units"].isna().astype(int)

# 3. FR-01: prepared = sold + leftover + other_disposal
df["expected_prepared"] = df["units_sold"] + df["leftover_units"] + df["other_disposal_units"]
df["recon_ok"] = ((df["units_prepared"] == df["expected_prepared"]) & df["leftover_units"].notna()).astype(int)
df["recon_diff"] = df["units_prepared"] - df["expected_prepared"]
mism = df[(df["recon_ok"] == 0) & (df["leftover_missing"] == 0)]
note(f"Reconciliation mismatches (leftover entered but numbers do not add up): {len(mism)} rows ({len(mism)/len(df):.2%})")
note(f"Rows with missing leftover (cannot be checked): {df['leftover_missing'].sum()}")
mism.to_csv(BAD, index=False)

# 4. Censoring: if everything prepared was sold, true demand may be higher
df["censored"] = (df["units_sold"] == df["units_prepared"]).astype(int)
note(f"Censored rows (sold == prepared): {df['censored'].sum()} ({df['censored'].mean():.1%})")
note(f"Stock-out flag recorded by staff: {int(df['stockout_flag'].sum())}; sold-out rows with NO flag: {int(((df['censored']==1)&(df['stockout_flag']==0)&(df['unusual_closure_flag']==0)).sum())}")
c = df.groupby("item_id")["censored"].mean().sort_values(ascending=False)
note("Stock-out rate by item (top 5):\n" + c.head(5).round(3).to_string())

# 5. Other checks
note(f"Negative values: {int((df[['units_prepared','units_sold','leftover_units']] < 0).sum().sum())}")
note(f"Duplicate (date, slot, item) rows: {int(df.duplicated(['service_date','meal_slot','item_id']).sum())}")
note(f"Unusual closure rows (for manager override): {int(df['unusual_closure_flag'].sum())}")

df.to_csv(OUT, index=False)
open(LOG, "w", encoding="utf-8").write("\n\n".join(log))
note(f"Saved {OUT}, {LOG} and {BAD}")