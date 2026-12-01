from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
RAW_PATH = BASE_DIR / "messy_sales_data.csv"
CLEAN_PATH = BASE_DIR / "cleaned_sales_data.csv"

# 1. Create a deliberately messy dataset for systematic cleaning
rng = np.random.default_rng(101)
n_rows = 500

raw_df = pd.DataFrame({
    "order_id": [f"ORD-{5000 + i}" for i in range(n_rows)],
    "customer_gender": rng.choice(["Male", "male", "M", "Female", "female", "F", None], size=n_rows),
    "order_date": rng.choice(
        ["2026-01-15", "15/02/2026", "2026/03/10", "invalid_date", None],
        size=n_rows,
    ),
    "units_sold": rng.choice([1, 2, 3, 5, 8, -4, 150, None], size=n_rows),
    "unit_price": rng.choice(["25.50", "40.00", "$19.99", "invalid", None], size=n_rows),
    "region": rng.choice(["Riyadh", "riyadh", "Jeddah", "Dammam", " "], size=n_rows),
})

# Inject duplicate rows
duplicates = raw_df.iloc[:18].copy()
raw_df = pd.concat([raw_df, duplicates], ignore_index=True)
raw_df.to_csv(RAW_PATH, index=False)

# 2. Data Quality Report (Before Cleaning)
before_shape = raw_df.shape
before_nulls = raw_df.isnull().sum()
before_dups = int(raw_df.duplicated().sum())
before_dtypes = raw_df.dtypes.astype(str)

print("=== DATA QUALITY REPORT (BEFORE CLEANING) ===")
print(f"Rows: {before_shape[0]}, Columns: {before_shape[1]}")
print("Null counts per column:\n", before_nulls)
print(f"Duplicate rows count: {before_dups}")
print("Data types:\n", before_dtypes)

df = raw_df.copy()

# 3. Duplicate Removal
df = df.drop_duplicates().reset_index(drop=True)
removed_dups = before_dups

# 4. Standardisation & Data Type Correction
gender_map = {
    "male": "Male",
    "m": "Male",
    "female": "Female",
    "f": "Female",
}
df["customer_gender"] = (
    df["customer_gender"]
    .astype(str)
    .str.strip()
    .str.lower()
    .replace({"nan": np.nan, "none": np.nan})
    .map(gender_map)
)
# Impute missing gender with mode
gender_mode = df["customer_gender"].mode(dropna=True)[0]
df["customer_gender"] = df["customer_gender"].fillna(gender_mode)

df["region"] = (
    df["region"]
    .astype(str)
    .str.strip()
    .replace({"": np.nan, "nan": np.nan, "None": np.nan})
    .str.title()
)
df["region"] = df["region"].fillna(df["region"].mode(dropna=True)[0])

# Parse dates consistently (mixed formats supported)
df["order_date"] = pd.to_datetime(df["order_date"], format="mixed", errors="coerce")
df = df.dropna(subset=["order_date"]).copy()

# Clean unit_price (remove currency symbol, convert to float, impute missing with median)
df["unit_price"] = (
    df["unit_price"]
    .astype(str)
    .str.replace("$", "", regex=False)
    .str.strip()
)
df["unit_price"] = pd.to_numeric(df["unit_price"], errors="coerce")
df["unit_price"] = df["unit_price"].fillna(df["unit_price"].median()).round(2)

# Clean units_sold (convert to numeric, fix negative/anomalous values, impute missing with median)
df["units_sold"] = pd.to_numeric(df["units_sold"], errors="coerce")
df["units_sold"] = df["units_sold"].fillna(df["units_sold"].median())
# Replace negative quantities with absolute value
df.loc[df["units_sold"] < 0, "units_sold"] = df.loc[df["units_sold"] < 0, "units_sold"].abs()

# 5. Outlier Detection & Capping using IQR on units_sold
q1 = df["units_sold"].quantile(0.25)
q3 = df["units_sold"].quantile(0.75)
iqr = q3 - q1
upper_bound = q3 + 1.5 * iqr
outliers_count = int((df["units_sold"] > upper_bound).sum())
df["units_sold"] = df["units_sold"].clip(lower=1, upper=upper_bound).astype(int)

# Ensure order_id is string
df["order_id"] = df["order_id"].astype(str)

# Derived clean metric
df["total_revenue"] = (df["units_sold"] * df["unit_price"]).round(2)

# Save cleaned dataset
df.to_csv(CLEAN_PATH, index=False)

# 6. Before vs. After Summary Table
after_shape = df.shape
after_nulls = int(df.isnull().sum().sum())
after_dups = int(df.duplicated().sum())

summary_table = pd.DataFrame({
    "Metric": ["Row Count", "Total Null Cells", "Duplicate Rows", "Detected High Outliers (Capped)"],
    "Before Cleaning": [before_shape[0], int(before_nulls.sum()), before_dups, outliers_count],
    "After Cleaning": [after_shape[0], after_nulls, after_dups, 0],
})

print("\n=== CLEANING DECISIONS SUMMARY ===")
print(f"Removed exact duplicate rows: {removed_dups}")
print(f"Outliers capped above IQR upper bound ({upper_bound:.2f}): {outliers_count}")
print("\n=== BEFORE VS. AFTER SUMMARY TABLE ===")
print(summary_table.to_string(index=False))
print("\n=== CLEANED DATA DTYPES ===")
print(df.dtypes)
print(f"\nSaved cleaned dataset to: {CLEAN_PATH}")
