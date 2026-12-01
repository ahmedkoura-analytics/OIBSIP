# Task 3: Data Cleaning Pipeline

## Objective
Systematically clean a messy sales dataset and document every data quality decision, transformation, and before/after metric.

## Tech Stack
- Python (`pandas`, `numpy`)

## Cleaning Decisions & Justifications
- **Duplicate Removal**: Removed `18` exact duplicate rows (`518` → `500` rows before date filtering) to prevent double-counting orders.
- **Missing Values Handling**:
  - `order_date`: Parsed mixed date strings and dropped rows with invalid/unparseable dates (`303` valid dated records retained).
  - `customer_gender` & `region`: Standardized text casing/whitespace, mapped gender variants (`Male`/`male`/`M` → `Male`, `Female`/`female`/`F` → `Female`), and imputed missing values with the mode.
  - `unit_price` & `units_sold`: Stripped currency symbols/invalid strings, converted to numeric, imputed missing values with the median (robust to skewness), and converted negative quantities to positive values.
- **Outlier Handling (IQR)**: Applied the `1.5 * IQR` rule on `units_sold` (upper bound `13.25`) and capped `37` high-quantity outliers so extreme values do not distort downstream averages.
- **Data Types & Feature Engineering**: Cast `order_id` to string, `order_date` to `datetime64`, `units_sold` to `int64`, `unit_price` and `total_revenue` (`units_sold * unit_price`) to `float64`.

## Before vs. After Summary
| Metric | Before Cleaning | After Cleaning |
| :--- | :---: | :---: |
| **Row Count** | 518 | 303 |
| **Total Null Cells** | 339 | 0 |
| **Duplicate Rows** | 18 | 0 |
| **Capped High Outliers** | 37 | 0 |

## Output Files
- `messy_sales_data.csv` (raw dataset before cleaning)
- `cleaned_sales_data.csv` (clean dataset ready for analysis)
- `data_cleaning.py` (reproducible cleaning pipeline)
