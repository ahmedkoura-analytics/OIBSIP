# Task 2: Customer Segmentation Analysis (K-Means & RFM)

## Objective
Segment an e-commerce customer base into distinct behavioural clusters using K-Means clustering to support targeted marketing strategies.

## Tech Stack
- Python (`pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`)
- K-Means Clustering & `StandardScaler`

## Workflow Summary
1. Inspected `1,200` customer records, handled missing values via median imputation, and computed Customer Lifetime Value (CLV).
2. Standardized behavioural features (`Recency_Days`, `Purchase_Frequency`, `Customer_Lifetime_Value`) using `StandardScaler`.
3. Evaluated `K = 2..8` using the Elbow Method (`charts/elbow_method.png`) and trained K-Means (`K = 4`).
4. Generated segment scatter plots and customer count bar chart under `charts/`.

## Marketing Recommendations per Segment
- **High-Value / Loyal Buyers**: Reward loyalty with exclusive offers, early access, and VIP bundles.
- **Regular Buyers**: Drive repeat orders and basket size through cross-selling and upselling.
- **Occasional Buyers**: Encourage higher purchase frequency via seasonal campaigns and personalized recommendations.
- **At-Risk / Dormant Buyers**: Re-engage inactive customers with win-back reminders and limited-time discounts.
