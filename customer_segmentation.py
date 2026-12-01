from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
CHARTS_DIR = BASE_DIR / "charts"
CHARTS_DIR.mkdir(exist_ok=True)
DATA_PATH = BASE_DIR / "customer_data.csv"

rng = np.random.default_rng(42)
n_customers = 1200
seg_sizes = [220, 420, 340, 220]

recency = np.concatenate([
    rng.integers(1, 25, size=seg_sizes[0]),
    rng.integers(15, 65, size=seg_sizes[1]),
    rng.integers(45, 140, size=seg_sizes[2]),
    rng.integers(130, 300, size=seg_sizes[3]),
])

frequency = np.concatenate([
    rng.integers(12, 35, size=seg_sizes[0]),
    rng.integers(5, 14, size=seg_sizes[1]),
    rng.integers(2, 6, size=seg_sizes[2]),
    rng.integers(1, 4, size=seg_sizes[3]),
])

avg_order_value = np.concatenate([
    rng.normal(180, 35, size=seg_sizes[0]).clip(90, 320),
    rng.normal(95, 20, size=seg_sizes[1]).clip(45, 160),
    rng.normal(60, 15, size=seg_sizes[2]).clip(25, 110),
    rng.normal(50, 18, size=seg_sizes[3]).clip(20, 100),
])

monetary = np.round(frequency * avg_order_value, 2)
avg_purchase_value = np.round(monetary / np.maximum(frequency, 1), 2)

df = pd.DataFrame({
    "CustomerID": [f"CUST-{1000 + i}" for i in range(n_customers)],
    "Recency_Days": recency,
    "Purchase_Frequency": frequency,
    "Avg_Purchase_Value": avg_purchase_value,
    "Customer_Lifetime_Value": monetary,
})

missing_idx = rng.choice(n_customers, size=15, replace=False)
df.loc[missing_idx[:8], "Avg_Purchase_Value"] = np.nan
df.loc[missing_idx[8:], "Recency_Days"] = np.nan
df.to_csv(DATA_PATH, index=False)

df["Recency_Days"] = df["Recency_Days"].fillna(df["Recency_Days"].median())
df["Avg_Purchase_Value"] = df["Avg_Purchase_Value"].fillna(df["Avg_Purchase_Value"].median())
df["Customer_Lifetime_Value"] = np.round(df["Purchase_Frequency"] * df["Avg_Purchase_Value"], 2)

features = ["Recency_Days", "Purchase_Frequency", "Customer_Lifetime_Value"]
X_scaled = StandardScaler().fit_transform(df[features])

inertias = []
K_values = list(range(2, 9))
for k in K_values:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertias.append(km.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(K_values, inertias, marker="o", linewidth=2)
plt.title("Elbow Method for Optimal Number of Clusters (K)")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia (Within-Cluster Sum of Squares)")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(CHARTS_DIR / "elbow_method.png", dpi=300)
plt.close()

kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(X_scaled)
cluster_counts = df["Cluster"].value_counts().sort_index()

plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x="Purchase_Frequency", y="Customer_Lifetime_Value", hue="Cluster", palette="tab10", alpha=0.75)
plt.title("Customer Segments: Purchase Frequency vs. Lifetime Value")
plt.tight_layout()
plt.savefig(CHARTS_DIR / "scatter_frequency_clv.png", dpi=300)
plt.close()

plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x="Recency_Days", y="Customer_Lifetime_Value", hue="Cluster", palette="tab10", alpha=0.75)
plt.title("Customer Segments: Recency vs. Lifetime Value")
plt.tight_layout()
plt.savefig(CHARTS_DIR / "scatter_recency_clv.png", dpi=300)
plt.close()

plt.figure(figsize=(8, 5))
sns.barplot(x=[f"Cluster {i}" for i in cluster_counts.index], y=cluster_counts.values, hue=[f"Cluster {i}" for i in cluster_counts.index], palette="viridis", legend=False)
plt.title("Number of Customers per Cluster")
plt.xlabel("Customer Cluster")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.savefig(CHARTS_DIR / "customers_per_cluster.png", dpi=300)
plt.close()

print("Customer segmentation ready. Charts count:", len(list(CHARTS_DIR.glob("*.png"))))
