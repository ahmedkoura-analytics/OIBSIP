import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

os.makedirs("charts", exist_ok=True)
df = pd.read_csv("retail_sales_data.csv")
df["Date"] = pd.to_datetime(df["Date"])

# 1. رسم مبيعات كل فئة
cat_sales = df.groupby("Category")["Total_Sales"].sum().reset_index()
plt.figure(figsize=(8, 4))
sns.barplot(data=cat_sales, x="Category", y="Total_Sales")
plt.title("Total Sales by Category")
plt.tight_layout()
plt.savefig("charts/test_category.png")
plt.close()

# 2. رسم المبيعات الشهرية (Time Series)
df["Month"] = df["Date"].dt.to_period("M").astype(str)
monthly_sales = df.groupby("Month")["Total_Sales"].sum().reset_index()

plt.figure(figsize=(10, 4))
sns.lineplot(data=monthly_sales, x="Month", y="Total_Sales", marker="o")
plt.title("Monthly Sales Trend")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("charts/monthly_sales.png")
plt.close()

# 3. رسم توزيع العملاء حسب النوع (Gender)
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="Gender")
plt.title("Orders by Gender")
plt.tight_layout()
plt.savefig("charts/orders_by_gender.png")
plt.close()

# 4. رسم الفئات العمرية للعملاء (Age Groups)
df_age = df.dropna(subset=["Age"]).copy()
bins = [17, 25, 35, 45, 65]
labels = ["18-25", "26-35", "36-45", "46+"]
df_age["Age_Group"] = pd.cut(df_age["Age"], bins=bins, labels=labels)

plt.figure(figsize=(7, 4))
sns.countplot(data=df_age, x="Age_Group", order=labels)
plt.title("Orders by Age Group")
plt.tight_layout()
plt.savefig("charts/orders_by_age_group.png")
plt.close()

# 5. خريطة الارتباط (Correlation Heatmap)
num_cols = ["Age", "Quantity", "Unit_Price", "Total_Sales"]
plt.figure(figsize=(7, 5))
sns.heatmap(df[num_cols].corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("charts/correlation_heatmap.png")
plt.close()

print("تمام! الخمس صور اتحفظوا جوه مجلد charts")
