from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

BASE_DIR = Path(__file__).resolve().parent
CHARTS_DIR = BASE_DIR / "charts"
CHARTS_DIR.mkdir(exist_ok=True)

# 1. Build a structured review dataset across positive, neutral, and negative sentiments
pos_templates = [
    "Great product quality and fast delivery, very satisfied with this purchase.",
    "Amazing experience, works smoothly and exceeds expectations.",
    "Love the design and build quality, definitely worth the price.",
    "Excellent customer support and reliable performance every day.",
    "Super easy to use and arrived earlier than expected.",
]
neu_templates = [
    "The product is okay, does what it is supposed to do for the price.",
    "Average quality, packaging was fine and delivery took a few days.",
    "Acceptable item overall, nothing special but works as described.",
    "Standard experience, neither great nor bad so far.",
    "Fair value for money, meets basic daily needs.",
]
neg_templates = [
    "Terrible quality and stopped working after two days, very disappointed.",
    "Late delivery and poor customer service, would not recommend.",
    "Damaged packaging upon arrival and item feels cheap.",
    "Waste of money, does not match the product description at all.",
    " frustrating setup and frequent errors, asking for a refund.",
]

rng = np.random.default_rng(2026)
rows = []
for i in range(120):
    rows.append({"review": f"{pos_templates[i % len(pos_templates)]} (ref {i})", "sentiment": "positive"})
    rows.append({"review": f"{neu_templates[i % len(neu_templates)]} (ref {i})", "sentiment": "neutral"})
    rows.append({"review": f"{neg_templates[i % len(neg_templates)]} (ref {i})", "sentiment": "negative"})

df = pd.DataFrame(rows).sample(frac=1.0, random_state=42).reset_index(drop=True)

print("=== Class Distribution ===")
print(df["sentiment"].value_counts())

# 2. Text preprocessing (lowercasing, removing punctuation/numbers, normalizing whitespace)
df["clean_text"] = (
    df["review"]
    .str.lower()
    .str.replace(r"[^a-z\s]", " ", regex=True)
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

# 3. Sentiment distribution bar chart
plt.figure(figsize=(7, 4.5))
counts = df["sentiment"].value_counts()
sns.barplot(x=counts.index, y=counts.values, palette="Set2")
plt.title("Sentiment Class Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Number of Reviews")
plt.tight_layout()
plt.savefig(CHARTS_DIR / "sentiment_distribution.png", dpi=300)
plt.close()

# 4. Train/Test split (80/20 stratified)
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    df["clean_text"],
    df["sentiment"],
    test_size=0.2,
    random_state=42,
    stratify=df["sentiment"],
)

# 5. TF-IDF Vectorization (unigrams + bigrams, English stop words removed)
vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
X_train = vectorizer.fit_transform(X_train_raw)
X_test = vectorizer.transform(X_test_raw)

# 6. Train Naive Bayes and Logistic Regression
nb_model = MultinomialNB()
nb_model.fit(X_train, y_train)
nb_pred = nb_model.predict(X_test)

lr_model = LogisticRegression(max_iter=1000, random_state=42)
lr_model.fit(X_train, y_train)
lr_pred = lr_model.predict(X_test)

print(f"\nMultinomial Naive Bayes Accuracy: {accuracy_score(y_test, nb_pred):.4f}")
print(classification_report(y_test, nb_pred))

print(f"Logistic Regression Accuracy: {accuracy_score(y_test, lr_pred):.4f}")
print(classification_report(y_test, lr_pred))

# Confusion matrix for best model (Logistic Regression)
labels = ["negative", "neutral", "positive"]
cm = confusion_matrix(y_test, lr_pred, labels=labels)
plt.figure(figsize=(6.5, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
plt.title("Confusion Matrix — Logistic Regression")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig(CHARTS_DIR / "confusion_matrix_lr.png", dpi=300)
plt.close()

# 7. Error analysis on misclassified samples
misclassified = pd.DataFrame({
    "text": X_test_raw.values,
    "actual": y_test.values,
    "lr_predicted": lr_pred,
})
errors = misclassified[misclassified["actual"] != misclassified["lr_predicted"]]
print(f"\nTotal misclassified samples (Logistic Regression): {len(errors)}")
print(errors.head(5).to_string(index=False))
