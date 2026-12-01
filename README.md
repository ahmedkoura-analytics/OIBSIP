# Task 4: Sentiment Analysis (TF-IDF, Naive Bayes & Logistic Regression)

## Objective
Classify text reviews into `positive`, `neutral`, and `negative` sentiments using TF-IDF vectorization and supervised machine learning classifiers.

## Tech Stack
- Python (`pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`)
- `TfidfVectorizer`, `MultinomialNB`, `LogisticRegression`

## Workflow Summary
1. **Dataset & Class Balance**: Prepared `360` balanced customer review records (`120` positive, `120` neutral, `120` negative) and visualized class distribution (`charts/sentiment_distribution.png`).
2. **Text Preprocessing & Feature Extraction**: Normalized text (lowercasing, punctuation/digit removal, whitespace cleanup), split data `80/20` with stratification, and converted text into unigram/bigram TF-IDF features (`stop_words="english"`).
3. **Model Training & Evaluation**: Trained `MultinomialNB` and `LogisticRegression` classifiers and evaluated precision, recall, F1-score, accuracy, and confusion matrix (`charts/confusion_matrix_lr.png`).
4. **Error Analysis**: Inspected misclassified samples to evaluate edge cases and potential domain transfer limits on unseen real-world phrasing.

## Output Files
- `sentiment_analysis.py`
- `charts/sentiment_distribution.png`
- `charts/confusion_matrix_lr.png`
- `README.md`
