"""Classical Machine Learning Models"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

TRAIN_PATH = "/kaggle/input/2025-sep-dl-gen-ai-project/train.csv"
TEST_PATH = "/kaggle/input/2025-sep-dl-gen-ai-project/test.csv"
LABEL_COLS = ["anger", "fear", "joy", "sadness", "surprise"]

def train_classical_models():
    df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    X = df["text"].astype(str)
    y = df[LABEL_COLS].values

    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2)
    X_tfidf = vectorizer.fit_transform(X)

    X_train, X_val, y_train, y_val = train_test_split(
        X_tfidf, y, test_size=0.2, random_state=42
    )

    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
        "MultinomialNB": MultinomialNB(),
        "LinearSVC": LinearSVC(max_iter=2000, random_state=42),
    }

    for model_name, model in models.items():
        print(f"\nTraining {model_name}...")
        classifier = OneVsRestClassifier(model)
        classifier.fit(X_train, y_train)

        y_pred = classifier.predict(X_val)
        macro_f1 = f1_score(y_val, y_pred, average="macro", zero_division=0)

        print(f"{model_name} - Macro F1: {macro_f1:.4f}")

        for i, col in enumerate(LABEL_COLS):
            label_f1 = f1_score(y_val[:, i], y_pred[:, i], zero_division=0)
            print(f"  {col}: {label_f1:.4f}")

if __name__ == "__main__":
    train_classical_models()
    print("\nClassical ML training complete!")
