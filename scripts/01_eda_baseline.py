
"""
EDA and Baseline Analysis
Performs exploratory data analysis and baseline modeling on the emotion detection dataset.
"""

import os
import json
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

# Configuration
TRAIN_PATH = "/kaggle/input/2025-sep-dl-gen-ai-project/train.csv"
TEST_PATH = "/kaggle/input/2025-sep-dl-gen-ai-project/test.csv"
LABEL_COLS = ["anger", "fear", "joy", "sadness", "surprise"]

def load_data():
    df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)
    return df, test_df

def eda(df):
    print("Dataset shape:", df.shape)
    print("\nFirst few rows:")
    print(df.head())
    print("\nLabel distribution:")
    for col in LABEL_COLS:
        print(f"{col}: {df[col].sum()} samples")
    return df

def baseline_classical_ml(df):
    X = df["text"].astype(str)
    y = df[LABEL_COLS].values

    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_tfidf = vectorizer.fit_transform(X)

    X_train, X_val, y_train, y_val = train_test_split(
        X_tfidf, y, test_size=0.2, random_state=42
    )

    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000),
        "MultinomialNB": MultinomialNB(),
        "LinearSVC": LinearSVC(max_iter=2000, random_state=42),
    }

    results = {}
    for name, model in models.items():
        classifier = OneVsRestClassifier(model)
        classifier.fit(X_train, y_train)
        y_pred = classifier.predict(X_val)
        macro_f1 = f1_score(y_val, y_pred, average="macro", zero_division=0)
        results[name] = macro_f1
        print(f"{name} - Macro F1: {macro_f1:.4f}")

    return results

if __name__ == "__main__":
    df, test_df = load_data()
    eda(df)
    baseline_classical_ml(df)
    print("\nBaseline analysis complete!")
