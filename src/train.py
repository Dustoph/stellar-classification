"""Train stellar classifiers and keep the best one.

Compares three algorithms on SDSS photometric features:
    - Logistic Regression (scaled)
    - Random Forest
    - XGBoost

Saves the best pipeline to models/model.pkl and prints a full report.
"""

import sys
import time

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier

from preprocess import TARGET, clean


def build_pipeline(model, scale=False):
    steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scale", StandardScaler()))
    steps.append(("clf", model))
    return Pipeline(steps)


MODELS = {
    "logistic_regression": (
        LogisticRegression(max_iter=1000, C=1.0),
        True,
    ),
    "random_forest": (
        RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42),
        False,
    ),
    "xgboost": (
        XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.06,
            subsample=0.8,
            colsample_bytree=0.8,
            n_jobs=-1,
            random_state=42,
        ),
        False,
    ),
}


def main():
    df = clean(pd.read_csv("data/star_sample.csv", low_memory=False))
    print(f"Rows: {len(df)} | {TARGET} distribution:")
    print(df[TARGET].value_counts().to_string())
    X_train, X_test, y_train, y_test = train_test_split(
        df.drop(columns=[TARGET]),
        df[TARGET],
        test_size=0.2,
        stratify=df[TARGET],
        random_state=42,
    )
    print(f"\nTrain: {len(X_train)} | Test: {len(X_test)}")

    label_encoder = LabelEncoder()
    y_train_enc = label_encoder.fit_transform(y_train)
    y_test_enc = label_encoder.transform(y_test)

    best_name, best_acc, best_pipe = None, 0.0, None
    for name, (model, scale) in MODELS.items():
        pipe = build_pipeline(model, scale)
        t0 = time.time()
        pipe.fit(X_train, y_train_enc)
        acc = accuracy_score(y_test_enc, pipe.predict(X_test))
        print(f"{name:20s} test accuracy = {acc:.4f}  ({time.time() - t0:.1f}s)")
        if acc > best_acc:
            best_name, best_acc, best_pipe = name, acc, pipe

    print(f"\nBest model: {best_name} ({best_acc:.4f})")
    print(
        classification_report(
            y_test_enc,
            best_pipe.predict(X_test),
            target_names=list(label_encoder.classes_),
        )
    )
    joblib.dump(
        {"pipeline": best_pipe, "classes": list(label_encoder.classes_)},
        "models/model.pkl",
    )
    print("Saved to models/model.pkl")


if __name__ == "__main__":
    sys.exit(main())
