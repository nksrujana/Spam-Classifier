"""Train and compare 3 classifiers. Run:  python -m src.train"""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.data import load_data
from src.eda import compute_eda

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "results"


def _tfidf():
    return TfidfVectorizer(lowercase=True, stop_words="english",
                           ngram_range=(1, 2), min_df=2, sublinear_tf=True)


def make_models() -> dict:
    return {
        "Naive Bayes": Pipeline([("tfidf", _tfidf()),
                                 ("clf", MultinomialNB(alpha=0.1))]),
        "Logistic Regression": Pipeline([("tfidf", _tfidf()),
                                         ("clf", LogisticRegression(
                                             C=10, max_iter=1000,
                                             class_weight="balanced",
                                             random_state=SEED))]),
        "Linear SVM": Pipeline([("tfidf", _tfidf()),
                                ("clf", LinearSVC(C=1.0, class_weight="balanced",
                                                  random_state=SEED))]),
    }


def model_path(name: str) -> Path:
    return MODEL_DIR / (name.replace(" ", "_").lower() + ".joblib")


def run_all(verbose: bool = True) -> pd.DataFrame:
    MODEL_DIR.mkdir(exist_ok=True)
    RESULT_DIR.mkdir(exist_ok=True)

    df = load_data()
    with open(RESULT_DIR / "eda.json", "w") as f:
        json.dump(compute_eda(df), f)

    X_tr, X_te, y_tr, y_te = train_test_split(
        df["text"], df["y"], test_size=0.2, stratify=df["y"], random_state=SEED)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    rows, cms = [], {}
    for name, model in make_models().items():
        if verbose:
            print(f"Training {name} ...")
        cv = cross_validate(model, X_tr, y_tr, cv=skf,
                            scoring=["accuracy", "precision", "recall", "f1"])
        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)
        cm = confusion_matrix(y_te, pred)
        cms[name] = cm.tolist()
        tn, fp, fn, tp = cm.ravel()
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_te, pred),
            "Precision": precision_score(y_te, pred),
            "Recall": recall_score(y_te, pred),
            "F1": f1_score(y_te, pred),
            "CV F1 mean": cv["test_f1"].mean(),
            "CV F1 std": cv["test_f1"].std(),
            "False Positives": int(fp),
            "False Negatives": int(fn),
        })
        joblib.dump(model, model_path(name))

    table = pd.DataFrame(rows)
    table.to_csv(RESULT_DIR / "comparison_table.csv", index=False)
    with open(RESULT_DIR / "confusion.json", "w") as f:
        json.dump(cms, f)
    if verbose:
        print("\n", table.round(4).to_string(index=False))
    return table


if __name__ == "__main__":
    run_all()
