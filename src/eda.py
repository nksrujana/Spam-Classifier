"""Exploratory data analysis: spam ratio, message length, common words."""
import re
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

BINS = list(range(0, 420, 20))  # character-length histogram bins


def tokenize(text: str) -> list:
    return re.findall(r"[a-z']+", text.lower())


def top_words(texts, n: int = 15) -> list:
    """Word frequencies using a hash map (Counter): O(total tokens)."""
    counter = Counter()
    for t in texts:
        counter.update(w for w in tokenize(t)
                       if w not in ENGLISH_STOP_WORDS and len(w) > 2)
    return counter.most_common(n)


def compute_eda(df: pd.DataFrame) -> dict:
    df = df.copy()
    df["char_len"] = df["text"].str.len()
    df["word_len"] = df["text"].apply(lambda s: len(tokenize(s)))

    counts = df["label"].value_counts().to_dict()
    out = {
        "n_messages": int(len(df)),
        "n_duplicates": int(df.duplicated().sum()),
        "counts": {k: int(v) for k, v in counts.items()},
        "pct": {k: round(v / len(df) * 100, 2) for k, v in counts.items()},
        "length": {},
        "hist_bins": BINS,
        "hist": {},
        "top_words": {},
    }
    for lbl in ("ham", "spam"):
        sub = df[df.label == lbl]
        out["length"][lbl] = {
            "char_mean": round(float(sub["char_len"].mean()), 1),
            "char_median": float(sub["char_len"].median()),
            "char_max": int(sub["char_len"].max()),
            "word_mean": round(float(sub["word_len"].mean()), 1),
        }
        clipped = np.clip(sub["char_len"], 0, BINS[-1] - 1)
        out["hist"][lbl] = np.histogram(clipped, bins=BINS)[0].tolist()
        out["top_words"][lbl] = top_words(sub["text"], 20)
    return out
