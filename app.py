"""Streamlit app. Run:  streamlit run app.py"""
import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.train import MODEL_DIR, RESULT_DIR, make_models, model_path, run_all

st.set_page_config(page_title="Spam Classifier Comparison", page_icon="📩", layout="wide")


# ---------- helpers ----------
def artifacts_ready() -> bool:
    needed = [RESULT_DIR / "eda.json", RESULT_DIR / "comparison_table.csv",
              RESULT_DIR / "confusion.json"] + [model_path(n) for n in make_models()]
    return all(p.exists() for p in needed)


@st.cache_data
def load_eda():
    with open(RESULT_DIR / "eda.json") as f:
        return json.load(f)


@st.cache_data
def load_table():
    return pd.read_csv(RESULT_DIR / "comparison_table.csv")


@st.cache_data
def load_conf():
    with open(RESULT_DIR / "confusion.json") as f:
        return json.load(f)


@st.cache_resource
def load_models():
    return {n: joblib.load(model_path(n)) for n in make_models()}


# ---------- sidebar ----------
st.sidebar.title("📩 Spam Classifier")
page = st.sidebar.radio("Go to", ["Dataset Analysis", "Model Comparison",
                                  "Try It Live", "Report"])
st.sidebar.caption("Dataset: SMS Spam Collection (UCI)")

# ---------- first run: train ----------
if not artifacts_ready():
    st.title("Spam Email (SMS) Classifier Comparison")
    st.info("No trained models found yet. Training downloads the UCI dataset "
            "(if needed) and takes under a minute.")
    if st.button("Train models now", type="primary"):
        with st.spinner("Downloading data and training 3 models..."):
            run_all(verbose=False)
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()
    st.stop()

eda, table, conf = load_eda(), load_table(), load_conf()

# ---------- page 1: EDA ----------
if page == "Dataset Analysis":
    st.title("Dataset Analysis")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Messages", f"{eda['n_messages']:,}")
    c2.metric("Spam", f"{eda['counts']['spam']:,}", f"{eda['pct']['spam']}%")
    c3.metric("Ham", f"{eda['counts']['ham']:,}", f"{eda['pct']['ham']}%")
    c4.metric("Duplicates", eda["n_duplicates"])
    st.warning(f"The data is imbalanced ({eda['pct']['ham']}% ham), so accuracy alone is "
               "misleading. Precision and recall on the spam class matter more.")

    st.subheader("Class distribution")
    st.bar_chart(pd.Series(eda["counts"], name="messages"))

    st.subheader("Message length (characters)")
    labels = [f"{a}-{b}" for a, b in zip(eda["hist_bins"][:-1], eda["hist_bins"][1:])]
    hist = pd.DataFrame({"ham": eda["hist"]["ham"], "spam": eda["hist"]["spam"]}, index=labels)
    st.bar_chart(hist)
    length = pd.DataFrame(eda["length"]).T.rename(columns={
        "char_mean": "Avg chars", "char_median": "Median chars",
        "char_max": "Max chars", "word_mean": "Avg words"})
    st.dataframe(length)

    st.subheader("Most common words")
    left, right = st.columns(2)
    for col, lbl in ((left, "spam"), (right, "ham")):
        words = pd.DataFrame(eda["top_words"][lbl], columns=["word", "count"]).set_index("word")
        col.markdown(f"**Top words in {lbl}**")
        col.bar_chart(words)

# ---------- page 2: comparison ----------
elif page == "Model Comparison":
    st.title("Model Comparison")
    show = table.set_index("Model")
    st.subheader("Test-set results")
    st.dataframe(show.style.format({"Accuracy": "{:.4f}", "Precision": "{:.4f}",
                                    "Recall": "{:.4f}", "F1": "{:.4f}",
                                    "CV F1 mean": "{:.4f}", "CV F1 std": "{:.4f}"})
                 .highlight_max(subset=["Accuracy", "Precision", "Recall", "F1"],
                                color="#c6f6d5"))
    st.bar_chart(show[["Accuracy", "Precision", "Recall", "F1"]])

    st.subheader("Confusion matrices")
    cols = st.columns(3)
    for col, (name, cm) in zip(cols, conf.items()):
        df_cm = pd.DataFrame(cm, index=["Actual ham", "Actual spam"],
                             columns=["Pred ham", "Pred spam"])
        col.markdown(f"**{name}**")
        col.dataframe(df_cm)

    if st.button("Retrain all models"):
        with st.spinner("Training..."):
            run_all(verbose=False)
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()

# ---------- page 3: live demo ----------
elif page == "Try It Live":
    st.title("Try It Live")
    models = load_models()
    examples = {
        "Spam example": "WINNER!! You have been selected for a free 1000 prize. Call now to claim!",
        "Ham example": "Hey, are we still meeting for lunch at 1? Let me know.",
    }
    choice = st.selectbox("Load an example", ["(type your own)"] + list(examples))
    default = examples.get(choice, "")
    text = st.text_area("Message", value=default, height=120)

    if st.button("Classify", type="primary") and text.strip():
        rows = []
        for name, m in models.items():
            pred = int(m.predict([text])[0])
            clf = m.named_steps["clf"]
            if hasattr(clf, "predict_proba"):
                score = f"{m.predict_proba([text])[0][1]:.1%} spam probability"
            else:
                score = f"decision score {m.decision_function([text])[0]:+.2f} (>0 = spam)"
            rows.append({"Model": name, "Prediction": "🚨 SPAM" if pred else "✅ HAM",
                         "Confidence": score})
        st.dataframe(pd.DataFrame(rows).set_index("Model"))

        # Which words push Logistic Regression towards spam
        lr = models["Logistic Regression"]
        vec, clf = lr.named_steps["tfidf"], lr.named_steps["clf"]
        X = vec.transform([text])
        feats = np.array(vec.get_feature_names_out())
        contrib = X.toarray()[0] * clf.coef_[0]
        idx = np.argsort(-np.abs(contrib))[:8]
        idx = [i for i in idx if contrib[i] != 0]
        if idx:
            st.subheader("Words driving the Logistic Regression decision")
            st.bar_chart(pd.DataFrame({"contribution (+ = spam)": contrib[idx]},
                                      index=feats[idx]))

# ---------- page 4: report ----------
else:
    st.title("Report")
    show = table.set_index("Model")
    best_f1 = show["F1"].idxmax()
    best_p = show["Precision"].idxmax()
    best_r = show["Recall"].idxmax()
    fewest_fp = show["False Positives"].idxmin()

    st.markdown(f"""
### 1. Data
{eda['n_messages']:,} SMS messages: **{eda['pct']['spam']}% spam** and
**{eda['pct']['ham']}% ham**. Spam averages **{eda['length']['spam']['char_mean']}** characters
vs **{eda['length']['ham']['char_mean']}** for ham. Spam is longer because it packs in offers,
prices and calls to action. Spam vocabulary is promotional
({', '.join(w for w, _ in eda['top_words']['spam'][:6])}), while ham is conversational
({', '.join(w for w, _ in eda['top_words']['ham'][:6])}).

### 2. Method
80/20 stratified split, 5-fold cross-validation on the training portion, TF-IDF features
(unigrams and bigrams), and three classifiers: Multinomial Naive Bayes, Logistic Regression
and Linear SVM.

### 3. Findings
- Best F1: **{best_f1}** (F1 = {show.loc[best_f1, 'F1']:.4f})
- Best precision: **{best_p}** ({show.loc[best_p, 'Precision']:.4f})
- Best recall: **{best_r}** ({show.loc[best_r, 'Recall']:.4f})
- Fewest legitimate messages wrongly blocked: **{fewest_fp}**
  ({int(show.loc[fewest_fp, 'False Positives'])} false positives)

### 4. Which model works best, and why?
**{best_f1}** gives the best balance of precision and recall on this data.
TF-IDF text is high-dimensional and close to linearly separable, so linear models
(SVM and Logistic Regression) fit it well. Naive Bayes is the fastest and is strong on
precision because it models per-class word frequencies, but its independence assumption can
cost recall. In spam filtering, blocking a real message (false positive) is usually worse than
missing a spam, so precision should carry extra weight when picking the final model.

### 5. Limitations
Small English-only dataset in SMS style. Future work: character n-grams, embeddings,
and decision-threshold tuning.
""")
