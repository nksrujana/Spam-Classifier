# Spam (SMS) Classifier Comparison

Compares Multinomial Naive Bayes, Logistic Regression and Linear SVM (all on TF-IDF)
on the UCI SMS Spam Collection, with a Streamlit dashboard.

## Run in VS Code

1. Open the `spam_project` folder in VS Code (File > Open Folder).
2. Open a terminal (Ctrl + `) and create a virtual environment:
   ```
   python -m venv venv
   venv\Scripts\activate          # Windows
   source venv/bin/activate       # macOS / Linux
   ```
3. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
4. Train the models (downloads the dataset automatically):
   ```
   python -m src.train
   ```
   If the download is blocked, get the dataset from
   https://archive.ics.uci.edu/dataset/228/sms+spam+collection and place the file
   `SMSSpamCollection` inside the `data/` folder.
5. Launch the app:
   ```
   streamlit run app.py
   ```
   It opens at http://localhost:8501. If you skip step 4, the app offers a "Train models now" button.

## Structure
```
app.py            Streamlit dashboard (analysis, comparison, live demo, report)
src/data.py       dataset download and loading
src/eda.py        spam ratio, message length, common words (hash map / Counter)
src/train.py      3 pipelines, cross-validation, metrics, saved models
models/           trained .joblib files (created by training)
results/          comparison_table.csv, eda.json, confusion.json
```
