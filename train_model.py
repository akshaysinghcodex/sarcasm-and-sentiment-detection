"""
train_model.py
---------------
Trains TWO Logistic Regression models:
  1. Sarcasm Detection  -> data/Sarcasm_Headlines_Dataset.json
  2. Sentiment Analysis -> data/sentiment140.csv

Saves:
  model/sarcasm_model.pkl
  model/sarcasm_vectorizer.pkl
  model/sentiment_model.pkl
  model/sentiment_vectorizer.pkl

Run:
  python train_model.py
"""

import os
import re
import json
import pickle
import string
import warnings
import pandas as pd
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

import nltk
from nltk.corpus import stopwords

warnings.filterwarnings("ignore")

# ---------- NLTK setup ----------
for pkg in ["stopwords", "punkt"]:
    try:
        nltk.data.find(f"corpora/{pkg}") if pkg == "stopwords" else nltk.data.find(f"tokenizers/{pkg}")
    except LookupError:
        nltk.download(pkg, quiet=True)

STOPWORDS = set(stopwords.words("english"))

DATA_DIR = "data"
MODEL_DIR = "model"
os.makedirs(MODEL_DIR, exist_ok=True)


# ---------- Text Cleaning ----------
EMOJI_PATTERN = re.compile(
    "["                       
    "\U0001F600-\U0001F64F"   # emoticons
    "\U0001F300-\U0001F5FF"   # symbols & pictographs
    "\U0001F680-\U0001F6FF"   # transport & map
    "\U0001F1E0-\U0001F1FF"   # flags
    "\U00002500-\U00002BEF"
    "\U00002702-\U000027B0"
    "\U000024C2-\U0001F251"
    "]+",
    flags=re.UNICODE,
)

def clean_text(text: str) -> str:
    """Lowercase, strip URLs/mentions/emojis/punctuation, remove stopwords."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)        # urls
    text = re.sub(r"@\w+", " ", text)                     # mentions
    text = re.sub(r"#", " ", text)                        # hash symbol only
    text = EMOJI_PATTERN.sub(" ", text)                   # emojis
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [w for w in text.split() if w not in STOPWORDS and len(w) > 1]
    return " ".join(tokens)


# ---------- Sarcasm Dataset ----------
def load_sarcasm():
    """
    Sarcasm Headlines Dataset (JSON lines):
    each line: {"is_sarcastic": 0/1, "headline": "...", "article_link": "..."}
    """
    path = os.path.join(DATA_DIR, "Sarcasm_Headlines_Dataset.json")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing {path}. Download 'Sarcasm_Headlines_Dataset.json' from Kaggle "
            "(Rishabh Misra's News Headlines Dataset For Sarcasm Detection) and place it in data/."
        )
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                # fallback: maybe it's one big JSON array
                f.seek(0)
                rows = json.load(f)
                break
    df = pd.DataFrame(rows)
    df = df.dropna(subset=["headline", "is_sarcastic"])
    df["text"] = df["headline"].astype(str).apply(clean_text)
    df = df[df["text"].str.len() > 0]
    df["label"] = df["is_sarcastic"].astype(int)
    return df[["text", "label"]]


# ---------- Sentiment Dataset ----------
def load_sentiment(sample_size: int = 100_000):
    """
    Sentiment140: 1.6M tweets. Columns: target, ids, date, flag, user, text
    target: 0 = negative, 2 = neutral, 4 = positive (most rows are 0 or 4).
    We map: 0 -> Negative, 2 -> Neutral, 4 -> Positive.
    """
    path = os.path.join(DATA_DIR, "sentiment140.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing {path}. Download Sentiment140 "
            "('training.1600000.processed.noemoticon.csv'), rename to 'sentiment140.csv', place in data/."
        )
    cols = ["target", "ids", "date", "flag", "user", "text"]
    df = pd.read_csv(path, encoding="latin-1", header=None, names=cols)
    df = df.dropna(subset=["text", "target"])

    # Sample for faster training
    if len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=42).reset_index(drop=True)

    label_map = {0: "Negative", 2: "Neutral", 4: "Positive"}
    df["label"] = df["target"].map(label_map)
    df = df.dropna(subset=["label"])
    df["text"] = df["text"].astype(str).apply(clean_text)
    df = df[df["text"].str.len() > 0]
    return df[["text", "label"]]


# ---------- Trainer ----------
def train(name, df, label_col="label"):
    print(f"\n=== Training {name} model on {len(df)} samples ===")
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df[label_col], test_size=0.2, random_state=42, stratify=df[label_col]
    )

    vectorizer = TfidfVectorizer(
        max_features=20000,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=1000, n_jobs=-1, C=1.0)
    model.fit(X_train_vec, y_train)

    preds = model.predict(X_test_vec)
    acc = accuracy_score(y_test, preds)
    print(f"{name} accuracy: {acc:.4f}")
    print(classification_report(y_test, preds, zero_division=0))
    print("Confusion matrix:\n", confusion_matrix(y_test, preds))

    return model, vectorizer


def save(obj, filename):
    path = os.path.join(MODEL_DIR, filename)
    with open(path, "wb") as f:
        pickle.dump(obj, f)
    print(f"Saved -> {path}")


def main():
    # Sarcasm
    sarcasm_df = load_sarcasm()
    sarcasm_model, sarcasm_vec = train("Sarcasm", sarcasm_df)
    save(sarcasm_model, "sarcasm_model.pkl")
    save(sarcasm_vec,   "sarcasm_vectorizer.pkl")

    # Sentiment
    sentiment_df = load_sentiment()
    sentiment_model, sentiment_vec = train("Sentiment", sentiment_df)
    save(sentiment_model, "sentiment_model.pkl")
    save(sentiment_vec,   "sentiment_vectorizer.pkl")

    print("\nAll models trained and saved successfully.")


if __name__ == "__main__":
    main()
