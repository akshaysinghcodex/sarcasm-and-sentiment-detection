# Sarcasm & Sentiment Analysis for Social Media Posts
> This project applies core NLP text-classification concepts from NVIDIA Deep Learning Institute's certification, 
> [Introduction to Transformer-Based Natural Language Processing](https://learn.nvidia.com/certificates?id=9-qyl8gET_uEn1UVZnSVhw).

A complete end-to-end mini ML project:

- **Two Logistic Regression models** (TF-IDF features) — one for **sentiment**, one for **sarcasm**.
- **Flask REST API** that loads both `.pkl` models and exposes `/predict`.
- **HTML/CSS/JS frontend** that calls the API and shows results live.

---

## Project Structure

```
project/
├── data/
│   ├── README.txt
│   ├── Sarcasm_Headlines_Dataset.json     # you download
│   └── sentiment140.csv                    # you download
├── model/                                  # created by training
│   ├── sarcasm_model.pkl
│   ├── sarcasm_vectorizer.pkl
│   ├── sentiment_model.pkl
│   └── sentiment_vectorizer.pkl
├── backend/
│   └── app.py
├── frontend/
│   └── index.html
├── train_model.py
├── requirements.txt
└── README.md
```

---

##  Step-by-step: How to Run

### 1) Install Python dependencies

```bash
pip install -r requirements.txt
```

> First run will also auto-download NLTK `stopwords`.

### 2) Download the datasets

Place these two files inside the `data/` folder:

| File | Source |
|------|--------|
| `Sarcasm_Headlines_Dataset.json` | [Kaggle – News Headlines Dataset For Sarcasm Detection](https://www.kaggle.com/datasets/rmisra/news-headlines-dataset-for-sarcasm-detection) |
| `sentiment140.csv` | [Kaggle – Sentiment140](https://www.kaggle.com/datasets/kazanova/sentiment140) (rename `training.1600000.processed.noemoticon.csv` → `sentiment140.csv`) |

### 3) Train the models

```bash
python train_model.py
```

This will:
- Clean & preprocess text (lowercase, strip URLs/mentions/emojis/punctuation, remove stopwords).
- Vectorize with TF-IDF (1–2 grams, top 20k features).
- Train two `LogisticRegression` models with an 80/20 train-test split.
- Print **accuracy**, **classification report**, and **confusion matrix**.
- Save 4 pickle files into `model/`.

### 4) Start the backend API

```bash
python backend/app.py
```

The server runs on `http://localhost:5000`.

Test it directly:
```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"Oh great, another Monday. Just what I needed."}'
```

Example response:
```json
{
  "sentiment": "Negative",
  "sarcasm": "Yes",
  "sentiment_confidence": 0.78,
  "sarcasm_confidence": 0.81,
  "input": "Oh great, another Monday. Just what I needed."
}
```

### 5) Open the frontend

Two options:

- **Easy:** open `http://localhost:5000/` in your browser — Flask serves the page itself.
- **Or:** double-click `frontend/index.html`. (CORS is already enabled.)

Type a post, hit **Analyze**, and you'll see Sentiment + Sarcasm with confidence scores.

---

##  How it Works

1. **Preprocessing** (`clean_text` in `train_model.py`)
   - Lowercase
   - Strip URLs, mentions, hashtags-symbol, emojis, punctuation, digits
   - Remove English stopwords (NLTK)
2. **Feature extraction:** `TfidfVectorizer(max_features=20000, ngram_range=(1,2))`
3. **Models:** `LogisticRegression(max_iter=1000)`
4. **Serving:** Flask loads pickled models once at startup; `/predict` returns JSON for any input.

---

##  Bonus Features Included

-  **Emoji handling** (stripped via Unicode regex)
-  **Hinglish-friendly** — TF-IDF works on any romanized tokens; preprocessing doesn't drop non-English Latin words
-  **Confidence scores** for both predictions
- **Combined response** — sentiment + sarcasm in one API call
- **Polished dark UI** with gradient accents

---

##  Troubleshooting

- *"Model file not found"* → Run `python train_model.py` first.
- *"Could not reach the API"* in the UI → Make sure `python backend/app.py` is running on port 5000.
- *NLTK download issue* → Run once: `python -c "import nltk; nltk.download('stopwords')"`.
- *Sentiment140 takes too long to train* → The script already samples 100k rows; lower `sample_size` in `load_sentiment()` if needed.

---

Made for learning. Have fun shipping it! 
