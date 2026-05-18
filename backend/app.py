"""
backend/app.py
---------------
Flask API serving sarcasm + sentiment predictions with transformer models.

Endpoints:
  GET  /            -> health check
  POST /predict     -> { "text": "..." } -> { "sentiment": "...", "sarcasm": "..." }

Run:
  python backend/app.py
Then open frontend/index.html in your browser.
"""

import html
import os
import re

import torch
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from transformers import pipeline


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SENTIMENT_TASK = "sentiment-analysis"
SENTIMENT_MODEL = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
SARCASM_MODEL = "cardiffnlp/twitter-roberta-base-irony"
DEVICE = 0 if torch.cuda.is_available() else -1


def normalize_text(text: str) -> str:
    """Keep social-text cues while lightly normalizing noisy input."""
    if not isinstance(text, str):
        return ""

    text = html.unescape(text).strip()
    text = re.sub(r"https?://\S+|www\.\S+", " URL ", text)
    text = re.sub(r"@\w+", " @user ", text)
    text = re.sub(r"\s+", " ", text)
    return text


def load_models():
    print("Loading transformer pipelines...")

    sentiment_pipe = pipeline(
        SENTIMENT_TASK,
        model=SENTIMENT_MODEL,
        tokenizer=SENTIMENT_MODEL,
        device=DEVICE,
    )
    sarcasm_pipe = pipeline(
        "text-classification",
        model=SARCASM_MODEL,
        tokenizer=SARCASM_MODEL,
        device=DEVICE,
    )

    print("Transformer pipelines loaded.")
    return sentiment_pipe, sarcasm_pipe


sentiment_pipeline, sarcasm_pipeline = load_models()


def map_sentiment(label: str) -> str:
    value = (label or "").upper()
    if "POS" in value:
        return "Positive"
    if "NEG" in value:
        return "Negative"
    return label.title() if label else "Neutral"


def map_sarcasm(label: str) -> str:
    value = (label or "").upper()
    return "Yes" if value in {"LABEL_1", "IRONY"} else "No"


def predict_text(text: str) -> dict:
    normalized = normalize_text(text)
    if not normalized:
        return {"sentiment": "Negative", "sarcasm": "No"}

    sentiment_result = sentiment_pipeline(normalized, truncation=True)[0]
    sarcasm_result = sarcasm_pipeline(normalized, truncation=True)[0]

    return {
        "sentiment": map_sentiment(sentiment_result.get("label")),
        "sarcasm": map_sarcasm(sarcasm_result.get("label")),
    }


app = Flask(__name__, static_folder=os.path.join(ROOT, "frontend"), static_url_path="")
CORS(app)


@app.route("/", methods=["GET"])
def home():
    index_path = os.path.join(ROOT, "frontend", "index.html")
    if os.path.exists(index_path):
        return send_from_directory(os.path.join(ROOT, "frontend"), "index.html")
    return jsonify({"status": "ok", "message": "Sarcasm + Sentiment API running."})


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()

    if not text:
        return jsonify({"error": "Field 'text' is required."}), 400

    return jsonify(predict_text(text))


if __name__ == "__main__":
    # Disable the Flask reloader so transformer models initialize only once.
    app.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False)
