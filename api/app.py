"""
Sentiment Analysis API
REST API that analyzes text sentiment in real-time.

Author: Muhammad Saboor
"""

from flask import Flask, jsonify, request
from flask_cors import CORS
import pickle
import os
import re

app = Flask(__name__)
CORS(app)

MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "sentiment_model.pkl")
model = None

def load_model():
    global model
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    print("Sentiment model loaded")

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    return re.sub(r"\s+", " ", text).strip()

@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "model": "sentiment-analyzer"})

@app.route("/api/analyze", methods=["POST"])
def analyze():
    data = request.json
    if not data or not data.get("text"):
        return jsonify({"error": "Provide 'text' field"}), 400

    text = data["text"]
    cleaned = clean_text(text)
    prediction = model.predict([cleaned])[0]

    # Get confidence if available
    confidence = None
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba([cleaned])[0]
        confidence = round(float(max(probs)), 4)

    return jsonify({
        "text": text,
        "sentiment": prediction,
        "confidence": confidence,
    })

@app.route("/api/analyze-batch", methods=["POST"])
def analyze_batch():
    data = request.json
    if not data or not data.get("texts"):
        return jsonify({"error": "Provide 'texts' array"}), 400

    results = []
    for text in data["texts"]:
        cleaned = clean_text(text)
        pred = model.predict([cleaned])[0]
        results.append({"text": text, "sentiment": pred})

    summary = {}
    for r in results:
        s = r["sentiment"]
        summary[s] = summary.get(s, 0) + 1

    return jsonify({"results": results, "summary": summary, "total": len(results)})

if __name__ == "__main__":
    load_model()
    print("Sentiment API running on http://localhost:5003")
    app.run(debug=True, port=5003)
