"""
NLP Sentiment Analyzer
Classifies product reviews as Positive, Negative, or Neutral using
Natural Language Processing and Machine Learning.

Author: Muhammad Saboor
"""

import pandas as pd
import numpy as np
import json
import os
import pickle
import re
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")

for d in [DATA_DIR, MODEL_DIR]:
    os.makedirs(d, exist_ok=True)

plt.rcParams.update({"figure.facecolor": "#0f172a", "axes.facecolor": "#1e293b",
                      "text.color": "#f1f5f9", "axes.labelcolor": "#94a3b8",
                      "xtick.color": "#64748b", "ytick.color": "#64748b"})


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1: Generate Review Dataset
# ══════════════════════════════════════════════════════════════════════════════

def generate_reviews(n=5000):
    """Generate realistic product review dataset."""
    print("=" * 60)
    print("STEP 1: Generating Review Dataset")
    print("=" * 60)
    np.random.seed(42)

    positive_templates = [
        "Absolutely love this product! {adj} quality and {adj2} delivery.",
        "Best purchase I've made this year. The {noun} is {adj} and works perfectly.",
        "Five stars! {adj} product, arrived quickly and exactly as described.",
        "Highly recommend! The quality is {adj} and customer service was {adj2}.",
        "This {noun} exceeded my expectations. {adj} value for money.",
        "So happy with this purchase. The {noun} is {adj} and well-made.",
        "Would definitely buy again. {adj} quality and {adj2} packaging.",
        "Great {noun}! Works exactly as advertised. Very {adj}.",
        "Impressed with the quality. {adj} product for the price.",
        "Perfect! Just what I needed. {adj} and arrived on time.",
        "Outstanding quality. This {noun} is {adj} and durable.",
        "Couldn't be happier! The {noun} is {adj} and looks great.",
    ]

    negative_templates = [
        "Very disappointed with this product. {adj} quality and {adj2} packaging.",
        "Would not recommend. The {noun} broke after {time}.",
        "Terrible experience. Product arrived {adj} and customer service was {adj2}.",
        "One star. The {noun} is nothing like the description. {adj} quality.",
        "Waste of money. The {noun} stopped working after {time}.",
        "Very {adj} product. Not worth the price at all.",
        "Returned immediately. Quality was {adj} and it looked {adj2}.",
        "Do not buy this {noun}. Completely {adj} and {adj2}.",
        "Worst purchase ever. The {noun} is {adj} and cheaply made.",
        "Extremely {adj}. The product doesn't work as described.",
        "Horrible quality. Fell apart after {time}. Very {adj}.",
        "Save your money. This {noun} is {adj} and poorly designed.",
    ]

    neutral_templates = [
        "The {noun} is okay. Not great, not terrible. Does the job.",
        "Average product. The quality is {adj} but could be better.",
        "It's fine for the price. The {noun} works but nothing special.",
        "Decent {noun}. Some things are good, some could improve.",
        "Mixed feelings about this. The {noun} is {adj} but {issue}.",
        "It's alright. Expected more for the price but it works.",
        "Not bad, not amazing. The {noun} is functional.",
        "Standard quality. Nothing wrong but nothing impressive either.",
    ]

    pos_adj = ["excellent", "amazing", "fantastic", "superb", "outstanding", "brilliant", "wonderful", "great", "perfect", "incredible"]
    neg_adj = ["terrible", "awful", "horrible", "poor", "disappointing", "dreadful", "useless", "broken", "cheap", "flimsy"]
    neu_adj = ["decent", "okay", "average", "standard", "acceptable", "reasonable", "fair", "ordinary"]
    nouns = ["product", "item", "device", "gadget", "purchase", "order"]
    times = ["one day", "two days", "a week", "two weeks", "a month"]
    issues = ["shipping was slow", "the color was off", "it's a bit heavy", "packaging was damaged"]

    records = []
    for i in range(n):
        r = np.random.random()
        if r < 0.45:  # Positive
            template = np.random.choice(positive_templates)
            text = template.format(adj=np.random.choice(pos_adj), adj2=np.random.choice(pos_adj),
                                    noun=np.random.choice(nouns), time=np.random.choice(times),
                                    issue=np.random.choice(issues))
            sentiment = "positive"
            rating = np.random.choice([4, 5], p=[0.3, 0.7])
        elif r < 0.80:  # Negative
            template = np.random.choice(negative_templates)
            text = template.format(adj=np.random.choice(neg_adj), adj2=np.random.choice(neg_adj),
                                    noun=np.random.choice(nouns), time=np.random.choice(times),
                                    issue=np.random.choice(issues))
            sentiment = "negative"
            rating = np.random.choice([1, 2], p=[0.6, 0.4])
        else:  # Neutral
            template = np.random.choice(neutral_templates)
            text = template.format(adj=np.random.choice(neu_adj), noun=np.random.choice(nouns),
                                    time=np.random.choice(times), issue=np.random.choice(issues))
            sentiment = "neutral"
            rating = 3

        records.append({"review_id": i + 1, "text": text, "sentiment": sentiment, "rating": rating})

    df = pd.DataFrame(records)
    df.to_csv(os.path.join(DATA_DIR, "reviews.csv"), index=False)

    print(f"  Generated {len(df):,} reviews")
    print(f"  Sentiment distribution: {df['sentiment'].value_counts().to_dict()}")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2: Text Preprocessing
# ══════════════════════════════════════════════════════════════════════════════

def clean_text(text):
    """Clean and preprocess review text."""
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def preprocess(df):
    """Preprocess text data for ML."""
    print("\n" + "=" * 60)
    print("STEP 2: Text Preprocessing")
    print("=" * 60)

    df["clean_text"] = df["text"].apply(clean_text)
    df["word_count"] = df["clean_text"].apply(lambda x: len(x.split()))

    print(f"  Avg word count: {df['word_count'].mean():.1f}")

    X = df["clean_text"]
    y = df["sentiment"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                          random_state=42, stratify=y)
    print(f"  Train: {len(X_train):,} | Test: {len(X_test):,}")
    return X_train, X_test, y_train, y_test


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3: Train NLP Models
# ══════════════════════════════════════════════════════════════════════════════

def train_nlp_models(X_train, X_test, y_train, y_test):
    """Train and compare text classification models."""
    print("\n" + "=" * 60)
    print("STEP 3: Training NLP Models")
    print("=" * 60)

    pipelines = {
        "Naive Bayes + TF-IDF": Pipeline([
            ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2), stop_words="english")),
            ("clf", MultinomialNB(alpha=0.1)),
        ]),
        "Logistic Regression + TF-IDF": Pipeline([
            ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2), stop_words="english")),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        "Linear SVM + TF-IDF": Pipeline([
            ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2), stop_words="english")),
            ("clf", LinearSVC(max_iter=2000, random_state=42)),
        ]),
    }

    results = {}
    best_name = None
    best_acc = 0

    for name, pipeline in pipelines.items():
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True)
        cm = confusion_matrix(y_test, y_pred)

        results[name] = {"pipeline": pipeline, "accuracy": acc, "report": report, "confusion_matrix": cm}

        if acc > best_acc:
            best_acc = acc
            best_name = name

        print(f"\n  {name}: Accuracy = {acc:.4f}")
        print(f"    {classification_report(y_test, y_pred)}")

    print(f"\n  BEST MODEL: {best_name} ({best_acc:.4f})")

    # Save best model
    with open(os.path.join(MODEL_DIR, "sentiment_model.pkl"), "wb") as f:
        pickle.dump(results[best_name]["pipeline"], f)

    # Save metrics
    metrics = {name: {"accuracy": round(r["accuracy"], 4)} for name, r in results.items()}
    with open(os.path.join(MODEL_DIR, "metrics.json"), "w") as f:
        json.dump({"best_model": best_name, "models": metrics}, f, indent=2)

    # Confusion matrix plot
    fig, ax = plt.subplots(figsize=(8, 6))
    labels = ["negative", "neutral", "positive"]
    sns.heatmap(results[best_name]["confusion_matrix"], annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=ax, annot_kws={"size": 14})
    ax.set_title(f"Confusion Matrix ({best_name})", fontsize=14, fontweight="bold", color="#f1f5f9")
    ax.set_ylabel("Actual")
    ax.set_xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, "confusion_matrix.png"), dpi=150, bbox_inches="tight")
    plt.close()

    print(f"\n  Model saved to {MODEL_DIR}/sentiment_model.pkl")
    return results, best_name


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4: Prediction Function
# ══════════════════════════════════════════════════════════════════════════════

def predict_sentiment(texts):
    """Load model and predict sentiment for new texts."""
    with open(os.path.join(MODEL_DIR, "sentiment_model.pkl"), "rb") as f:
        model = pickle.load(f)

    if isinstance(texts, str):
        texts = [texts]

    cleaned = [clean_text(t) for t in texts]
    predictions = model.predict(cleaned)

    return [{"text": t, "sentiment": p} for t, p in zip(texts, predictions)]


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    df = generate_reviews(5000)
    X_train, X_test, y_train, y_test = preprocess(df)
    results, best = train_nlp_models(X_train, X_test, y_train, y_test)

    # Demo predictions
    print("\n" + "=" * 60)
    print("DEMO PREDICTIONS")
    print("=" * 60)

    test_reviews = [
        "This product is absolutely amazing! Best purchase ever!",
        "Terrible quality. Broke after one day. Total waste of money.",
        "It's okay. Nothing special but it works fine.",
        "I love this so much! Excellent quality and fast shipping!",
        "Worst product I've ever bought. Completely useless.",
    ]

    for result in predict_sentiment(test_reviews):
        print(f"  [{result['sentiment'].upper():>8}] {result['text']}")


if __name__ == "__main__":
    main()
