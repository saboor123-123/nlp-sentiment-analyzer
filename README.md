# NLP Sentiment Analyzer

A Natural Language Processing project that classifies product reviews as **Positive**, **Negative**, or **Neutral**. Uses TF-IDF vectorization and compares multiple ML classifiers. Includes a deployable REST API.

![Python](https://img.shields.io/badge/Python-NLP-blue?logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?logo=scikit-learn)
![Flask](https://img.shields.io/badge/Flask-API-green?logo=flask)

## Features

- Text preprocessing pipeline (cleaning, tokenization, TF-IDF)
- Compares 3 NLP models: Naive Bayes, Logistic Regression, Linear SVM
- N-gram analysis (unigrams + bigrams)
- Confusion matrix visualization
- REST API for real-time sentiment analysis
- Batch prediction endpoint

## How to Run

```bash
pip install pandas scikit-learn matplotlib seaborn flask flask-cors

# Train the model
python src/sentiment_model.py

# Start the API
python api/app.py
```

## API Usage

```bash
curl -X POST http://localhost:5003/api/analyze \
  -H "Content-Type: application/json" \
  -d '{"text": "This product is amazing! Best purchase ever!"}'
```

## Skills Demonstrated

- Natural Language Processing (NLP)
- Text classification (TF-IDF + ML)
- sklearn Pipeline architecture
- API deployment for ML models

## Author

**Muhammad Saboor** - [GitHub](https://github.com/saboor123-123)
