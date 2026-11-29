"""Portable inference pipeline for the complaint classifier."""

import re
from pathlib import Path

import joblib
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer


ROOT = Path(__file__).resolve().parent
_STOP_WORDS = set(stopwords.words("english"))
_LEMMATIZER = WordNetLemmatizer()


def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return " ".join(
        _LEMMATIZER.lemmatize(word)
        for word in word_tokenize(text)
        if word not in _STOP_WORDS
    )


def preprocess_batch(texts):
    return [preprocess_text(text) for text in texts]


def load_pipeline():
    combined = ROOT / "complaint_pipeline.joblib"
    if combined.exists():
        return joblib.load(combined)
    return Pipeline([
        ("preprocess", FunctionTransformer(preprocess_batch, validate=False)),
        ("tfidf", joblib.load(ROOT / "tfidf_vectorizer.joblib")),
        ("classifier", joblib.load(ROOT / "complaint_classifier.joblib")),
    ])


def predict_complaint(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Complaint text must not be empty.")
    return load_pipeline().predict([text])[0]


if __name__ == "__main__":
    print(predict_complaint(input("Enter customer complaint: ")))
