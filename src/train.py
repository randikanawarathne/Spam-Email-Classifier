"""Load the data, split it, and train the spam classifier."""

import csv
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from .preprocess import preprocess

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "SMSSpamCollection"
MODEL_PATH = BASE_DIR / "models" / "spam_classifier.pkl"


def load_dataset(path=DATA_PATH) -> pd.DataFrame:
    """Load messages and drop any that are identical after preprocessing.

    Without this, copies of one spam template could land in both the training
    and test sets and inflate the score.
    """
    df = pd.read_csv(path, sep="\t", names=["label", "text"], quoting=csv.QUOTE_NONE, encoding="utf-8")
    df["processed"] = df["text"].map(preprocess)
    return df[df["processed"] != ""].drop_duplicates("processed").reset_index(drop=True)


def split(df: pd.DataFrame):
    """Return (X_train, X_test, y_train, y_test). The fixed seed keeps the test set the same."""
    return train_test_split(df["processed"], df["label"], test_size=0.2, random_state=42, stratify=df["label"])


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
        ("classifier", MultinomialNB(alpha=0.1)),
    ])


def train_model(data_path=DATA_PATH, model_path=MODEL_PATH) -> Pipeline:
    """Train on the training set only and save the model."""
    X_train, _, y_train, _ = split(load_dataset(data_path))
    model = build_pipeline().fit(X_train, y_train)
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    return model


def load_model(model_path=MODEL_PATH) -> Pipeline:
    return joblib.load(model_path)


if __name__ == "__main__":
    train_model()
    print(f"Model saved to {MODEL_PATH}")
