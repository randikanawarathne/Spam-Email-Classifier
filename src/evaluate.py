"""Evaluate the saved model on the held-out test set."""

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score

from .train import build_pipeline, load_dataset, load_model, split


def evaluate(model) -> dict:
    """Score the model on messages it was not trained on."""
    _, X_test, _, y_test = split(load_dataset())
    y_pred = model.predict(X_test)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, pos_label="spam", average="binary")
    return {
        "test_size": len(y_test),
        "accuracy": accuracy_score(y_test, y_pred),
        "baseline_accuracy": (y_test == "ham").mean(),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion": confusion_matrix(y_test, y_pred, labels=["ham", "spam"]),
        "report": classification_report(y_test, y_pred, digits=3),
    }


def cross_validate_f1():
    """Five-fold spam F1 on the training set, to show how much the score varies."""
    X_train, _, y_train, _ = split(load_dataset())
    folds = StratifiedKFold(5, shuffle=True, random_state=0)
    return cross_val_score(build_pipeline(), X_train, y_train, cv=folds, scoring=make_scorer(f1_score, pos_label="spam"))


if __name__ == "__main__":
    result = evaluate(load_model())
    print(f"Test messages: {result['test_size']}\n\n{result['report']}")
    print(f"Accuracy: {result['accuracy']:.3f} (always answering ham: {result['baseline_accuracy']:.3f})")
    (ham_ok, false_alarm), (missed, caught) = result["confusion"]
    print(f"Spam caught: {caught}, missed: {missed}. Ham kept: {ham_ok}, wrongly flagged: {false_alarm}")
    scores = cross_validate_f1()
    print(f"Cross-validated spam F1: {scores.mean():.3f} (standard deviation {scores.std():.3f})")
