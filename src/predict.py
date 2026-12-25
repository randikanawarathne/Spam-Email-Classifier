"""Classify a single message."""

import sys
from typing import Tuple

from .preprocess import preprocess
from .train import load_model


def predict_message(model, text: str) -> Tuple[str, float]:
    """Return the predicted label and the model's probability for it."""
    processed = [preprocess(text)]
    return model.predict(processed)[0], float(model.predict_proba(processed)[0].max())


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit('Usage: python -m src.predict "message text"')
    label, probability = predict_message(load_model(), sys.argv[1])
    print(f"{label.upper()} ({probability:.1%})")
