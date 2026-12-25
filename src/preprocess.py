"""Text preprocessing for the spam classifier."""

import re


def preprocess(text: str) -> str:
    """Lowercase text and replace links, emails, money and numbers with tokens.

    Spam often contains phone numbers, prices and links, so the tokens keep
    that signal without memorising each value.
    """
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " urltoken ", text)
    text = re.sub(r"\S+@\S+", " emailtoken ", text)
    text = re.sub(r"[£$€]", " moneytoken ", text)
    text = re.sub(r"\d+", " numbertoken ", text)
    text = re.sub(r"[^a-z\s]", "", text)
    return " ".join(text.split())
