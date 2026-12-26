"""Complaint-type and language detection for English and Hinglish."""

import re
from functools import lru_cache

import numpy as np

from orderpulse.rag.embedder import Embedder

PATTERNS: dict[str, str] = {
    "late_delivery": r"\b(late|delay\w*|kab aayega|kab ayega|kahan|kaha hai|abhi tak|wait\w*|min ho gaye|jaldi|where is (my )?(order|it)|not (yet )?(arrived|delivered)|took \d+)\b",
    "cold_food": r"\b(cold|thanda|thandi|not hot|soggy)\b",
    "missing_item": r"\b(missing|nahi mila|aaya hi nahi|not in the bag|incomplete|item kam)\b",
    "spillage": r"\b(spill\w*|leak\w*|gir gaya|damaged|container was open)\b",
    "wrong_order": r"\b(wrong|galat|something else|mera order nahi|instead of)\b",
    "refund_abuse": r"\b((full|poora|whole) (refund|amount)|refund the whole|paisa wapas|poora paisa)\b",
    "safety": r"\b(food poisoning|fell sick|vomit\w*|insect|cockroach|hair in|stale|legal|lawyer|police|consumer court|harass\w*)\b",
}
PROTOTYPES = {
    "late_delivery": "my order is very late, where is it",
    "cold_food": "the food arrived cold",
    "missing_item": "an item is missing from my order",
    "spillage": "the food spilled inside the package",
    "wrong_order": "I received the wrong order",
}
HINGLISH = re.compile(
    r"\b(hai|nahi|nahin|bhai|yaar|kya|kab|aaya|aayi|gaya|gaye|mera|meri|chahiye|khana|paisa|wapas|karo|kar|raha|rahi|ho|hu|hoon|kyu|thanda|abhi|tak|jaldi|bhejo|mila|kaha|kahan)\b",
    re.IGNORECASE,
)


def detect_language(text: str) -> str:
    """``"hinglish"`` if the message contains romanised Hindi words, else ``"en"``."""
    return "hinglish" if HINGLISH.search(text) else "en"


@lru_cache(maxsize=4)
def _prototype_vectors(embedder: Embedder) -> np.ndarray:
    return embedder.encode(list(PROTOTYPES.values()))


def classify(text: str, embedder: Embedder | None = None) -> list[str]:
    """Return every complaint type found.

    Keyword patterns run first; if none match, the nearest embedding prototype is used.
    """
    found = [name for name, pattern in PATTERNS.items() if re.search(pattern, text, re.IGNORECASE)]
    if found or embedder is None:
        return found or ["other"]
    vectors = _prototype_vectors(embedder)  # type: ignore[arg-type]
    scores = vectors @ embedder.encode([text])[0]
    best = int(np.argmax(scores))
    return [list(PROTOTYPES)[best]] if scores[best] >= 0.45 else ["other"]
