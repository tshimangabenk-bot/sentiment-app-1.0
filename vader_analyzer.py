"""
Rule-based sentiment analyzer using VADER (Valence Aware Dictionary
and sEntiment Reasoner). Fast, offline, no API key required.
Good for: bulk processing, real-time pipelines, quick prototyping.
"""

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from config import POSITIVE_THRESHOLD, NEGATIVE_THRESHOLD

_analyzer = SentimentIntensityAnalyzer()


def analyze_review(text: str) -> dict:
    """
    Analyze a single review's text and return sentiment results.

    Returns:
        dict with keys: label, score, compound, pos, neu, neg
    """
    scores = _analyzer.polarity_scores(text)
    compound = scores["compound"]

    if compound >= POSITIVE_THRESHOLD:
        label = "Positive"
    elif compound <= NEGATIVE_THRESHOLD:
        label = "Negative"
    else:
        label = "Neutral"

    return {
        "label": label,
        "score": round(compound, 4),
        "compound": compound,
        "pos": scores["pos"],
        "neu": scores["neu"],
        "neg": scores["neg"],
    }


def analyze_batch(texts: list) -> list:
    """Analyze a list of review texts. Returns a list of result dicts."""
    return [analyze_review(t) for t in texts]
