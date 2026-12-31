"""
vader_model.py — VADER sentiment analyser wrapper.

VADER (Valence Aware Dictionary and sEntiment Reasoner) is a rule-based
sentiment analyser tuned specifically for social-media text. It handles:
  - Capitalisation emphasis  (GREAT vs great)
  - Punctuation emphasis     (great!!! vs great)
  - Degree modifiers         (very, kind of, extremely)
  - Negations                (not good)
  - Emoticons & slang        (:), lol, meh)

Unlike ML models, VADER works on RAW text — feeding it cleaned/stemmed
text actually degrades performance because VADER's lexicon keys are raw words.
We therefore always run VADER on the original tweet text.
"""

import logging
from typing import List, Dict

import numpy as np
from src.config import VADER_THRESHOLD

log = logging.getLogger(__name__)


def _load_vader():
    """Load VADER — tries standalone vaderSentiment first, falls back to nltk."""
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        return SentimentIntensityAnalyzer()
    except ImportError:
        pass
    try:
        from nltk.sentiment.vader import SentimentIntensityAnalyzer
        import nltk
        try:
            nltk.data.find("sentiment/vader_lexicon.zip")
        except LookupError:
            nltk.download("vader_lexicon", quiet=True)
        return SentimentIntensityAnalyzer()
    except Exception as e:
        log.error(f"VADER init failed: {e}")
        raise


class VADERModel:
    """
    Thin wrapper around VADER SentimentIntensityAnalyzer that exposes
    a scikit-learn-compatible predict / predict_proba interface.
    """

    def __init__(self, threshold: float = VADER_THRESHOLD):
        self.threshold = threshold
        self._sia = _load_vader()
        log.info(f"VADERModel initialised (threshold={threshold})")

    # ── Core scoring ──────────────────────────────────────────────────────────

    def score(self, text: str) -> Dict[str, float]:
        """
        Return raw VADER scores for a single tweet.

        Returns dict with keys: neg, neu, pos, compound
        """
        return self._sia.polarity_scores(text)

    def score_batch(self, texts: List[str]) -> List[Dict[str, float]]:
        """Score a list of tweets; returns list of score dicts."""
        return [self._sia.polarity_scores(t) for t in texts]

    # ── sklearn-compatible interface ──────────────────────────────────────────

    def predict(self, texts: List[str]) -> np.ndarray:
        """
        Predict binary sentiment label.

        compound >= threshold → 1 (positive)
        compound <  threshold → 0 (negative)
        """
        scores = self.score_batch(texts)
        return np.array(
            [1 if s["compound"] >= self.threshold else 0 for s in scores],
            dtype=int,
        )

    def predict_proba(self, texts: List[str]) -> np.ndarray:
        """
        Return pseudo-probability array of shape (n, 2).

        We map compound score ∈ [-1, 1] → prob_positive ∈ [0, 1]
        using  p = (compound + 1) / 2
        """
        scores = self.score_batch(texts)
        probs_pos = np.array(
            [(s["compound"] + 1) / 2 for s in scores],
            dtype=float,
        )
        probs_neg = 1 - probs_pos
        return np.column_stack([probs_neg, probs_pos])   # shape (n, 2)

    # ── Human-readable ────────────────────────────────────────────────────────

    def explain(self, text: str) -> Dict:
        """
        Detailed breakdown for a single tweet — useful in the Streamlit app.
        """
        scores = self.score(text)
        label  = 1 if scores["compound"] >= self.threshold else 0
        return {
            "text"     : text,
            "compound" : round(scores["compound"], 4),
            "positive" : round(scores["pos"],      4),
            "negative" : round(scores["neg"],      4),
            "neutral"  : round(scores["neu"],      4),
            "label"    : label,
            "sentiment": "Positive" if label == 1 else "Negative",
            "confidence": round(abs(scores["compound"]), 4),
        }


# ── Quick smoke test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    vader = VADERModel()
    samples = [
        "I absolutely LOVE this product!! Best purchase ever 😍",
        "This is the worst experience I've had. Never again.",
        "The weather is ok I guess.",
        "can't believe they did this 😤 SO ANGRY",
        "just vibing :)",
    ]
    print(f"\n{'TWEET':<50}  {'COMPOUND':>9}  {'LABEL':>10}")
    print("─" * 75)
    for t in samples:
        info = vader.explain(t)
        print(f"{t[:50]:<50}  {info['compound']:>9.4f}  {info['sentiment']:>10}")
