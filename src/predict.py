"""
predict.py — Inference utilities for both VADER and LR models.

Used by the Streamlit app and any external caller that wants
a clean, stateless prediction interface.
"""

import logging
from typing import Dict, List, Optional

from src.config import VADER_THRESHOLD
from src.preprocessing import clean_tweet
from src.vader_model import VADERModel
from src.lr_model import LRSentimentModel

log = logging.getLogger(__name__)


class SentimentPredictor:
    """
    Unified predictor that runs both VADER and LR on a tweet
    and returns a structured, human-friendly result.

    Designed for the Streamlit demo and API endpoints.
    """

    def __init__(
        self,
        lr_model_path=None,
        vader_threshold: float = VADER_THRESHOLD,
    ):
        self.vader = VADERModel(threshold=vader_threshold)

        self.lr: Optional[LRSentimentModel] = None
        if lr_model_path is not None:
            from pathlib import Path
            self.lr = LRSentimentModel.load(Path(lr_model_path))
        else:
            try:
                self.lr = LRSentimentModel.load()
                log.info("LR model auto-loaded from default path.")
            except FileNotFoundError:
                log.warning(
                    "LR model not found. Only VADER predictions available."
                    " Run train.py first to enable LR."
                )

    # ── Single tweet ──────────────────────────────────────────────────────────

    def predict_one(self, raw_text: str) -> Dict:
        """
        Full prediction pipeline for a single raw tweet.

        Steps:
          1. Run VADER on raw text  (VADER works best on original)
          2. Run preprocessing on raw text
          3. Run LR on cleaned text

        Returns
        -------
        {
            "raw_text"    : str,
            "clean_text"  : str,
            "vader"       : { compound, positive, negative, neutral,
                              label, sentiment, confidence },
            "lr"          : { label, sentiment, confidence, prob_pos, prob_neg }
                            | None if LR not loaded,
            "ensemble"    : { label, sentiment, confidence }
                            | None if LR not loaded,
        }
        """
        clean = clean_tweet(raw_text)

        # ── VADER ──────────────────────────────────────────────────────────
        vader_result = self.vader.explain(raw_text)

        # ── LR ─────────────────────────────────────────────────────────────
        lr_result = None
        ensemble  = None
        if self.lr is not None and clean.strip():
            lr_result = self.lr.explain(clean)

            # Simple ensemble: average positive probabilities
            p_pos_v = (vader_result["compound"] + 1) / 2
            p_pos_l = lr_result["prob_pos"]
            p_pos_e = (p_pos_v + p_pos_l) / 2
            label_e = int(p_pos_e >= 0.5)
            ensemble = {
                "label"      : label_e,
                "sentiment"  : "Positive" if label_e == 1 else "Negative",
                "confidence" : round(abs(p_pos_e - 0.5) * 2, 4),  # normalise to [0,1]
                "prob_pos"   : round(p_pos_e, 4),
            }

        return {
            "raw_text"  : raw_text,
            "clean_text": clean,
            "vader"     : vader_result,
            "lr"        : lr_result,
            "ensemble"  : ensemble,
        }

    # ── Batch ─────────────────────────────────────────────────────────────────

    def predict_batch(self, raw_texts: List[str]) -> List[Dict]:
        """
        Efficient batch prediction — avoids per-tweet model loading overhead.
        """
        clean_texts = [clean_tweet(t) for t in raw_texts]

        vader_scores = self.vader.score_batch(raw_texts)
        vader_preds  = self.vader.predict(raw_texts)

        if self.lr is not None:
            valid_mask   = [bool(t.strip()) for t in clean_texts]
            valid_texts  = [t for t, v in zip(clean_texts, valid_mask) if v]
            lr_probas_valid = (
                self.lr.predict_proba(valid_texts)
                if valid_texts else []
            )
            # Rebuild full-length arrays
            lr_probas = []
            idx = 0
            for v in valid_mask:
                if v:
                    lr_probas.append(lr_probas_valid[idx])
                    idx += 1
                else:
                    lr_probas.append([0.5, 0.5])    # neutral for empty
            lr_probas = lr_probas  # list of [neg_p, pos_p]
        else:
            lr_probas = None

        results = []
        for i, (raw, clean) in enumerate(zip(raw_texts, clean_texts)):
            vs  = vader_scores[i]
            vl  = int(vader_preds[i])
            lr_r = None
            ens  = None

            if lr_probas is not None:
                p_neg, p_pos = lr_probas[i]
                ll = int(p_pos >= 0.5)
                lr_r = {
                    "label"    : ll,
                    "sentiment": "Positive" if ll == 1 else "Negative",
                    "confidence": round(float(max(p_neg, p_pos)), 4),
                    "prob_pos" : round(float(p_pos), 4),
                    "prob_neg" : round(float(p_neg), 4),
                }
                p_pos_v = (vs["compound"] + 1) / 2
                p_pos_e = (p_pos_v + p_pos) / 2
                le = int(p_pos_e >= 0.5)
                ens = {
                    "label"    : le,
                    "sentiment": "Positive" if le == 1 else "Negative",
                    "confidence": round(abs(p_pos_e - 0.5) * 2, 4),
                    "prob_pos" : round(float(p_pos_e), 4),
                }

            results.append({
                "raw_text"  : raw,
                "clean_text": clean,
                "vader": {
                    "compound"  : round(vs["compound"], 4),
                    "positive"  : round(vs["pos"],      4),
                    "negative"  : round(vs["neg"],      4),
                    "neutral"   : round(vs["neu"],      4),
                    "label"     : vl,
                    "sentiment" : "Positive" if vl == 1 else "Negative",
                    "confidence": round(abs(vs["compound"]), 4),
                },
                "lr"      : lr_r,
                "ensemble": ens,
            })

        return results


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    predictor = SentimentPredictor()
    tweets = [
        "Just got the new iPhone — absolutely LOVE it! 😍 #Apple",
        "Can't believe this product broke after one day. Worst purchase ever 😤",
        "meh it's fine I guess nothing special",
        "My flight got cancelled AGAIN. So frustrated right now #TravelFail",
        "Beautiful sunny day, perfect coffee, great friends ☕❤️",
    ]
    print("\n" + "═" * 80)
    for t in tweets:
        r = predictor.predict_one(t)
        v = r["vader"]
        print(f"\n📝 {t[:70]}")
        print(f"   VADER  → {v['sentiment']:9}  (compound: {v['compound']:+.4f})")
        if r["lr"]:
            l = r["lr"]
            print(f"   LR     → {l['sentiment']:9}  (confidence: {l['confidence']:.4f})")
        if r["ensemble"]:
            e = r["ensemble"]
            print(f"   ENSEMBLE → {e['sentiment']:9}  (prob_pos: {e['prob_pos']:.4f})")
    print("═" * 80)
