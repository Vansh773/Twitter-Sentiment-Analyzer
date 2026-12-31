"""
lr_model.py — TF-IDF + Logistic Regression sentiment classifier.

Architecture:
  TF-IDF (1–3-grams, 150k features, sublinear_tf)
      │
  Logistic Regression (saga solver, balanced class weight, C=5)

The entire pipeline is serialised with joblib so inference requires
only loading one file — no vectoriser/model sync issues.
"""

import logging
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import joblib
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV

from src.config import (
    LR_MODEL_PATH, TFIDF_PARAMS, LR_PARAMS, MODELS_DIR,
)

log = logging.getLogger(__name__)


class LRSentimentModel:
    """
    Wrapper around a sklearn TF-IDF → Logistic Regression Pipeline.

    Usage
    -----
    model = LRSentimentModel()
    model.train(X_train, y_train)
    preds  = model.predict(X_test)
    probas = model.predict_proba(X_test)
    model.save()
    """

    def __init__(self):
        self._pipeline: Pipeline | None = None
        self.is_trained: bool = False

    # ── Build ─────────────────────────────────────────────────────────────────

    def _build_pipeline(self) -> Pipeline:
        tfidf = TfidfVectorizer(**TFIDF_PARAMS)
        lr    = LogisticRegression(**LR_PARAMS)

        return Pipeline([
            ("tfidf", tfidf),
            ("clf",   lr),
        ])

    # ── Train ─────────────────────────────────────────────────────────────────

    def train(self, X_train: List[str], y_train: np.ndarray) -> "LRSentimentModel":
        """
        Fit TF-IDF + LR pipeline on preprocessed tweet strings.

        Parameters
        ----------
        X_train : list of cleaned tweet strings
        y_train : integer array of labels (0/1)
        """
        log.info(
            f"Training LR pipeline on {len(X_train):,} samples "
            f"(vocab limit: {TFIDF_PARAMS['max_features']:,})"
        )
        self._pipeline = self._build_pipeline()

        t0 = time.perf_counter()
        self._pipeline.fit(X_train, y_train)
        elapsed = time.perf_counter() - t0

        self.is_trained = True
        log.info(f"Training complete in {elapsed:.1f}s")

        # Log vocabulary size
        vocab_size = len(self._pipeline.named_steps["tfidf"].vocabulary_)
        log.info(f"TF-IDF vocabulary size: {vocab_size:,}")

        return self

    # ── Inference ─────────────────────────────────────────────────────────────

    def predict(self, texts: List[str]) -> np.ndarray:
        self._check_trained()
        return self._pipeline.predict(texts)

    def predict_proba(self, texts: List[str]) -> np.ndarray:
        """Return probability array of shape (n, 2)."""
        self._check_trained()
        return self._pipeline.predict_proba(texts)

    def decision_scores(self, texts: List[str]) -> np.ndarray:
        """
        Return raw decision function scores (for ROC / PR curve calibration).
        Probability of positive class ≈ predict_proba[:, 1]
        """
        return self.predict_proba(texts)[:, 1]

    # ── Explain single tweet ──────────────────────────────────────────────────

    def explain(self, text: str) -> dict:
        """Detailed output for a single tweet string (already preprocessed)."""
        self._check_trained()
        proba  = self._pipeline.predict_proba([text])[0]
        label  = int(proba[1] >= 0.5)
        return {
            "text"       : text,
            "label"      : label,
            "sentiment"  : "Positive" if label == 1 else "Negative",
            "confidence" : round(float(max(proba)), 4),
            "prob_pos"   : round(float(proba[1]), 4),
            "prob_neg"   : round(float(proba[0]), 4),
        }

    # ── Top features ──────────────────────────────────────────────────────────

    def top_features(self, n: int = 20) -> dict:
        """
        Return top-n positive and negative TF-IDF features by LR weight.

        Returns
        -------
        {"positive": [(token, weight), ...], "negative": [(token, weight), ...]}
        """
        self._check_trained()
        tfidf   = self._pipeline.named_steps["tfidf"]
        lr      = self._pipeline.named_steps["clf"]
        names   = np.array(tfidf.get_feature_names_out())
        coefs   = lr.coef_[0]  # shape (n_features,)
        top_pos = np.argsort(coefs)[-n:][::-1]
        top_neg = np.argsort(coefs)[:n]

        return {
            "positive": [(names[i], round(float(coefs[i]), 4)) for i in top_pos],
            "negative": [(names[i], round(float(coefs[i]), 4)) for i in top_neg],
        }

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: Path = LR_MODEL_PATH) -> Path:
        self._check_trained()
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self._pipeline, path, compress=3)
        size_mb = path.stat().st_size / 1024 / 1024
        log.info(f"Model saved → {path}  ({size_mb:.1f} MB)")
        return path

    @classmethod
    def load(cls, path: Path = LR_MODEL_PATH) -> "LRSentimentModel":
        if not path.exists():
            raise FileNotFoundError(
                f"[!] Model not found at {path}\n"
                "    Run  python train.py  first."
            )
        instance = cls()
        instance._pipeline = joblib.load(path)
        instance.is_trained = True
        log.info(f"Model loaded ← {path}")
        return instance

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _check_trained(self):
        if not self.is_trained:
            raise RuntimeError("Model is not trained. Call .train() or .load() first.")

    def __repr__(self) -> str:
        status = "trained" if self.is_trained else "untrained"
        return f"LRSentimentModel({status})"


# ── Smoke test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Tiny fake dataset for wiring check
    X = [
        "love this so much amazing",
        "terrible awful hate it completely broken",
        "not bad kind of okay",
        "best thing ever highly recommend",
        "never buying again waste of money",
    ] * 40

    y = [1, 0, 1, 1, 0] * 40

    model = LRSentimentModel()
    model.train(X, y)

    results = model.top_features(n=5)
    print("\nTop positive features:", results["positive"])
    print("Top negative features:", results["negative"])

    for t in X[:3]:
        print(model.explain(t))
