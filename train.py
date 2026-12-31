"""
train.py — Main training orchestrator for Twitter Sentiment Analysis.

Usage
-----
  python train.py                    # default: sample of 200k tweets
  python train.py --full             # full 1.6M dataset
  python train.py --sample 50000     # custom sample size
  python train.py --force-preprocess # re-run preprocessing even if cached
  python train.py --no-plots         # skip plot generation

Pipeline
--------
  1. Load & sample Sentiment140 dataset
  2. Preprocess tweets (emoji, hashtag, URL, contractions…)
  3. Train TF-IDF + Logistic Regression pipeline
  4. Evaluate both LR and VADER on the held-out test set
  5. Save model, metrics JSON, PR curve, confusion matrix, text report
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

# ── Ensure src/ is importable ─────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import (
    SAMPLE_SIZE, RANDOM_STATE, MODELS_DIR, OUTPUTS_DIR,
)
from src.data_loader import (
    load_raw, preprocess_and_cache, split_dataset, dataset_stats, save_dataset_stats,
)
from src.lr_model    import LRSentimentModel
from src.vader_model import VADERModel
from src.evaluate    import (
    full_report, plot_precision_recall, plot_confusion_matrices, save_report,
)

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt = "%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(OUTPUTS_DIR / "train.log" if OUTPUTS_DIR.exists() else "train.log"),
    ],
)
log = logging.getLogger("train")


# ── Argument parsing ──────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Twitter Sentiment Classifier")
    p.add_argument("--full",             action="store_true",
                   help="Use full 1.6M dataset (default: 200k sample)")
    p.add_argument("--sample",           type=int, default=None,
                   help="Custom sample size (overrides --full)")
    p.add_argument("--force-preprocess", action="store_true",
                   help="Re-run preprocessing even if cache exists")
    p.add_argument("--no-plots",         action="store_true",
                   help="Skip plot generation (faster)")
    p.add_argument("--n-jobs",           type=int, default=-1,
                   help="Parallel workers for preprocessing & LR")
    return p.parse_args()


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # ── Determine sample size ─────────────────────────────────────────────────
    if args.sample:
        sample_size = args.sample
    elif args.full:
        sample_size = None
    else:
        sample_size = SAMPLE_SIZE

    log.info("=" * 55)
    log.info("  TWITTER SENTIMENT ANALYSER — TRAINING")
    log.info(f"  Sample size: {'full 1.6M' if sample_size is None else f'{sample_size:,}'}")
    log.info("=" * 55)

    # ── 1. Load data ──────────────────────────────────────────────────────────
    log.info("STEP 1/5 — Loading dataset")
    df = load_raw(sample=sample_size)

    # ── 2. Preprocess ─────────────────────────────────────────────────────────
    log.info("STEP 2/5 — Preprocessing tweets")
    df = preprocess_and_cache(
        df,
        force  = args.force_preprocess,
        n_jobs = args.n_jobs,
    )

    stats = dataset_stats(df)
    save_dataset_stats(stats)

    # ── 3. Split ──────────────────────────────────────────────────────────────
    log.info("STEP 3/5 — Splitting dataset")
    train_df, val_df, test_df = split_dataset(df)

    X_train = train_df["clean_text"].tolist()
    y_train = train_df["label"].values

    X_val   = val_df["clean_text"].tolist()
    y_val   = val_df["label"].values

    X_test  = test_df["clean_text"].tolist()
    y_test  = test_df["label"].values

    # Raw texts for VADER (VADER needs originals, not cleaned)
    X_test_raw = test_df["text"].tolist()

    # ── 4. Train Logistic Regression ──────────────────────────────────────────
    log.info("STEP 4/5 — Training Logistic Regression pipeline")
    lr_model = LRSentimentModel()
    lr_model.train(X_train, y_train)
    lr_model.save()

    # Validation accuracy (quick sanity check)
    val_acc = (lr_model.predict(X_val) == y_val).mean()
    log.info(f"Validation accuracy: {val_acc:.4f}")

    # Top features
    feats = lr_model.top_features(n=10)
    log.info("Top 10 POSITIVE features: " +
             ", ".join(f[0] for f in feats["positive"]))
    log.info("Top 10 NEGATIVE features: " +
             ", ".join(f[0] for f in feats["negative"]))

    # ── 5. Evaluate both models on test set ───────────────────────────────────
    log.info("STEP 5/5 — Evaluating on test set")

    # LR predictions
    y_pred_lr    = lr_model.predict(X_test)
    y_proba_lr   = lr_model.decision_scores(X_test)     # prob of positive class

    # VADER predictions  (on raw text)
    vader_model  = VADERModel()
    y_pred_vader  = vader_model.predict(X_test_raw)
    y_proba_vader = vader_model.predict_proba(X_test_raw)[:, 1]

    report = full_report(
        y_test,
        y_pred_vader, y_pred_lr,
        y_proba_vader, y_proba_lr,
    )
    save_report(report, y_test, y_pred_lr, y_pred_vader)

    # ── Plots ─────────────────────────────────────────────────────────────────
    if not args.no_plots:
        log.info("Generating plots…")
        plot_precision_recall(y_test, y_proba_vader, y_proba_lr)
        plot_confusion_matrices(y_test, y_pred_vader, y_pred_lr)

    # ── Final summary ─────────────────────────────────────────────────────────
    log.info("\n" + "╔" + "═" * 53 + "╗")
    log.info("║  TRAINING COMPLETE                                  ║")
    log.info("╠" + "═" * 53 + "╣")
    log.info(f"║  LR   Accuracy    : {report['lr']['accuracy']:.4f}                          ║")
    log.info(f"║  LR   ROC-AUC     : {report['lr']['roc_auc']:.4f}                          ║")
    log.info(f"║  VADER Accuracy   : {report['vader']['accuracy']:.4f}                          ║")
    log.info(f"║  VADER ROC-AUC    : {report['vader']['roc_auc']:.4f}                          ║")
    log.info("╠" + "═" * 53 + "╣")
    log.info(f"║  Model saved  →  models/lr_pipeline.joblib         ║")
    log.info(f"║  Plots saved  →  outputs/                          ║")
    log.info("╚" + "═" * 53 + "╝\n")


if __name__ == "__main__":
    main()
