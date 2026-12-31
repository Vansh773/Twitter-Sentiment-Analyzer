"""
config.py — Central configuration for Twitter Sentiment Analysis.
All paths, hyperparameters, and constants live here.
"""

from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).resolve().parent.parent
DATA_DIR    = ROOT / "data"
MODELS_DIR  = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"

RAW_CSV         = DATA_DIR / "training.1600000.processed.noemoticon.csv"
PROCESSED_CSV   = DATA_DIR / "processed_tweets.csv"
SAMPLE_CSV      = DATA_DIR / "sample_tweets.csv"          # quick dev subset

LR_MODEL_PATH   = MODELS_DIR / "lr_pipeline.joblib"
TFIDF_PATH      = MODELS_DIR / "tfidf_vectorizer.joblib"
REPORT_PATH     = OUTPUTS_DIR / "classification_report.txt"
PR_CURVE_PATH   = OUTPUTS_DIR / "precision_recall_curve.png"
CONF_MATRIX_PATH= OUTPUTS_DIR / "confusion_matrix.png"
METRICS_JSON    = OUTPUTS_DIR / "metrics.json"

# ── Dataset ───────────────────────────────────────────────────────────────────
DATASET_COLS    = ["target", "id", "date", "flag", "user", "text"]
LABEL_MAP       = {0: 0, 4: 1}          # 0 = negative, 1 = positive
SAMPLE_SIZE     = 200_000               # rows for fast training; set None for full 1.6M
RANDOM_STATE    = 42
TEST_SIZE       = 0.20
VAL_SIZE        = 0.10                  # of training split

# ── Preprocessing ─────────────────────────────────────────────────────────────
MAX_TWEET_LEN   = 280
MIN_TOKEN_LEN   = 2
CASHTAG_TOKEN   = "CASHTAG"
URL_TOKEN       = "URL"
MENTION_TOKEN   = "USER"

# ── TF-IDF ────────────────────────────────────────────────────────────────────
TFIDF_PARAMS = dict(
    ngram_range     = (1, 3),
    max_features    = 150_000,
    sublinear_tf    = True,
    min_df          = 3,
    max_df          = 0.95,
    analyzer        = "word",
    strip_accents   = "unicode",
)

# ── Logistic Regression ───────────────────────────────────────────────────────
LR_PARAMS = dict(
    C               = 5.0,
    solver          = "saga",
    max_iter        = 1000,
    class_weight    = "balanced",
    # n_jobs removed in sklearn 1.8
    random_state    = RANDOM_STATE,
)

# ── VADER ─────────────────────────────────────────────────────────────────────
VADER_THRESHOLD = 0.05          # compound score; >threshold → positive

# ── Training ──────────────────────────────────────────────────────────────────
BATCH_SIZE      = 10_000        # for streaming preprocessing progress logs
N_JOBS          = -1

# ── Streamlit App ─────────────────────────────────────────────────────────────
APP_TITLE       = "🐦 Twitter Sentiment Analyser"
APP_DESCRIPTION = "Real-time sentiment scoring with VADER & Logistic Regression"
