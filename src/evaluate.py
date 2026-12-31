"""
evaluate.py — Model evaluation, comparison plots, and report generation.

Produces:
  • Classification report (text + JSON)
  • Precision–Recall curves for VADER and LR (saved PNG)
  • Confusion matrices side-by-side (saved PNG)
  • Metrics summary JSON
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")           # headless rendering
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_recall_curve,
    average_precision_score,
    f1_score,
    roc_auc_score,
    accuracy_score,
)

from src.config import (
    PR_CURVE_PATH, CONF_MATRIX_PATH, REPORT_PATH, METRICS_JSON, OUTPUTS_DIR,
)

log = logging.getLogger(__name__)

# ── Style constants ────────────────────────────────────────────────────────────
PALETTE = {
    "vader" : "#00C9FF",     # cyan
    "lr"    : "#FF6B6B",     # coral
    "grid"  : "#2A2A3A",
    "bg"    : "#12121E",
    "text"  : "#E8E8F0",
    "subtle": "#6B6B8A",
}

plt.rcParams.update({
    "figure.facecolor"  : PALETTE["bg"],
    "axes.facecolor"    : PALETTE["bg"],
    "axes.edgecolor"    : PALETTE["grid"],
    "axes.labelcolor"   : PALETTE["text"],
    "xtick.color"       : PALETTE["text"],
    "ytick.color"       : PALETTE["text"],
    "text.color"        : PALETTE["text"],
    "grid.color"        : PALETTE["grid"],
    "grid.linewidth"    : 0.6,
    "font.family"       : "monospace",
    "axes.titlepad"     : 12,
})


# ── Core metrics ──────────────────────────────────────────────────────────────

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray) -> Dict:
    """
    Compute a comprehensive set of classification metrics.

    Parameters
    ----------
    y_true  : ground-truth labels
    y_pred  : predicted labels
    y_proba : probability of positive class, shape (n,)
    """
    return {
        "accuracy"        : round(accuracy_score(y_true, y_pred), 4),
        "f1_macro"        : round(f1_score(y_true, y_pred, average="macro"), 4),
        "f1_positive"     : round(f1_score(y_true, y_pred, pos_label=1, average="binary"), 4),
        "f1_negative"     : round(f1_score(y_true, y_pred, pos_label=0, average="binary"), 4),
        "roc_auc"         : round(roc_auc_score(y_true, y_proba), 4),
        "avg_precision"   : round(average_precision_score(y_true, y_proba), 4),
        "n_samples"       : int(len(y_true)),
        "n_positive"      : int((y_true == 1).sum()),
        "n_negative"      : int((y_true == 0).sum()),
    }


def full_report(
    y_true: np.ndarray,
    y_pred_vader: np.ndarray,
    y_pred_lr: np.ndarray,
    proba_vader: np.ndarray,
    proba_lr: np.ndarray,
) -> Dict:
    """
    Build complete evaluation report for both models.

    Returns
    -------
    dict with keys: "vader", "lr", "comparison"
    """
    vader_metrics = compute_metrics(y_true, y_pred_vader, proba_vader)
    lr_metrics    = compute_metrics(y_true, y_pred_lr,    proba_lr)

    comparison = {k: {"vader": vader_metrics[k], "lr": lr_metrics[k]}
                  for k in vader_metrics}

    report = {
        "vader"     : vader_metrics,
        "lr"        : lr_metrics,
        "comparison": comparison,
    }

    # Console summary
    log.info("\n" + "═" * 55)
    log.info("  MODEL COMPARISON")
    log.info("═" * 55)
    log.info(f"  {'Metric':<20} {'VADER':>10} {'LR':>10}")
    log.info("  " + "─" * 42)
    for k in ["accuracy", "f1_macro", "roc_auc", "avg_precision"]:
        log.info(f"  {k:<20} {vader_metrics[k]:>10.4f} {lr_metrics[k]:>10.4f}")
    log.info("═" * 55 + "\n")

    return report


# ── Precision–Recall curve ────────────────────────────────────────────────────

def plot_precision_recall(
    y_true     : np.ndarray,
    proba_vader: np.ndarray,
    proba_lr   : np.ndarray,
    save_path  : Path = PR_CURVE_PATH,
) -> Path:
    """
    Plot overlaid PR curves for VADER and LR.

    Parameters
    ----------
    y_true      : true binary labels
    proba_vader : positive-class probabilities from VADER
    proba_lr    : positive-class probabilities from LR

    Returns
    -------
    Path to saved PNG
    """
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    prec_v, rec_v, _ = precision_recall_curve(y_true, proba_vader)
    prec_l, rec_l, _ = precision_recall_curve(y_true, proba_lr)
    ap_v = average_precision_score(y_true, proba_vader)
    ap_l = average_precision_score(y_true, proba_lr)

    baseline = (y_true == 1).mean()   # random-chance line

    fig, ax = plt.subplots(figsize=(9, 6.5))
    fig.patch.set_facecolor(PALETTE["bg"])

    # Filled area under curves
    ax.fill_between(rec_v, prec_v, alpha=0.12, color=PALETTE["vader"])
    ax.fill_between(rec_l, prec_l, alpha=0.12, color=PALETTE["lr"])

    # Curves
    ax.plot(rec_v, prec_v, lw=2.2, color=PALETTE["vader"],
            label=f"VADER  — AP = {ap_v:.3f}")
    ax.plot(rec_l, prec_l, lw=2.2, color=PALETTE["lr"],
            label=f"Logistic Regression — AP = {ap_l:.3f}")

    # Baseline
    ax.axhline(y=baseline, lw=1.2, color=PALETTE["subtle"], ls="--",
               label=f"Baseline (random) = {baseline:.3f}")

    # Highlight LR operating point (at threshold=0.5)
    # Find index closest to threshold 0.5 on LR curve is complex; skip exact point

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("Recall", fontsize=12, labelpad=8)
    ax.set_ylabel("Precision", fontsize=12, labelpad=8)
    ax.set_title("Precision–Recall Curve\nVADER vs Logistic Regression",
                 fontsize=14, fontweight="bold", color=PALETTE["text"])
    ax.legend(loc="lower left", fontsize=10,
              facecolor=PALETTE["grid"], edgecolor=PALETTE["subtle"],
              labelcolor=PALETTE["text"])
    ax.grid(True, alpha=0.3)

    # Winner badge
    winner = "LR" if ap_l > ap_v else "VADER"
    diff   = abs(ap_l - ap_v)
    badge_text = f"✦ {winner} wins by +{diff:.3f} AP"
    ax.text(0.98, 0.98, badge_text, transform=ax.transAxes,
            ha="right", va="top", fontsize=9,
            color=PALETTE["lr"] if winner == "LR" else PALETTE["vader"],
            bbox=dict(boxstyle="round,pad=0.3", fc=PALETTE["bg"],
                      ec=PALETTE["grid"], alpha=0.85))

    plt.tight_layout(pad=2)
    fig.savefig(save_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    log.info(f"PR curve saved → {save_path}")
    return save_path


# ── Confusion matrices ────────────────────────────────────────────────────────

def plot_confusion_matrices(
    y_true       : np.ndarray,
    y_pred_vader : np.ndarray,
    y_pred_lr    : np.ndarray,
    save_path    : Path = CONF_MATRIX_PATH,
) -> Path:
    """
    Side-by-side confusion matrices (normalised) for both models.
    """
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    labels = ["Negative", "Positive"]
    cm_v   = confusion_matrix(y_true, y_pred_vader, normalize="true")
    cm_l   = confusion_matrix(y_true, y_pred_lr,    normalize="true")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.patch.set_facecolor(PALETTE["bg"])
    fig.suptitle("Confusion Matrices (Normalised)",
                 fontsize=14, fontweight="bold", color=PALETTE["text"], y=1.02)

    for ax, cm, title, color in zip(
        axes,
        [cm_v, cm_l],
        ["VADER", "Logistic Regression"],
        [PALETTE["vader"], PALETTE["lr"]],
    ):
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues",
                       vmin=0, vmax=1)
        ax.set_title(title, fontsize=12, fontweight="bold", color=color, pad=10)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(labels, fontsize=10)
        ax.set_yticklabels(labels, fontsize=10, rotation=90, va="center")
        ax.set_xlabel("Predicted", fontsize=10, labelpad=6)
        ax.set_ylabel("Actual",    fontsize=10, labelpad=6)

        # Annotate cells
        thresh = cm.max() / 2
        for i in range(2):
            for j in range(2):
                val = cm[i, j]
                ax.text(j, i, f"{val:.2%}",
                        ha="center", va="center", fontsize=13, fontweight="bold",
                        color="white" if val > thresh else PALETTE["text"])

        # Diagonal outline
        for k in range(2):
            rect = plt.Rectangle((k - 0.5, k - 0.5), 1, 1,
                                  fill=False, edgecolor=color, lw=2.0)
            ax.add_patch(rect)

    plt.tight_layout(pad=2)
    fig.savefig(save_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    log.info(f"Confusion matrices saved → {save_path}")
    return save_path


# ── Persist report ────────────────────────────────────────────────────────────

def save_report(
    report    : Dict,
    y_true    : np.ndarray,
    y_pred_lr : np.ndarray,
    y_pred_vader: np.ndarray,
) -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    # JSON metrics
    with open(METRICS_JSON, "w") as f:
        json.dump(report, f, indent=2)
    log.info(f"Metrics JSON saved → {METRICS_JSON}")

    # Human-readable text report
    with open(REPORT_PATH, "w") as f:
        f.write("=" * 60 + "\n")
        f.write("  TWITTER SENTIMENT ANALYSIS — MODEL REPORT\n")
        f.write("=" * 60 + "\n\n")

        f.write("── LOGISTIC REGRESSION ──────────────────────────────\n")
        f.write(classification_report(y_true, y_pred_lr,
                                      target_names=["Negative", "Positive"]))
        f.write("\n── VADER ────────────────────────────────────────────\n")
        f.write(classification_report(y_true, y_pred_vader,
                                      target_names=["Negative", "Positive"]))
    log.info(f"Text report saved → {REPORT_PATH}")
