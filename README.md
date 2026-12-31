# 🐦 Twitter Sentiment Analyser
### VADER vs Logistic Regression on 1.6M Tweets

> **Project 2 of 9** — NLP Internship Portfolio  
> Built in 1 day as part of a 5-week NLP sprint

[![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4-orange?logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-Demo-red?logo=streamlit&logoColor=white)](https://streamlit.io)
[![VADER](https://img.shields.io/badge/VADER-Sentiment-green)](https://github.com/cjhutto/vaderSentiment)

---

## 📌 Problem

Twitter is a firehose of opinion. Brands, researchers, and developers all
need to answer one question fast: **is this tweet positive or negative?**

The challenge is that tweets are intentionally messy:

- Emojis that carry pure sentiment (`😍` `😤` `💀`)
- Slang and contractions (`gonna`, `can't`, `y'all`, `lowkey`)
- Hashtags that pack meaning (`#MachineLearning`, `#Fail`, `#Blessed`)
- Elongated words for emphasis (`SOOOOO good`, `absolutely LOVE`)
- @mentions and URLs that add noise, not signal

Most off-the-shelf tools fail on this kind of text. This project builds
a full pipeline that handles all of it — then compares a zero-shot
rule-based approach (VADER) against a trained ML model (Logistic Regression).

---

## 📊 Results

> Evaluated on **39,993 held-out tweets** never seen during training

| Metric | VADER (rule-based) | Logistic Regression |
|---|---|---|
| **Accuracy** | 65.2% | **78.8%** |
| **F1 Score (macro)** | 0.652 | **0.788** |
| **ROC-AUC** | 0.733 | **0.870** |
| **Avg Precision** | 0.706 | **0.869** |
| Training time | 0s | ~3 min |
| Requires labelled data | ❌ No | ✅ Yes (160k tweets) |

**Key finding:** The trained LR model outperforms VADER by +13.6 percentage
points in accuracy and +0.137 in ROC-AUC. The gap quantifies exactly how
much value labelled training data adds over a hand-crafted rule system.

### Precision–Recall Curve

![Precision-Recall Curve](outputs/precision_recall_curve.png)

The LR model (coral) dominates VADER (cyan) across all thresholds.
Average Precision of **0.869 vs 0.706** — LR is the clear winner at scale.

### Confusion Matrices

![Confusion Matrices](outputs/confusion_matrix.png)

LR misclassifies ~21% of tweets overall. VADER struggles more with
positive tweets (lower positive F1: 0.641) — it tends to read neutral
or slangy positives as negative.

---

## 🧠 Approach

### Dataset
- **Sentiment140** — 1.6M tweets automatically labelled using emoticons
  by Go, Bhayani & Huang (Stanford, 2009)
- **Classes:** 0 = Negative 😢, 1 = Positive 😊 — perfectly balanced (50/50)
- **Used:** Stratified 200k sample for training (160k train / 20k val / 40k test)

---

### Preprocessing Pipeline

Every tweet passes through 11 steps before the model ever sees it:

```
Raw Tweet
   │
   ├─ 1.  HTML decode          →  &amp; becomes &
   ├─ 2.  URL removal          →  https://t.co/xyz becomes URL
   ├─ 3.  @mention removal     →  @username becomes USER
   ├─ 4.  Cashtag removal      →  $TSLA becomes CASHTAG
   ├─ 5.  Emoji → text         →  😍 becomes smiling face heart eyes
   ├─ 6.  Hashtag splitting    →  #MachineLearning becomes machine learning
   ├─ 7.  Contraction expand   →  can't → cannot, gonna → going to
   ├─ 8.  Elongation fix       →  SOOOOO becomes SO
   ├─ 9.  Non-alpha removal    →  keep only letters and spaces
   ├─ 10. Stopword filter      →  remove "the","a" — keep "not","never"
   └─ 11. Min-length filter    →  drop tokens under 2 characters
   │
   ▼
Cleaned Text → ready for TF-IDF
```

> **Critical design choice:** VADER runs on *raw* text, LR runs on *cleaned*
> text. VADER's lexicon uses capitalisation (`LOVE` scores higher than `love`)
> and punctuation (`!!!` boosts score) as signals — stripping these hurts it.
> The two models therefore see fundamentally different representations of the
> same tweet.

---

### Model Architectures

**VADER** (Valence Aware Dictionary and sEntiment Reasoner)
- Rule-based, zero training required
- 7,500-word hand-crafted sentiment lexicon
- Handles slang, emoticons, degree modifiers, negations natively
- Returns compound score ∈ [−1, 1] → threshold at 0.05 → binary label

**Logistic Regression Pipeline**

```
TF-IDF Vectoriser
  ├─ n-grams     :  1 to 3 words
  ├─ max features:  150,000
  ├─ scaling     :  sublinear TF
  └─ min_df      :  3  (ignore very rare terms)
          │
          ▼
Logistic Regression
  ├─ solver      :  saga  (fast for large sparse matrices)
  ├─ C           :  5.0   (mild regularisation)
  └─ class weight:  balanced
```

---

### Evaluation Strategy
- Stratified 80/10/10 train/val/test split
- **Precision–Recall curves** rather than just accuracy
  (PR curves show model behaviour across all operating thresholds)
- Confusion matrices normalised by true class
- Full metrics JSON saved to `outputs/metrics.json`

---

## 🚀 Quick Start

### 1. Clone & Install
```bash
git clone https://github.com/YOUR_USERNAME/twitter-sentiment.git
cd twitter-sentiment
pip install -r requirements.txt
```

### 2. Download Dataset

Download from [Kaggle Sentiment140](https://www.kaggle.com/datasets/kazanova/sentiment140)
and place the CSV in the `data/` folder:

```
twitter_sentiment/
└── data/
    └── training.1600000.processed.noemoticon.csv
```

### 3. Train
```bash
# Default: 200k tweet sample (~3 min)
python train.py

# Full 1.6M dataset (~20 min)
python train.py --full
```

### 4. Launch the App
```bash
streamlit run app.py
```
Opens at `http://localhost:8501`

### 5. Predict in Code
```python
from src.predict import SentimentPredictor

predictor = SentimentPredictor()
result = predictor.predict_one("Just got the new MacBook — absolutely LOVE it! 😍")

print(result["vader"]["sentiment"])   # Positive
print(result["lr"]["sentiment"])      # Positive
print(result["lr"]["confidence"])     # 0.923
print(result["clean_text"])           # got new macbook absolutely love smiling face heart eyes
```

---

## 📁 Project Structure

```
twitter_sentiment/
│
├── src/
│   ├── config.py              # All constants, paths, hyperparameters
│   ├── preprocessing.py       # 11-step tweet cleaning pipeline
│   ├── data_loader.py         # Dataset loading, caching, train/val/test split
│   ├── vader_model.py         # VADER wrapper (sklearn-compatible interface)
│   ├── lr_model.py            # TF-IDF + Logistic Regression pipeline
│   ├── evaluate.py            # Metrics, PR curves, confusion matrices
│   └── predict.py             # Unified VADER + LR + Ensemble inference
│
├── outputs/
│   ├── precision_recall_curve.png    # PR curves for both models
│   ├── confusion_matrix.png          # Side-by-side normalised matrices
│   ├── classification_report.txt     # Per-class precision / recall / F1
│   └── metrics.json                  # All numbers in structured format
│
├── data/                      # Place Sentiment140 CSV here (not pushed to git)
├── models/                    # Saved model after training (not pushed to git)
│
├── train.py                   # Main training orchestrator
├── app.py                     # Streamlit real-time demo
├── requirements.txt
└── README.md
```

---

## 💡 What I Learned

**1. Preprocessing quality is the biggest lever**
Before adding proper emoji-to-text conversion, hashtag splitting, and
contraction expansion, F1 hovered around 74%. After a proper pipeline:
78.8%. The model never improved faster than when we fixed the input data.

**2. VADER vs ML is not a fair fight — but that's the point**
VADER is remarkable for zero-shot performance at 65%. A trained LR
model beats it by 13.6 points. This gap is the business case for
collecting labelled data.

**3. TF-IDF + LR is still extremely competitive**
At 160k tweets, TF-IDF (1–3 grams) + Logistic Regression achieves
78.8% accuracy in ~3 minutes of training. DistilBERT would reach
~88% but takes 10× longer to train and 50× longer to infer. For
latency-sensitive production systems, LR wins on the cost/accuracy tradeoff.

**4. Precision–Recall curves tell the real story**
Accuracy looks clean on balanced data. PR curves reveal how models
behave at different operating thresholds — essential for any real
deployment where false positives and false negatives have different costs.

**5. Negation words must survive stopword filtering**
A naive stopword filter removes "not", "never", "no" — words that
completely flip sentiment. "not bad" → "bad" would score negative.
Explicitly keeping negation words in the filter was a meaningful
accuracy improvement.

---

## 🔮 Next Steps (Roadmap)

- [x] TF-IDF + Logistic Regression baseline
- [x] VADER comparison with PR curves
- [x] Streamlit real-time demo
- [ ] Fine-tune DistilBERT (Week 2)
- [ ] Add neutral class (3-way classification)
- [ ] Real-time Twitter/X API integration
- [ ] Deploy to HuggingFace Spaces

---

## 📄 Dataset

Go, A., Bhayani, R. and Huang, L. (2009).
*Twitter sentiment classification using distant supervision.*
CS224N Project Report, Stanford.
[Kaggle mirror](https://www.kaggle.com/datasets/kazanova/sentiment140)
