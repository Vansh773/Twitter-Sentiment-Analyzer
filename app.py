"""
app.py — Streamlit demo for Twitter Sentiment Analyser.

Features
--------
  • Real-time sentiment scoring on any typed tweet
  • Side-by-side VADER vs LR comparison
  • Emoji-powered visual gauges
  • Preprocessing transparency (shows what the model actually sees)
  • Batch demo on 5 sample tweets
  • Model performance metrics sidebar

Run
---
  streamlit run app.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st
import numpy as np
import plotly.graph_objects as go

from src.predict import SentimentPredictor
from src.preprocessing import clean_tweet
from src.config import APP_TITLE, APP_DESCRIPTION, METRICS_JSON, PR_CURVE_PATH

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title  = "Twitter Sentiment Analyser",
    page_icon   = "🐦",
    layout      = "wide",
    initial_sidebar_state = "expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Space+Grotesk:wght@400;600;700&display=swap');

  html, body, [class*="css"] { font-family: 'Space Grotesk', sans-serif; }
  code, pre { font-family: 'JetBrains Mono', monospace; }

  /* Dark background */
  .stApp { background: #0E0E1A; }

  /* Main header */
  .hero-title {
    font-size: 2.8rem;
    font-weight: 700;
    background: linear-gradient(135deg, #00C9FF 0%, #FF6B6B 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: -0.5px;
  }
  .hero-sub {
    color: #8888AA;
    font-size: 1.05rem;
    margin-top: -0.5rem;
  }

  /* Sentiment cards */
  .card {
    background: #1A1A2E;
    border: 1px solid #2A2A4A;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    margin: 0.5rem 0;
  }
  .card-positive { border-left: 4px solid #00C9FF; }
  .card-negative { border-left: 4px solid #FF6B6B; }
  .card-neutral  { border-left: 4px solid #8888AA; }

  .model-label {
    font-size: 0.75rem;
    font-family: 'JetBrains Mono', monospace;
    color: #8888AA;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    margin-bottom: 0.2rem;
  }
  .sentiment-value {
    font-size: 1.6rem;
    font-weight: 700;
    margin: 0;
  }
  .sentiment-positive { color: #00C9FF; }
  .sentiment-negative { color: #FF6B6B; }
  .sentiment-neutral  { color: #8888AA; }

  .confidence-bar {
    background: #2A2A4A;
    border-radius: 4px;
    height: 6px;
    margin-top: 0.5rem;
    overflow: hidden;
  }
  .confidence-fill-pos { background: linear-gradient(90deg, #00C9FF, #0066FF); height: 100%; border-radius: 4px; }
  .confidence-fill-neg { background: linear-gradient(90deg, #FF6B6B, #FF0044); height: 100%; border-radius: 4px; }

  .clean-box {
    background: #12122A;
    border: 1px dashed #3A3A5A;
    border-radius: 8px;
    padding: 0.6rem 0.9rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
    color: #9999BB;
    margin-top: 0.8rem;
  }

  /* Sidebar */
  .metric-row { display: flex; justify-content: space-between; margin: 0.2rem 0; }
  .metric-name { color: #8888AA; font-size: 0.85rem; }
  .metric-val  { color: #E8E8F0; font-weight: 600; font-size: 0.85rem; }

  /* Divider */
  hr { border: none; border-top: 1px solid #2A2A4A; margin: 1.5rem 0; }
</style>
""", unsafe_allow_html=True)


# ── Load predictor (cached) ────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading models…")
def load_predictor() -> SentimentPredictor:
    return SentimentPredictor()


# ── Gauge chart ───────────────────────────────────────────────────────────────
def make_gauge(value: float, label: str, color: str) -> go.Figure:
    """Plotly gauge for VADER compound score [-1, 1] or probability [0, 1]."""
    fig = go.Figure(go.Indicator(
        mode  = "gauge+number",
        value = value,
        title = {"text": label, "font": {"size": 13, "color": "#8888AA",
                                          "family": "JetBrains Mono"}},
        number= {"font": {"size": 28, "color": "#E8E8F0", "family": "Space Grotesk"},
                 "valueformat": ".3f"},
        gauge = {
            "axis"      : {"range": [-1, 1] if "compound" in label.lower() else [0, 1],
                           "tickcolor": "#4A4A6A", "dtick": 0.5},
            "bar"       : {"color": color, "thickness": 0.25},
            "bgcolor"   : "#1A1A2E",
            "borderwidth": 0,
            "steps"     : [
                {"range": [-1, 0] if "compound" in label.lower() else [0, 0.5],
                 "color": "rgba(255, 107, 107, 0.13)"},
                {"range": [0, 1] if "compound" in label.lower() else [0.5, 1],
                 "color": "rgba(0, 201, 255, 0.13)"},
            ],
            "threshold" : {
                "line" : {"color": "#FFFFFF44", "width": 2},
                "value": 0 if "compound" in label.lower() else 0.5,
            },
        },
    ))
    fig.update_layout(
        height=220,
        margin=dict(t=30, b=10, l=20, r=20),
        paper_bgcolor="#0E0E1A",
        font_color="#E8E8F0",
    )
    return fig


# ── Sentiment card HTML ───────────────────────────────────────────────────────
def sentiment_card(model_name: str, result: dict | None) -> str:
    if result is None:
        return f"""
        <div class="card card-neutral">
          <div class="model-label">{model_name}</div>
          <p class="sentiment-value sentiment-neutral">N/A</p>
          <small style="color:#6666AA">Model not loaded — run train.py first</small>
        </div>"""

    cls   = "positive" if result["label"] == 1 else "negative"
    emoji = "🟢" if result["label"] == 1 else "🔴"
    conf  = result.get("confidence", result.get("prob_pos", 0.5))
    bar_w = int(conf * 100)

    return f"""
    <div class="card card-{cls}">
      <div class="model-label">{model_name}</div>
      <p class="sentiment-value sentiment-{cls}">{emoji} {result['sentiment'].upper()}</p>
      <small style="color:#8888AA">Confidence: <b style="color:#E8E8F0">{conf:.1%}</b></small>
      <div class="confidence-bar">
        <div class="confidence-fill-{'pos' if cls=='positive' else 'neg'}" style="width:{bar_w}%"></div>
      </div>
    </div>"""


# ── Main layout ───────────────────────────────────────────────────────────────
def main():
    predictor = load_predictor()

    # ── Hero ─────────────────────────────────────────────────────────────────
    st.markdown('<h1 class="hero-title">🐦 Twitter Sentiment Analyser</h1>', unsafe_allow_html=True)
    st.markdown('<p class="hero-sub">Real-time sentiment scoring · VADER vs Logistic Regression · Emoji-aware preprocessing</p>', unsafe_allow_html=True)
    st.markdown("<hr>", unsafe_allow_html=True)

    # ── Sidebar: metrics & info ───────────────────────────────────────────────
    with st.sidebar:
        st.markdown("### 📊 Model Performance")
        st.markdown("*(on 32k held-out test tweets)*")

        if METRICS_JSON.exists():
            import json
            with open(METRICS_JSON) as f:
                metrics = json.load(f)

            for model_key, model_name in [("lr", "Logistic Regression"), ("vader", "VADER")]:
                m = metrics.get(model_key, {})
                st.markdown(f"**{model_name}**")
                cols = st.columns(2)
                cols[0].metric("Accuracy",  f"{m.get('accuracy',0):.2%}")
                cols[1].metric("F1 Macro",  f"{m.get('f1_macro',0):.2%}")
                cols[0].metric("ROC-AUC",   f"{m.get('roc_auc',0):.3f}")
                cols[1].metric("Avg Prec.", f"{m.get('avg_precision',0):.3f}")
                st.markdown("---")
        else:
            st.info("Run `python train.py` to populate metrics here.")

        if PR_CURVE_PATH.exists():
            st.markdown("### 📈 Precision–Recall Curve")
            st.image(str(PR_CURVE_PATH), use_column_width=True)

        st.markdown("---")
        st.markdown("### 🔧 How it works")
        st.markdown("""
**Preprocessing pipeline:**
1. HTML decode
2. URL → `URL` token
3. @mention → `USER` token
4. Emoji → descriptive text
5. Hashtag splitting
6. Contraction expansion
7. Elongation normalisation
8. Stopword removal

**VADER:** Rule-based, no training needed. Works on raw text.

**LR:** TF-IDF (1–3 grams, 150k features) + Logistic Regression trained on 1.6M tweets.
        """)

    # ── Input area ───────────────────────────────────────────────────────────
    st.markdown("### ✍️ Enter a Tweet")
    col_input, col_btn = st.columns([5, 1])

    with col_input:
        tweet_text = st.text_area(
            label       = "Tweet text",
            placeholder = "Try: Just got my new laptop!! Absolutely LOVE it 😍 #TechLife",
            height      = 100,
            label_visibility = "collapsed",
        )

    with col_btn:
        st.markdown("<br>", unsafe_allow_html=True)
        analyse = st.button("🔍 Analyse", type="primary", use_container_width=True)

    # ── Quick samples ─────────────────────────────────────────────────────────
    st.markdown("**Try a sample:**")
    sample_tweets = [
        "Just got the new iPhone — absolutely LOVE it! 😍 #Apple",
        "Can't believe this product broke after one day. Worst purchase ever 😤",
        "The weather is ok I guess, nothing special.",
        "OMGGG I'm so HAPPY right now!!! Best day ever 🥳🎉🎊",
        "So tired of all these delays. This is ridiculous 😡 #Fail",
    ]

    sample_cols = st.columns(len(sample_tweets))
    for i, (col, sample) in enumerate(zip(sample_cols, sample_tweets)):
        if col.button(f"#{i+1}", key=f"sample_{i}", help=sample[:60]):
            tweet_text = sample
            analyse    = True

    # ── Results ───────────────────────────────────────────────────────────────
    if analyse and tweet_text.strip():
        result = predictor.predict_one(tweet_text.strip())

        st.markdown("<hr>", unsafe_allow_html=True)
        st.markdown("### 🎯 Results")

        # ── Sentiment cards ───────────────────────────────────────────────────
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(
                sentiment_card("VADER", result["vader"]),
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                sentiment_card("LOGISTIC REGRESSION", result["lr"]),
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                sentiment_card("ENSEMBLE (avg)", result["ensemble"]),
                unsafe_allow_html=True,
            )

        # ── VADER gauge breakdown ─────────────────────────────────────────────
        st.markdown("#### 📡 VADER Score Breakdown")
        g1, g2, g3, g4 = st.columns(4)

        vader = result["vader"]
        with g1:
            st.plotly_chart(
                make_gauge(vader["compound"], "Compound Score", "#8888FF"),
                use_container_width=True, config={"displayModeBar": False},
            )
        with g2:
            st.plotly_chart(
                make_gauge(vader["positive"], "Positive", "#00C9FF"),
                use_container_width=True, config={"displayModeBar": False},
            )
        with g3:
            st.plotly_chart(
                make_gauge(vader["negative"], "Negative", "#FF6B6B"),
                use_container_width=True, config={"displayModeBar": False},
            )
        with g4:
            st.plotly_chart(
                make_gauge(vader["neutral"], "Neutral", "#8888AA"),
                use_container_width=True, config={"displayModeBar": False},
            )

        # ── Preprocessing transparency ────────────────────────────────────────
        with st.expander("🔬 What the model actually sees (preprocessed text)"):
            st.markdown(
                f'<div class="clean-box">{result["clean_text"] or "<em>empty after preprocessing</em>"}</div>',
                unsafe_allow_html=True,
            )
            delta = len(tweet_text) - len(result["clean_text"])
            st.caption(
                f"Original: {len(tweet_text)} chars → Cleaned: {len(result['clean_text'])} chars "
                f"(removed {delta} chars)"
            )

    elif analyse:
        st.warning("Please enter some tweet text first.")

    # ── Batch demo at bottom ──────────────────────────────────────────────────
    st.markdown("<hr>", unsafe_allow_html=True)
    with st.expander("📋 Batch Demo — 5 example tweets"):
        demo_tweets = [
            "I LOVE this! Best product ever 😍❤️ #Amazing",
            "This is terrible, nothing works 😠 #Broken",
            "Just woke up, had coffee, going to work.",
            "So grateful for all my friends 🙏 what a beautiful day",
            "My flight was cancelled AGAIN. Absolutely done with this airline. 😤",
        ]
        results = predictor.predict_batch(demo_tweets)
        for r in results:
            vader_s = r["vader"]["sentiment"]
            lr_s    = r["lr"]["sentiment"] if r["lr"] else "N/A"
            match   = "✅" if (r["lr"] and r["vader"]["label"] == r["lr"]["label"]) else "⚠️"
            st.markdown(
                f"**{r['raw_text'][:80]}**  \n"
                f"VADER: `{vader_s}` | LR: `{lr_s}` {match}"
            )
            st.markdown("---")

    # ── Footer ────────────────────────────────────────────────────────────────
    st.markdown(
        "<center><small style='color:#4A4A6A'>"
        "Trained on Sentiment140 (1.6M tweets) · "
        "TF-IDF + Logistic Regression · VADER · "
        "Built with ❤️ for NLP internship portfolio"
        "</small></center>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
