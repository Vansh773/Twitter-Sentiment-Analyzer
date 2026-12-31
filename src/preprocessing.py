"""
preprocessing.py — Advanced tweet preprocessing pipeline.

Pipeline (in order):
  1.  Decode HTML entities
  2.  Remove URLs  → URL token
  3.  Remove @mentions → USER token
  4.  Remove cashtags  → CASHTAG token
  5.  Expand emojis to descriptive text  (emoji library)
  6.  Split hashtags  (#MachineLearning → "machine learning")
  7.  Expand contractions
  8.  Normalise elongated words  (sooooo → so)
  9.  Remove non-alpha characters
  10. Lowercase
  11. Tokenise + stop-word filter + min-length filter
  12. Rejoin
"""

import re
import html
import logging
from functools import lru_cache
from typing import List, Optional

import emoji

from src.config import (
    MIN_TOKEN_LEN, URL_TOKEN, MENTION_TOKEN, CASHTAG_TOKEN
)

log = logging.getLogger(__name__)

# ── Compiled regex patterns ───────────────────────────────────────────────────
_RE_URL       = re.compile(r"https?://\S+|www\.\S+", re.I)
_RE_MENTION   = re.compile(r"@\w+")
_RE_CASHTAG   = re.compile(r"\$[A-Z]{1,5}\b")
_RE_HASHTAG   = re.compile(r"#(\w+)")
_RE_ELONGATED = re.compile(r"(.)\1{2,}")            # sooo → so (max 2 repeats)
_RE_NON_ALPHA = re.compile(r"[^a-z\s]")
_RE_WHITESPACE= re.compile(r"\s+")

# PascalCase / camelCase hashtag splitter  (#MachineLearning → machine learning)
_RE_CAMEL     = re.compile(r"([a-z])([A-Z])")
_RE_INITIALS  = re.compile(r"([A-Z]+)([A-Z][a-z])")

# ── Contractions map ──────────────────────────────────────────────────────────
CONTRACTIONS: dict[str, str] = {
    "ain't": "am not",      "aren't": "are not",    "can't": "cannot",
    "could've": "could have","couldn't": "could not","didn't": "did not",
    "doesn't": "does not",  "don't": "do not",       "hadn't": "had not",
    "hasn't": "has not",    "haven't": "have not",   "he'd": "he would",
    "he'll": "he will",     "he's": "he is",         "i'd": "i would",
    "i'll": "i will",       "i'm": "i am",           "i've": "i have",
    "isn't": "is not",      "it's": "it is",         "let's": "let us",
    "mightn't": "might not","mustn't": "must not",   "needn't": "need not",
    "shan't": "shall not",  "she'd": "she would",    "she'll": "she will",
    "she's": "she is",      "shouldn't": "should not","that's": "that is",
    "there's": "there is",  "they'd": "they would",  "they'll": "they will",
    "they're": "they are",  "they've": "they have",  "wasn't": "was not",
    "we'd": "we would",     "we'll": "we will",      "we're": "we are",
    "we've": "we have",     "weren't": "were not",   "what'll": "what will",
    "what're": "what are",  "what's": "what is",     "what've": "what have",
    "where's": "where is",  "who'd": "who would",    "who'll": "who will",
    "who're": "who are",    "who's": "who is",       "who've": "who have",
    "won't": "will not",    "wouldn't": "would not", "you'd": "you would",
    "you'll": "you will",   "you're": "you are",     "you've": "you have",
    "y'all": "you all",     "gonna": "going to",     "gotta": "got to",
    "wanna": "want to",     "kinda": "kind of",      "outta": "out of",
    "tryna": "trying to",   "lemme": "let me",       "gimme": "give me",
    "'cause": "because",    "cuz": "because",
}

# ── Bundled stop-words (no NLTK download required) ───────────────────────────
_ALL_STOP: set[str] = {
    "i","me","my","myself","we","our","ours","ourselves","you","your","yours",
    "yourself","yourselves","he","him","his","himself","she","her","hers",
    "herself","it","its","itself","they","them","their","theirs","themselves",
    "what","which","who","whom","this","that","these","those","am","is","are",
    "was","were","be","been","being","have","has","had","having","do","does",
    "did","doing","a","an","the","and","or","as","at","by","for","in","of",
    "on","to","with","if","then","than","so","because","while","about","after",
    "before","between","each","few","how","other","some","such","when","where",
    "will","would","could","should","may","might","shall","get","got","just",
    "also","like","s","t","ll","re","ve","d","m","now","here","there","from",
    "into","through","during","until","among","along","across","beyond","plus",
    "except","off","over","even","though","yet","both","either","one","two",
}
# Keep negation + intensifiers — they carry sentiment signal
_KEEP: set[str] = {
    "not","no","nor","never","very","too","more","most","above","below",
    "good","bad","best","worst","love","hate","again",
}
_STOP_WORDS = _ALL_STOP - _KEEP


# ── Hashtag splitter ──────────────────────────────────────────────────────────

@lru_cache(maxsize=8192)
def _split_hashtag(tag: str) -> str:
    """
    Split a hashtag token into words using camelCase / PascalCase detection,
    then fallback to a simple longest-match wordlist approach.

    Examples:
        #MachineLearning  → 'machine learning'
        #NLP              → 'nlp'
        #goodnews         → 'goodnews'   (no casing hints → keep as-is)
    """
    # camelCase / PascalCase → insert spaces
    s = _RE_INITIALS.sub(r"\1 \2", tag)
    s = _RE_CAMEL.sub(r"\1 \2", s)
    words = s.lower().split()
    return " ".join(words) if len(words) > 1 else tag.lower()


# ── Emoji handler ─────────────────────────────────────────────────────────────

def _expand_emojis(text: str) -> str:
    """
    Convert emoji characters to their CLDR short-name descriptions.
    😊 → 'smiling_face_with_smiling_eyes'
    ❤️ → 'red_heart'
    """
    return emoji.demojize(text, delimiters=(" ", " ")).strip()


# ── Contraction expander ──────────────────────────────────────────────────────

def _expand_contractions(text: str) -> str:
    pattern = re.compile(
        r"\b(" + "|".join(re.escape(k) for k in CONTRACTIONS) + r")\b",
        re.IGNORECASE
    )
    def replace(m):
        token = m.group(0).lower()
        return CONTRACTIONS.get(token, token)
    return pattern.sub(replace, text)


# ── Bundled English stop-words (no NLTK download required) ───────────────────
_ALL_STOP_WORDS: set[str] = {
    "i","me","my","myself","we","our","ours","ourselves","you","your","yours",
    "yourself","yourselves","he","him","his","himself","she","her","hers",
    "herself","it","its","itself","they","them","their","theirs","themselves",
    "what","which","who","whom","this","that","these","those","am","is","are",
    "was","were","be","been","being","have","has","had","having","do","does",
    "did","doing","a","an","the","and","or","as","at","by","for","in","of",
    "on","to","with","if","then","than","so","because","while","about","after",
    "before","between","each","few","how","other","some","such","when","where",
    "will","would","could","should","may","might","shall","get","got","just",
    "also","like","s","t","ll","re","ve","d","m","now","here","there","from",
    "into","through","during","including","until","against","among","along",
    "following","across","behind","beyond","plus","except","up","out","around",
    "down","off","over","even","though","yet","both","either","neither","one",
    "two","three","four","five","six","seven","eight","nine","ten","its","ive",
}

# Words intentionally kept (negation-important):
_KEEP_WORDS: set[str] = {
    "not","no","nor","never","very","too","against","again","more","most",
    "above","below","up","down","good","bad","best","worst","love","hate",
}

_STOP_WORDS = _ALL_STOP_WORDS - _KEEP_WORDS


# ── Tokeniser (regex-based, no NLTK download) ─────────────────────────────────
_RE_TOKENIZE = re.compile(r"[a-z_][a-z_]*")


# ── Master pipeline ───────────────────────────────────────────────────────────

def clean_tweet(text: str, *, keep_tokens: bool = False) -> str | List[str]:
    """
    Full preprocessing pipeline for a single tweet string.

    Parameters
    ----------
    text        : raw tweet text
    keep_tokens : if True, return list of tokens; else return joined string

    Returns
    -------
    Cleaned string (or token list if keep_tokens=True)
    """
    if not isinstance(text, str) or not text.strip():
        return [] if keep_tokens else ""

    # 1. HTML decode
    text = html.unescape(text)

    # 2. URLs
    text = _RE_URL.sub(f" {URL_TOKEN} ", text)

    # 3. @mentions
    text = _RE_MENTION.sub(f" {MENTION_TOKEN} ", text)

    # 4. $CASHTAGS
    text = _RE_CASHTAG.sub(f" {CASHTAG_TOKEN} ", text)

    # 5. Emojis → descriptive text
    text = _expand_emojis(text)

    # 6. Hashtag splitting  (#ML → 'ml',  #MachineLearning → 'machine learning')
    text = _RE_HASHTAG.sub(lambda m: " " + _split_hashtag(m.group(1)) + " ", text)

    # 7. Contraction expansion
    text = _expand_contractions(text)

    # 8. Elongated chars  (soooo → so)
    text = _RE_ELONGATED.sub(r"\1\1", text)

    # 9. Lowercase + remove non-alpha (keep spaces)
    text = text.lower()
    text = _RE_NON_ALPHA.sub(" ", text)

    # 10. Tokenise (regex — no external dependencies)
    tokens: List[str] = _RE_TOKENIZE.findall(text)

    # 11. Filter: stop-words & min length
    tokens = [
        t for t in tokens
        if t not in _STOP_WORDS and len(t) >= MIN_TOKEN_LEN
    ]

    return tokens if keep_tokens else " ".join(tokens)


def preprocess_series(series, *, n_jobs: int = 1, verbose: bool = True) -> List[str]:
    """
    Preprocess a pandas Series of tweets efficiently.

    Parameters
    ----------
    series  : pd.Series of raw tweet strings
    n_jobs  : number of parallel workers (requires joblib)
    verbose : show tqdm progress bar

    Returns
    -------
    List of cleaned tweet strings
    """
    from tqdm import tqdm
    import pandas as pd

    texts: List[str] = series.tolist()

    if n_jobs == 1:
        if verbose:
            texts = [clean_tweet(t) for t in tqdm(texts, desc="Preprocessing", unit="tweet")]
        else:
            texts = [clean_tweet(t) for t in texts]
    else:
        from joblib import Parallel, delayed
        if verbose:
            log.info(f"Parallel preprocessing with {n_jobs} workers…")
        texts = Parallel(n_jobs=n_jobs, backend="loky")(
            delayed(clean_tweet)(t)
            for t in tqdm(texts, desc="Preprocessing", unit="tweet", disable=not verbose)
        )

    return texts


# ── Quick sanity check ────────────────────────────────────────────────────────
if __name__ == "__main__":
    samples = [
        "I LOOOOVE this! 😍❤️ #MachineLearning is amazing https://t.co/xyz @user",
        "@john can't believe you won't come... 😢 #SoSad #badDay",
        "RT @ElonMusk: $TSLA is gonna moon!! 🚀🚀🚀 #ToTheMoon",
        "The new update isn't working at all. SO FRUSTRATED 😤 #TechProblems",
        "Just had the best coffee ever ☕ feeling great today! 😊",
    ]
    print("=" * 60)
    for raw in samples:
        cleaned = clean_tweet(raw)
        tokens  = clean_tweet(raw, keep_tokens=True)
        print(f"RAW     : {raw}")
        print(f"CLEANED : {cleaned}")
        print(f"TOKENS  : {tokens}")
        print("-" * 60)
