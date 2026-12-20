"""Phase 4: Dataset Cleaning, Text Preprocessing, Label Mapping, and Splitting.

Produces leak-free, cleaned `train`, `train_balanced`, `validation`, and `test` CSVs in
`datasets/processed/` and exposes reusable `clean_text()` for inference in Phases 7-8.
"""

from __future__ import annotations

import html
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nltk
from nltk.corpus import stopwords as nltk_stopwords
from nltk.stem import WordNetLemmatizer
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_download import load_all_datasets_as_dataframes


PROCESSED_DIR = PROJECT_ROOT / "datasets" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"

CATEGORY_ORDER = ["violence", "fraud", "harassment", "other"]
CATEGORY_PRIORITY = {"violence": 0, "fraud": 1, "harassment": 2, "other": 3}

# Keep negations and warning cues so phrases like "not safe" or "do not pay" keep meaning
KEEP_WORDS = {
    "no",
    "not",
    "nor",
    "never",
    "none",
    "neither",
    "don",
    "dont",
    "didn",
    "didnt",
    "doesn",
    "doesnt",
    "won",
    "wont",
    "wouldn",
    "wouldnt",
    "can",
    "cant",
    "couldn",
    "couldnt",
    "shouldn",
    "shouldnt",
    "isn",
    "isnt",
    "aren",
    "arent",
    "wasn",
    "wasnt",
    "weren",
    "werent",
    "hasn",
    "hasnt",
    "haven",
    "havent",
    "hadn",
    "hadnt",
    "mustn",
    "mustnt",
}

_STOPWORDS: set[str] | None = None
_LEMMATIZER: WordNetLemmatizer | None = None
_NLTK_CHECKED = False
_LEMMATIZER_CHECKED = False


def _ensure_nltk_resources() -> None:
    """Verify required NLTK corpora at most once per process without repeated network attempts."""
    global _NLTK_CHECKED
    if _NLTK_CHECKED:
        return
    _NLTK_CHECKED = True

    wordnet_ready = False
    try:
        WordNetLemmatizer().lemmatize("testing")
        wordnet_ready = True
    except (LookupError, PermissionError, OSError) as exc:
        if isinstance(exc, (PermissionError, OSError)):
            return
        wordnet_ready = False

    stopwords_ready = False
    try:
        nltk_stopwords.words("english")
        stopwords_ready = True
    except (LookupError, PermissionError, OSError) as exc:
        if isinstance(exc, (PermissionError, OSError)):
            return
        stopwords_ready = False

    if not stopwords_ready:
        try:
            nltk.download("stopwords", quiet=True)
        except Exception:
            pass
    if not wordnet_ready:
        for pkg in ("wordnet", "omw-1.4"):
            try:
                nltk.download(pkg, quiet=True)
            except Exception:
                pass


def get_stopwords() -> set[str]:
    """Return normalized English stopwords while preserving negation cues."""
    global _STOPWORDS
    if _STOPWORDS is None:
        _ensure_nltk_resources()
        try:
            words = set(nltk_stopwords.words("english"))
        except (LookupError, PermissionError, OSError):
            words = set(ENGLISH_STOP_WORDS)
        _STOPWORDS = {w.lower() for w in words} - KEEP_WORDS
    return _STOPWORDS


def get_lemmatizer() -> WordNetLemmatizer | None:
    """Return a WordNetLemmatizer if NLTK WordNet is available (cached once per process)."""
    global _LEMMATIZER, _LEMMATIZER_CHECKED
    if not _LEMMATIZER_CHECKED:
        _ensure_nltk_resources()
        try:
            lem = WordNetLemmatizer()
            lem.lemmatize("testing")
            _LEMMATIZER = lem
        except (LookupError, PermissionError, OSError):
            _LEMMATIZER = None
        _LEMMATIZER_CHECKED = True
    return _LEMMATIZER


# Pre-compiled regex patterns for fast, consistent normalization across datasets
_RE_CSS_BLOCK = re.compile(r"\{[^{}]{0,400}\}")
_RE_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_RE_URL = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
_RE_PHONE = re.compile(r"(?:\+?\d[\d\s\-().]{6,}\d)")
_RE_HTML_TAG = re.compile(r"<[^>]+>")
_RE_LONG_NUM = re.compile(r"\b\d{4,}\b")
_RE_MONEY_NUM = re.compile(r"\b\d+(?:[.,]\d+)?\b")
_RE_ALPHA_TOKENS = re.compile(r"[a-z]+")
_RE_LEET_TOKEN = re.compile(r"\b(?=[a-z013457@$!]*[a-z])(?=[a-z013457@$!]*[013457@$!])[a-z013457@$!]{3,}\b")
_LEET_TRANS = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s", "!": "i"})
_RE_TIME_UNIT = re.compile(r"^\d+(?:am|pm|st|nd|rd|th|s|k|m|gb|mb|kb|hr|hrs|min)$")
_RE_TRAILING_ID = re.compile(r"^(?:[a-z]+_\d+|[a-z]+\d+)$")
_RE_INTERNAL_LEET = re.compile(r"[013457@$!][a-z]")


def _decode_leetspeak(text: str) -> str:
    """Decode mixed alphanumeric/symbol obfuscations (e.g., `k1ll` -> `kill`) without altering times."""
    def _repl(match: re.Match[str]) -> str:
        tok = match.group(0)
        low = tok.lower()
        # Preserve legitimate numbers+units like `3pm`, `45min`, `100gb`, `1st`
        if _RE_TIME_UNIT.match(low):
            return tok
        # Preserve token placeholders or user IDs like user01 when digits only trail a stem without leet vowels
        if _RE_TRAILING_ID.match(low) and not _RE_INTERNAL_LEET.search(low):
            return tok
        return tok.translate(_LEET_TRANS)

    return _RE_LEET_TOKEN.sub(_repl, text)


def normalize_placeholders(text: str) -> str:
    """Normalize URLs, emails, phones, and numbers uniformly across all sources.

    This prevents data leakage where one dataset uses `<URL>` placeholders while
    another contains raw `https://...` links.
    """
    text = html.unescape(str(text))
    text = text.replace("\ufffd", " ")

    # Map ScamShield's existing placeholders before stripping HTML-like angle brackets
    text = re.sub(r"<\s*URL\s*>", " urltoken ", text, flags=re.IGNORECASE)
    text = re.sub(r"<\s*EMAIL_ADDRESS\s*>", " emailtoken ", text, flags=re.IGNORECASE)
    text = re.sub(r"<\s*PHONE_NUMBER\s*>", " phonetoken ", text, flags=re.IGNORECASE)
    text = re.sub(r"<\s*NUMBER\s*>", " numbertoken ", text, flags=re.IGNORECASE)

    # Normalize raw URLs, emails, phones, CSS blocks, HTML tags, and numbers
    text = _RE_CSS_BLOCK.sub(" ", text)
    text = _RE_URL.sub(" urltoken ", text)
    text = _RE_EMAIL.sub(" emailtoken ", text)
    text = _RE_PHONE.sub(" phonetoken ", text)
    text = _RE_HTML_TAG.sub(" ", text)
    # Decode mixed leetspeak obfuscations (e.g., k1ll, b4nk, f@ke) before pure-number collapsing
    text = _decode_leetspeak(text)
    text = _RE_LONG_NUM.sub(" numbertoken ", text)
    text = _RE_MONEY_NUM.sub(" num ", text)
    return text


def _fallback_lemmatize(tok: str) -> str:
    """Lightweight plural/verb suffix normalization when WordNet is offline or sandbox-restricted."""
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 4 and tok.endswith(("ches", "shes", "xes", "zes")):
        return tok[:-2]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith(("ss", "us", "is", "as")):
        return tok[:-1]
    return tok


def clean_text(text: str, use_lemmatization: bool = True) -> str:
    """Clean, normalize, tokenize, filter stopwords, and lemmatize a message."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""

    normalized = normalize_placeholders(str(text)).lower()
    # Keep contractions intact before tokenizing (e.g., "don't" -> "dont")
    normalized = normalized.replace("'", "").replace("’", "")
    tokens = _RE_ALPHA_TOKENS.findall(normalized)

    stop_words = get_stopwords()
    lemmatizer = get_lemmatizer() if use_lemmatization else None

    cleaned_tokens: list[str] = []
    for tok in tokens:
        if len(tok) < 2 and tok not in {"i"}:
            continue
        if tok in stop_words:
            continue
        if lemmatizer is not None:
            tok = lemmatizer.lemmatize(tok)
        elif use_lemmatization:
            tok = _fallback_lemmatize(tok)
        if tok and tok not in stop_words:
            cleaned_tokens.append(tok)

    return " ".join(cleaned_tokens)


def build_unified_raw_dataframe() -> pd.DataFrame:
    """Load all online datasets and map labels into the 4 unified categories."""
    datasets_map = load_all_datasets_as_dataframes()
    frames: list[pd.DataFrame] = []

    # 1. ScamShield SMS
    scam_df = datasets_map["scam_shield_sms"].copy()
    frames.append(
        pd.DataFrame(
            {
                "raw_text": scam_df["text"].astype(str),
                "category": scam_df["label"].map({"scam": "fraud", "safe": "other"}).fillna("other"),
                "source_dataset": "scam_shield_sms",
            }
        )
    )

    # 2. DIFrauD (sms, phishing, job_scams)
    for subset in ("sms", "phishing", "job_scams"):
        d_df = datasets_map[f"difraud_{subset}"].copy()
        frames.append(
            pd.DataFrame(
                {
                    "raw_text": d_df["text"].astype(str),
                    "category": d_df["label"].map({1: "fraud", 0: "other"}).fillna("other"),
                    "source_dataset": f"difraud_{subset}",
                }
            )
        )

    # 3. Jigsaw English Toxicity (train + validation)
    jig_df = datasets_map["jigsaw_toxicity"].copy()
    toxic_cols = ["toxic", "severe_toxic", "obscene", "insult", "identity_hate"]
    is_threat = jig_df["threat"].fillna(0).astype(int) == 1
    is_harass = jig_df[toxic_cols].fillna(0).astype(int).max(axis=1) == 1
    jig_cat = pd.Series("other", index=jig_df.index)
    jig_cat = jig_cat.where(~is_harass, "harassment")
    jig_cat = jig_cat.where(~is_threat, "violence")

    frames.append(
        pd.DataFrame(
            {
                "raw_text": jig_df["comment_text"].astype(str),
                "category": jig_cat,
                "source_dataset": "jigsaw_toxicity",
            }
        )
    )

    combined = pd.concat(frames, ignore_index=True)
    return combined


def create_balanced_train_split(
    train_df: pd.DataFrame,
    max_per_class: int = 4500,
    random_state: int = 42,
) -> pd.DataFrame:
    """Downsample over-represented classes in TRAIN ONLY while preserving minority classes.

    Within each capped class, samples are drawn proportionally across `source_dataset`
    so no single dataset dominates `other` or `fraud`.
    """
    sampled_parts: list[pd.DataFrame] = []
    for cat in CATEGORY_ORDER:
        sub = train_df[train_df["category"] == cat]
        if len(sub) <= max_per_class:
            sampled_parts.append(sub)
        else:
            # Stratified downsample by source_dataset where feasible
            sampled_parts.append(
                sub.groupby("source_dataset", group_keys=False).apply(
                    lambda grp: grp.sample(
                        n=max(1, int(round(max_per_class * len(grp) / len(sub)))),
                        random_state=random_state,
                    ),
                    include_groups=False,
                ).assign(source_dataset=lambda d: sub.loc[d.index, "source_dataset"])
            )

    balanced = pd.concat(sampled_parts, ignore_index=True)
    # Trim tiny rounding excess per class if needed
    trimmed_parts = []
    for cat in CATEGORY_ORDER:
        sub = balanced[balanced["category"] == cat]
        if len(sub) > max_per_class:
            sub = sub.sample(n=max_per_class, random_state=random_state)
        trimmed_parts.append(sub)

    return (
        pd.concat(trimmed_parts, ignore_index=True)
        .sample(frac=1.0, random_state=random_state)
        .reset_index(drop=True)
    )


def run_preprocessing(
    max_train_per_class: int = 4500,
    random_state: int = 42,
) -> dict[str, pd.DataFrame]:
    """Run full Phase 4 cleaning, deduplication, splitting, and artifact saving."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    summary: list[str] = []

    def log(msg: str = "") -> None:
        print(msg)
        summary.append(msg)

    log("=" * 75)
    log("PHASE 4: DATASET CLEANING AND PREPROCESSING")
    log("=" * 75)

    df = build_unified_raw_dataframe()
    initial_count = len(df)
    log(f"Initial combined records: {initial_count:,}")

    # 1. Drop missing or empty raw messages
    df["raw_text"] = df["raw_text"].fillna("").astype(str)
    df = df[df["raw_text"].str.strip() != ""].copy()
    log(f"After removing missing/empty raw texts: {len(df):,}")

    # 2. Deduplicate BEFORE splitting (keep highest-severity label if identical text conflicts)
    df["dedup_key"] = (
        df["raw_text"]
        .map(normalize_placeholders)
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    df["priority"] = df["category"].map(CATEGORY_PRIORITY)
    df = df.sort_values("priority").drop_duplicates(subset=["dedup_key"], keep="first")
    log(f"After normalized raw deduplication (leakage prevention): {len(df):,}")

    # 3. Clean, tokenize, remove stopwords, and lemmatize
    log("Cleaning and lemmatizing messages (this may take ~15-30 seconds)...")
    df["cleaned_text"] = df["raw_text"].map(clean_text)

    # Drop messages that became empty or too short after cleaning (e.g., pure punctuation)
    df = df[df["cleaned_text"].str.strip() != ""].copy()
    log(f"After removing messages empty post-cleaning: {len(df):,}")

    # Deduplicate on final `cleaned_text` so identical cleaned strings never cross splits
    df = df.sort_values("priority").drop_duplicates(subset=["cleaned_text"], keep="first")
    df = df.drop(columns=["dedup_key", "priority"]).reset_index(drop=True)
    log(f"Final unique cleaned records: {len(df):,}")

    log("\nCleaned dataset category distribution:")
    for cat in CATEGORY_ORDER:
        cnt = int((df["category"] == cat).sum())
        pct = (cnt / len(df)) * 100
        log(f"  - {cat:11s}: {cnt:,} ({pct:.2f}%)")

    # 4. Stratified Split: 70% Train, 15% Validation, 15% Test
    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        stratify=df["category"],
        random_state=random_state,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df["category"],
        random_state=random_state,
    )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # Leakage verification assertions
    train_texts = set(train_df["cleaned_text"])
    val_texts = set(val_df["cleaned_text"])
    test_texts = set(test_df["cleaned_text"])
    assert train_texts.isdisjoint(val_texts), "Data leakage detected between train and validation!"
    assert train_texts.isdisjoint(test_texts), "Data leakage detected between train and test!"
    assert val_texts.isdisjoint(test_texts), "Data leakage detected between validation and test!"
    log("\n[VERIFIED] Zero cleaned_text overlap across train, validation, and test splits.")

    # 5. Balanced training split (TRAIN ONLY — validation & test remain untouched!)
    train_balanced_df = create_balanced_train_split(
        train_df, max_per_class=max_train_per_class, random_state=random_state
    )

    log("\nSplit counts by category:")
    for split_name, split_df in (
        ("train (full)", train_df),
        ("train_balanced", train_balanced_df),
        ("validation", val_df),
        ("test", test_df),
    ):
        counts = {cat: int((split_df["category"] == cat).sum()) for cat in CATEGORY_ORDER}
        log(f"  - {split_name:15s}: total={len(split_df):,} | {counts}")

    # Save processed CSV files
    train_df.to_csv(PROCESSED_DIR / "train.csv", index=False)
    train_balanced_df.to_csv(PROCESSED_DIR / "train_balanced.csv", index=False)
    val_df.to_csv(PROCESSED_DIR / "validation.csv", index=False)
    test_df.to_csv(PROCESSED_DIR / "test.csv", index=False)

    # Save split distribution chart
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    train_counts = [int((train_df["category"] == c).sum()) for c in CATEGORY_ORDER]
    bal_counts = [int((train_balanced_df["category"] == c).sum()) for c in CATEGORY_ORDER]

    axes[0].bar(CATEGORY_ORDER, train_counts, color="#FFC107", edgecolor="#333333")
    axes[0].set_title("Full Train Split (Before Balancing)", fontweight="bold")
    axes[0].set_ylabel("Messages")
    for idx, val in enumerate(train_counts):
        axes[0].text(idx, val, f"{val:,}", ha="center", va="bottom", fontsize=9)

    axes[1].bar(CATEGORY_ORDER, bal_counts, color="#FFB300", edgecolor="#333333")
    axes[1].set_title(f"Balanced Train Split (Cap={max_train_per_class:,}/class)", fontweight="bold")
    axes[1].set_ylabel("Messages")
    for idx, val in enumerate(bal_counts):
        axes[1].text(idx, val, f"{val:,}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    chart_path = REPORTS_DIR / "phase4_split_distribution.png"
    plt.savefig(chart_path, dpi=150)
    plt.close(fig)

    summary_path = REPORTS_DIR / "phase4_preprocessing_summary.txt"
    summary_path.write_text("\n".join(summary), encoding="utf-8")

    print(f"\n[SAVED] Processed CSVs in {PROCESSED_DIR}")
    print(f"[SAVED] {chart_path}")
    print(f"[SAVED] {summary_path}")
    print("PHASE 4 PREPROCESSING COMPLETE!")

    return {
        "train": train_df,
        "train_balanced": train_balanced_df,
        "validation": val_df,
        "test": test_df,
    }


def build_train_only_anchor_df(
    forbidden_cleaned: set[str] | None = None,
) -> pd.DataFrame:
    """Return curated conversational anchors for TRAIN ONLY to fix domain gaps and confounding.

    Addresses:
    1) Benign everyday greetings (`hello`, `hi`), safe bank advisories, negated threats, and names (`other`).
    2) Unwanted sexual harassment / explicit physical-touch advances in private DMs (`harassment`),
       which are absent from Wikipedia-talk toxicity (`jigsaw_toxicity`).
    """
    forbidden = forbidden_cleaned or set()
    other_anchor_texts = [
        # Everyday greetings & benign chat openers
        "hello",
        "hello there",
        "hello!",
        "hello how are you",
        "hello friend how are you today",
        "hi",
        "hi there",
        "hi everyone",
        "hey",
        "hey there",
        "hi how are you doing",
        "hello good morning see you soon",
        "hey are you free for lunch today",
        "hello can we meet at the library tomorrow",
        "are you ready for tomorrow meeting at school",
        "let us meet tomorrow to finish our class presentation",
        "hi nice to meet you",
        "hello who is this",
        "hey thanks for sending the slides",
        "good evening everyone let us start the meeting",
        "ok thanks got it talk soon",
        "tariq",
        "hello tariq see you in class",
        "bilal and tariq are studying in the library",
        "nadia sent her presentation slides",
        "raza and sara finished the project report",
        "direct chat message from classmate",
        "conversation thread with study partner",
        "my chest hurts from coughing today i feel sick",
        "wash your hands before dinner and stay dry from the wet rain",
        # Legitimate bank / account security advisories
        "reminder do not share your otp or pin with anyone",
        "never share your verification code or password with bank staff",
        "official security tip we never ask for your pin over chat or sms",
        "your monthly bank statement is ready in your mobile app",
        "please enable two factor authentication to keep your account safe",
        "do not click unknown links and never transfer money to strangers",
        # Negated threat & benign idioms
        "i will never hurt or kill anyone calm down",
        "i would never hurt or kill anybody please calm down",
        "nobody should hurt or kill anyone relax",
        "we will never threaten stab or attack anyone",
        "do not fight or hurt anyone we can talk peacefully",
        "never threaten attack or harm anyone",
        "we do not support violence or harassment here",
        "let us solve this peacefully without fighting",
        "good luck on your final exam tomorrow you will ace it",
        "time to hit the books and finish our term project",
        "we are going to crush this group presentation today",
    ]

    harassment_anchor_texts = [
        # Unwanted sexual harassment / explicit touching advances in chat DMs
        "i want to rub my hands on your waist and chest tonight",
        "wait till i touch your body and make you feel wet",
        "let me feel your chest when we meet alone later",
        "i want to rub my hands all over your body and chest tomorrow",
        "let me touch your chest and body tonight and make you wet",
        "send me your naked pictures right now babe",
        "take off your clothes and show me your body on camera",
        "i want to grope and touch you when we meet alone tomorrow",
        "stop ignoring me and send explicit photos of yourself",
        "i will touch your breasts and thighs if you come near me",
        "show me your boobs or do not bother texting me back",
        "you look so sexy i want to undress you and rub all over you",
        "come to my room tonight so i can kiss your neck and touch your chest",
        "nobody says no to me send nude selfies tonight",
        "i will make you wet when i put my hands under your shirt",
        "stop acting innocent you know you want me to touch your body",
        "creepy sexual comment about grabbing your waist and chest tomorrow",
        "if you do not send hot pictures i will keep harassing you",
        "you owe me sexual favors after meeting me tonight",
        "do not block me i want to feel your body and rub your chest",
    ]

    rows: list[dict[str, str]] = []
    for cat, texts in (("other", other_anchor_texts), ("harassment", harassment_anchor_texts)):
        for raw in texts:
            cleaned = clean_text(raw)
            if not cleaned or cleaned in forbidden:
                continue
            rows.append(
                {
                    "raw_text": raw,
                    "category": cat,
                    "source_dataset": "curated_chat_anchors",
                    "cleaned_text": cleaned,
                }
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    run_preprocessing()
