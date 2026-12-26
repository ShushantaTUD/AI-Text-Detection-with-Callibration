"""
SHAP Explanation for AI-Generated Text Detection
=================================================
Loads a trained XGBoost model and applies SHAP explanations to a single
text prediction, generating rich visualizations that describe *why* the
text is predicted as AI-generated or human-written.

Configuration
-------------
Edit the global variables below:
    MODEL_PATH   – path to your trained .joblib model
    INPUT_TEXT   – the text sample to analyse
    OUTPUT_DIR   – directory where visualizations are saved

Usage
-----
    1. Set MODEL_PATH, INPUT_TEXT, and OUTPUT_DIR below
    2. Run:  python shap_explain.py

Requirements
------------
    pip install xgboost shap joblib matplotlib numpy pandas scipy
    pip install spacy textstat textblob gensim language-tool-python
    python -m spacy download en_core_web_sm
    python -m textblob.download_corpora
"""

import os
import sys
import warnings
import json
import tempfile

import joblib
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for saving plots
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import shap

# ===================================================================
# CONFIGURATION — edit these variables before running
# ===================================================================

MODEL_PATH = "/Users/shushanta/Downloads/XAI-main 6/src/xai/XGB_model.joblib"       # Path to the trained .joblib model

INPUT_TEXT = """
Modern classrooms often emphasize technical competence, yet many students
still struggle with basic collaboration skills. This challenge becomes
visible when group projects break down because individuals feel unheard
or undervalued. Teachers often interpret this as a lack of motivation,
but the root cause is usually a lack of structured opportunities to
practice empathy and communication.
"""

OUTPUT_DIR = "./shap_results"           # Directory where all outputs will be saved

# ---------------------------------------------------------------------------
# Feature list (must match training order exactly)
# ---------------------------------------------------------------------------
FEATURES = [
    "character_count", "word_count", "paragraph_count", "stopword_count",
    "unique_word_count", "sentiment_subjectivity", "discourse_marker_count",
    "sentence_complexity", "punctuation_count", "sentence_length_difference",
    "type_token_ratio", "word_entropy", "flesch_reading_ease", "gzip_ratio",
    "question_stmt_ratio", "clause_sentence_ratio", "modal_freq",
    "pronoun_ratio", "pos_diversity", "hapax_ratio",
    "sentence_length_variation", "repetition_rate", "specificity_score",
    "figurative_language_score", "paragraph_coherence_consistency",
    "transition_variety_score", "grammatical_mistakes",
    "pos_2gram_variety", "pos_3gram_variety", "pos_4gram_variety",
]

# Human-friendly descriptions for each feature (used in the report)
FEATURE_DESCRIPTIONS = {
    "character_count": "Total character count of the text",
    "word_count": "Total word count",
    "paragraph_count": "Number of paragraphs",
    "stopword_count": "Count of common stop-words (the, is, at ...)",
    "unique_word_count": "Number of distinct words",
    "sentiment_subjectivity": "Subjectivity score (0 = objective, 1 = subjective)",
    "discourse_marker_count": "Usage of discourse markers (however, therefore ...)",
    "sentence_complexity": "Composite readability / complexity score",
    "punctuation_count": "Total punctuation characters",
    "sentence_length_difference": "Gap between longest and shortest sentence (words)",
    "type_token_ratio": "Lexical diversity (unique words / total words)",
    "word_entropy": "Shannon entropy of word distribution",
    "flesch_reading_ease": "Flesch reading-ease score",
    "gzip_ratio": "Compression ratio (lower = more repetitive)",
    "question_stmt_ratio": "Ratio of questions to statements",
    "clause_sentence_ratio": "Subordinate clauses per sentence",
    "modal_freq": "Frequency of modal verbs (can, should, must ...)",
    "pronoun_ratio": "Proportion of pronouns",
    "pos_diversity": "Entropy of part-of-speech tag distribution",
    "hapax_ratio": "Ratio of words appearing only once",
    "sentence_length_variation": "Std-dev of sentence lengths",
    "repetition_rate": "Rate of repeated bigrams",
    "specificity_score": "Proportion of concrete nouns / proper nouns / numbers",
    "figurative_language_score": "Count of figurative language markers",
    "paragraph_coherence_consistency": "Mean cosine similarity between consecutive paragraphs",
    "transition_variety_score": "Count of transition phrases used",
    "grammatical_mistakes": "Number of grammatical errors detected",
    "pos_2gram_variety": "Unique POS bigram types",
    "pos_3gram_variety": "Unique POS trigram types",
    "pos_4gram_variety": "Unique POS 4-gram types",
}


# ===================================================================
# Feature extraction functions (mirrors notebook exactly)
# ===================================================================

def _lazy_load_nlp():
    """Load spaCy model once and cache it."""
    import spacy
    if not hasattr(_lazy_load_nlp, "_nlp"):
        _lazy_load_nlp._nlp = spacy.load("en_core_web_sm")
    return _lazy_load_nlp._nlp


def _lazy_load_language_tool():
    """Load LanguageTool once and cache it."""
    import language_tool_python
    if not hasattr(_lazy_load_language_tool, "_tool"):
        _lazy_load_language_tool._tool = language_tool_python.LanguageTool("en-US")
    return _lazy_load_language_tool._tool


# --- individual feature functions ---

def vocabSize(sentence):
    nlp = _lazy_load_nlp()
    doc = nlp(sentence.lower())
    tokens = set(token.text for token in doc if not token.is_punct)
    return len(tokens)


def sentence_complexity(sentence):
    import textstat
    flesch_score = textstat.flesch_reading_ease(sentence)
    fk_grade_level = textstat.flesch_kincaid_grade(sentence)
    gunning_fog = textstat.gunning_fog(sentence)
    smog_index = textstat.smog_index(sentence)
    return flesch_score * 0.2 + fk_grade_level * 0.3 + gunning_fog * 0.3 + smog_index * 0.2


def punctuation_count(paragraph):
    import string
    return sum(1 for char in paragraph if char in string.punctuation)


def sentence_length_difference(paragraph):
    import re
    sentences = re.split(r"[.!?]", paragraph)
    sentences = [s.strip() for s in sentences if s.strip()]
    if not sentences:
        return 0
    lengths = [len(s.split()) for s in sentences]
    return max(lengths) - min(lengths)


def type_token_ratio(text):
    words = text.split()
    if len(words) == 0:
        return 0
    return len(set(words)) / len(words)


def count_discourse_markers(text):
    markers = ["however", "therefore", "although", "nevertheless", "hence"]
    return sum(text.lower().count(m) for m in markers)


def word_entropy(text):
    from collections import Counter
    from scipy.stats import entropy as sp_entropy
    nlp = _lazy_load_nlp()
    doc = nlp(text)
    words = [t.lemma_.lower() for t in doc if t.is_alpha]
    if not words:
        return 0
    freqs = list(Counter(words).values())
    return sp_entropy(freqs)


def flesch_reading_ease(text):
    import textstat
    try:
        return textstat.flesch_reading_ease(text)
    except Exception:
        return 0


def gzip_ratio(text):
    import gzip as gz
    if len(text) == 0:
        return 0
    compressed = len(gz.compress(text.encode("utf-8")))
    return compressed / len(text)


def negation_frequency(text):
    nlp = _lazy_load_nlp()
    doc = nlp(text)
    negations = [t for t in doc if t.dep_ == "neg" or t.lemma_.lower() in ["not", "no", "never", "none", "n't"]]
    total_words = len([t for t in doc if t.is_alpha])
    return len(negations) / (total_words + 1e-5)


def question_statement_ratio(text):
    nlp = _lazy_load_nlp()
    doc = nlp(text)
    sentences = list(doc.sents)
    if not sentences:
        return 0
    q = sum(1 for s in sentences if s.text.strip().endswith("?"))
    st = sum(1 for s in sentences if s.text.strip().endswith("."))
    return q / (st + 1e-5)


def clause_to_sentence_ratio(text):
    nlp = _lazy_load_nlp()
    doc = nlp(text)
    sentences = list(doc.sents)
    if not sentences:
        return 0
    clause_markers = ("mark", "advcl", "ccomp", "xcomp", "acl", "relcl", "conj")
    clause_count = sum(1 for t in doc if t.dep_ in clause_markers)
    return clause_count / len(sentences)


def modal_verb_frequency(text):
    nlp = _lazy_load_nlp()
    doc = nlp(text)
    modals = {"can", "could", "may", "might", "shall", "should", "will", "would", "must"}
    modal_count = sum(1 for t in doc if t.lemma_.lower() in modals)
    total_words = len([t for t in doc if t.is_alpha])
    return modal_count / (total_words + 1e-5)


def pronoun_ratio(text):
    nlp = _lazy_load_nlp()
    doc = nlp(text)
    pronouns = [t for t in doc if t.pos_ == "PRON"]
    total_words = len([t for t in doc if t.is_alpha])
    return len(pronouns) / (total_words + 1e-5)


def pos_diversity(text):
    from collections import Counter
    from scipy.stats import entropy as sp_entropy
    nlp = _lazy_load_nlp()
    doc = nlp(text)
    tags = [t.pos_ for t in doc if t.is_alpha]
    if not tags:
        return 0
    return sp_entropy(list(Counter(tags).values()))


def hapax_legomena_ratio(text):
    from collections import Counter
    nlp = _lazy_load_nlp()
    doc = nlp(text)
    words = [t.lemma_.lower() for t in doc if t.is_alpha]
    if not words:
        return 0
    freqs = Counter(words)
    hapax = sum(1 for _, f in freqs.items() if f == 1)
    return hapax / len(freqs)


def get_sentiment_subjectivity(text):
    from textblob import TextBlob
    return TextBlob(text).sentiment.subjectivity


def count_stopwords(text):
    from nltk.corpus import stopwords
    sw = set(stopwords.words("english"))
    return len([w for w in text.split() if w.lower() in sw])


def sentence_length_variation(text):
    from nltk.tokenize import sent_tokenize
    sentences = sent_tokenize(text)
    lengths = [len(s.split()) for s in sentences if len(s.split()) > 0]
    if len(lengths) < 2:
        return 0.0
    return float(np.std(lengths))


def repetition_rate(text):
    from collections import Counter
    words = [w.lower() for w in text.split()]
    bigrams = [(words[i], words[i + 1]) for i in range(len(words) - 1)]
    if len(bigrams) == 0:
        return 0
    counts = Counter(bigrams)
    repeated = sum(1 for _, c in counts.items() if c > 1)
    return repeated / len(bigrams)


def specificity_score(text):
    nlp = _lazy_load_nlp()
    doc = nlp(text)
    concrete_tags = {"NOUN", "PROPN", "NUM"}
    concrete_count = sum(1 for token in doc if token.pos_ in concrete_tags)
    if len(doc) == 0:
        return 0
    return concrete_count / len(doc)


_figurative_markers = [
    "like", "as if", "as though", "metaphor", "symbolic",
    "resembles", "reminds me of", "figurative",
]


def figurative_language_score(text):
    t = text.lower()
    return sum(t.count(m) for m in _figurative_markers)


def paragraph_coherence_consistency(text):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    paragraphs = [p.strip() for p in text.split("\n") if len(p.strip()) > 0]
    if len(paragraphs) < 2:
        return 0
    vec = TfidfVectorizer().fit_transform(paragraphs)
    sims = [cosine_similarity(vec[i], vec[i + 1])[0][0] for i in range(len(paragraphs) - 1)]
    return float(np.mean(sims))


def predictability_score(text):
    import math
    from collections import Counter
    words = [w.lower() for w in text.split()]
    counts = Counter(words)
    total = len(words)
    if total == 0:
        return 0
    probs = [counts[w] / total for w in words]
    surprise = [-math.log(p) for p in probs]
    return float(np.mean(surprise))


_hedge_words = {
    "maybe", "perhaps", "sort of", "kind of", "i guess",
    "probably", "possibly", "apparently", "roughly",
}


def hedge_uncertainty_score(text):
    t = text.lower()
    return sum(t.count(hw) for hw in _hedge_words)


_transitions = [
    "however", "therefore", "meanwhile", "moreover", "furthermore",
    "in contrast", "on the other hand", "overall", "in summary",
]


def transition_variety_score(text):
    t = text.lower()
    return sum(t.count(w) for w in _transitions)


def grammatical_mistakes(text):
    tool = _lazy_load_language_tool()
    return len(tool.check(text))


def pos_tag_ngrams(text, n=2):
    from collections import Counter
    nlp = _lazy_load_nlp()
    doc = nlp(text)
    tags = [token.pos_ for token in doc if token.is_alpha]
    if len(tags) < n:
        return {}
    ngrams = zip(*[tags[i:] for i in range(n)])
    return Counter(ngrams)


def pos_ngram_variety(text, n=2):
    return len(pos_tag_ngrams(text, n))


# ===================================================================
# Unified feature extraction (mirrors notebook's get_features_from_text)
# ===================================================================

def get_features_from_text(text: str) -> pd.DataFrame:
    """
    Extract ALL 30 linguistic features from a single text string.
    Returns a 1-row DataFrame with columns ordered to match FEATURES.
    """
    from nltk.tokenize import sent_tokenize
    from nltk.corpus import stopwords
    from textblob import TextBlob

    stop_words = set(stopwords.words("english"))

    data = {
        "character_count": len(text),
        "word_count": len(text.split()),
        "sentence_count": len(sent_tokenize(text)),
        "paragraph_count": len(text.split("\n")),
        "stopword_count": len([w for w in text.split() if w.lower() in stop_words]),
        "unique_word_count": len(set(text.split())),
        "sentiment_polarity": TextBlob(text).sentiment.polarity,
        "sentiment_subjectivity": TextBlob(text).sentiment.subjectivity,
        "discourse_marker_count": count_discourse_markers(text),
        "vocab_size": vocabSize(text),
        "sentence_complexity": sentence_complexity(text),
        "punctuation_count": punctuation_count(text),
        "sentence_length_difference": sentence_length_difference(text),
        "type_token_ratio": type_token_ratio(text),
        "word_entropy": word_entropy(text),
        "flesch_reading_ease": flesch_reading_ease(text),
        "gzip_ratio": gzip_ratio(text),
        "negation_freq": negation_frequency(text),
        "question_stmt_ratio": question_statement_ratio(text),
        "clause_sentence_ratio": clause_to_sentence_ratio(text),
        "modal_freq": modal_verb_frequency(text),
        "pronoun_ratio": pronoun_ratio(text),
        "pos_diversity": pos_diversity(text),
        "hapax_ratio": hapax_legomena_ratio(text),
        "sentence_length_variation": sentence_length_variation(text),
        "repetition_rate": repetition_rate(text),
        "personal_voice_score": 0,  # computed but not in FEATURES
        "emotion_variation": 0,     # computed but not in FEATURES
        "specificity_score": specificity_score(text),
        "figurative_language_score": figurative_language_score(text),
        "paragraph_coherence_consistency": paragraph_coherence_consistency(text),
        "predictability_score": predictability_score(text),
        "hedge_uncertainty_score": hedge_uncertainty_score(text),
        "transition_variety_score": transition_variety_score(text),
        "grammatical_mistakes": grammatical_mistakes(text),
        "pos_2gram_variety": pos_ngram_variety(text, n=2),
        "pos_3gram_variety": pos_ngram_variety(text, n=3),
        "pos_4gram_variety": pos_ngram_variety(text, n=4),
    }

    return pd.DataFrame([data])[FEATURES]


# ===================================================================
# SHAP helpers (robust across XGBoost / sklearn versions)
# ===================================================================

def _is_xgboost(model) -> bool:
    """Check if the model is an XGBoost estimator."""
    return "xgboost" in (type(model).__module__ + "." + type(model).__name__).lower()


def _get_clean_booster(model, feature_names):
    """
    Extract a raw xgb.Booster from an XGBClassifier, stripped of
    version-specific metadata that causes cross-version crashes.

    The model was trained on Kaggle (Python 3.11, XGBoost ~2.1) and may be
    loaded locally on a different XGBoost version.  The sklearn wrapper's
    predict() crashes with shape mismatches ('31 vs 35'), but the raw tree
    weights are fine.  Round-tripping through XGBoost's native JSON format
    produces a clean Booster that can compute native SHAP values.
    """
    import xgboost as xgb

    booster = model.get_booster()

    # Round-trip through native JSON format to strip stale metadata
    tmp_path = tempfile.mktemp(suffix=".json")
    try:
        booster.save_model(tmp_path)
        clean_booster = xgb.Booster()
        clean_booster.load_model(tmp_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    # Set feature names (needed for SHAP alignment)
    clean_booster.feature_names = feature_names

    # Sanity check: test native SHAP computation (pred_contribs=True)
    test_dm = xgb.DMatrix(
        np.zeros((1, len(feature_names))),
        feature_names=feature_names,
    )
    contribs = clean_booster.predict(test_dm, pred_contribs=True)
    assert contribs.shape == (1, len(feature_names) + 1), \
        f"Unexpected contribs shape: {contribs.shape}"

    print("  XGBoost Booster extracted and cleaned for SHAP compatibility.")
    return clean_booster


def _extract_shap_row(raw_shap, n_features):
    """
    Normalise the return value of explainer.shap_values() into a single
    1-D array of shape (n_features,) for one sample.

    Different SHAP versions / model types return different formats:
      - list of 2 arrays  [class0(n,f), class1(n,f)]  -> take class 1
      - list of 1 array   [values(n,f)]                -> take [0]
      - single ndarray     values(n,f)                  -> row 0
      - single ndarray     values(f,)                   -> use directly
    """
    # Step 1: if it's a list, pick the right element BEFORE np.array()
    if isinstance(raw_shap, list):
        if len(raw_shap) >= 2:
            arr = np.asarray(raw_shap[1])    # class 1 = AI
        else:
            arr = np.asarray(raw_shap[0])    # single-output
    else:
        arr = np.asarray(raw_shap)

    # Step 2: reduce to 1-D
    if arr.ndim == 1:
        return arr
    elif arr.ndim == 2:
        return arr[0]
    else:
        return arr.reshape(-1, n_features)[0]


def _extract_base_value(expected_value):
    """
    Normalise explainer.expected_value into a single float.
    Can be: scalar, 1-element array, or 2-element array (binary classes).
    """
    if isinstance(expected_value, (list, np.ndarray)):
        ev = np.asarray(expected_value).ravel()
        return float(ev[1]) if ev.size >= 2 else float(ev[0])
    return float(expected_value)


def _compute_shap_values(model, sample_features, feature_names):
    """
    Compute SHAP values for a single sample, handling both XGBoost and
    sklearn tree models robustly.

    For XGBoost: uses XGBoost's NATIVE SHAP computation via
    booster.predict(dmatrix, pred_contribs=True). This completely bypasses
    the SHAP library and its problematic predict() calls, computing SHAP
    values directly in XGBoost's C++ code.

    For sklearn (RandomForest, etc.): uses SHAP's TreeExplainer with
    check_additivity=False to tolerate minor numerical mismatches.

    Returns
    -------
    shap_vals_row : np.ndarray, shape (n_features,)
    base_value    : float
    """
    n_features = len(feature_names)

    if _is_xgboost(model):
        # --- XGBoost path: use NATIVE SHAP computation ---
        # This completely bypasses the SHAP library for XGBoost
        import xgboost as xgb

        try:
            clean_booster = _get_clean_booster(model, feature_names)

            # Create DMatrix with proper feature names
            dmatrix = xgb.DMatrix(
                sample_features.values,
                feature_names=feature_names
            )

            # XGBoost's native SHAP: pred_contribs=True
            # Returns shape (n_samples, n_features + 1)
            # Last column is the base value (bias term)
            contribs = clean_booster.predict(dmatrix, pred_contribs=True)

            shap_vals_row = contribs[0, :-1]  # all but last column
            base_value = float(contribs[0, -1])   # last column is bias

            print("  Using XGBoost native SHAP computation (pred_contribs).")
            return shap_vals_row, base_value

        except Exception as e:
            print(f"  Warning: XGBoost native SHAP failed ({e}).")
            print("  Falling back to SHAP library with model_output='raw'.")
            # Last resort fallback
            try:
                explainer = shap.TreeExplainer(model, model_output="raw")
                raw_shap = explainer.shap_values(sample_features, check_additivity=False)
                shap_vals_row = _extract_shap_row(raw_shap, n_features)
                base_value = _extract_base_value(explainer.expected_value)
                return shap_vals_row, base_value
            except Exception as e2:
                raise RuntimeError(
                    f"All XGBoost SHAP methods failed. "
                    f"Native: {e}, SHAP library: {e2}. "
                    f"Consider retraining the model with your local XGBoost version."
                )
    else:
        # --- sklearn path (RandomForest, etc.) ---
        explainer = shap.TreeExplainer(model)
        raw_shap = explainer.shap_values(sample_features, check_additivity=False)

        shap_vals_row = _extract_shap_row(raw_shap, n_features)
        base_value = _extract_base_value(explainer.expected_value)

        return shap_vals_row, base_value


# ===================================================================
# SHAP explanation + visualisation
# ===================================================================

def explain_prediction(model, sample_features: pd.DataFrame,
                       output_dir: str = "./shap_results"):
    """
    Run SHAP on a single sample and generate:
      1. Waterfall plot     - step-by-step feature contributions
      2. Force plot         - compact inline force diagram (saved as HTML)
      3. Decision plot      - cumulative SHAP path from base value to prediction
      4. Bar chart          - top features ranked by |SHAP value|
      5. Feature report     - JSON with full per-feature explanations
      6. Console summary    - printed readable verdict
    """
    os.makedirs(output_dir, exist_ok=True)

    feature_names = list(sample_features.columns)
    feature_values = sample_features.iloc[0].values

    # --- Compute SHAP values (robust across model types & versions) ---
    shap_vals_row, base_value = _compute_shap_values(
        model, sample_features, feature_names
    )

    # Build a SHAP Explanation object for waterfall / force plots
    sample_shap = shap.Explanation(
        values=shap_vals_row,
        base_values=base_value,
        data=feature_values,
        feature_names=feature_names,
    )

    # Prediction from the original model (sklearn API still works fine)
    prob_ai = float(model.predict_proba(sample_features)[0, 1])
    predicted_label = int(model.predict(sample_features)[0])
    label_str = "AI-Generated" if predicted_label == 1 else "Human-Written"

    # -----------------------------------------------------------------
    # 1. Waterfall plot
    # -----------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 8))
    shap.plots.waterfall(sample_shap, max_display=20, show=False)
    plt.title(f"SHAP Waterfall - Predicted: {label_str}  (P(AI) = {prob_ai:.3f})",
              fontsize=13, pad=15)
    plt.tight_layout()
    waterfall_path = os.path.join(output_dir, "shap_waterfall.png")
    plt.savefig(waterfall_path, dpi=200, bbox_inches="tight")
    plt.close("all")

    # -----------------------------------------------------------------
    # 2. Force plot (HTML)
    # -----------------------------------------------------------------
    force_html = shap.plots.force(
        base_value, shap_vals_row, feature_names=feature_names, matplotlib=False
    )
    force_path = os.path.join(output_dir, "shap_force_plot.html")
    shap.save_html(force_path, force_html)

    # -----------------------------------------------------------------
    # 3. Decision plot
    # -----------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 8))
    shap.decision_plot(base_value, shap_vals_row, feature_names=feature_names,
                       highlight=0, show=False)
    plt.title(f"SHAP Decision Plot - Predicted: {label_str}  (P(AI) = {prob_ai:.3f})",
              fontsize=13, pad=15)
    plt.tight_layout()
    decision_path = os.path.join(output_dir, "shap_decision_plot.png")
    plt.savefig(decision_path, dpi=200, bbox_inches="tight")
    plt.close("all")

    # -----------------------------------------------------------------
    # 4. Custom bar chart - top features by |SHAP|
    # -----------------------------------------------------------------
    sorted_idx = np.argsort(np.abs(shap_vals_row))[::-1]
    top_n = min(20, len(sorted_idx))
    top_idx = sorted_idx[:top_n][::-1]  # reverse for horizontal bar

    fig, ax = plt.subplots(figsize=(10, 7))
    colours = ["#e74c3c" if shap_vals_row[i] > 0 else "#2980b9" for i in top_idx]
    bars = ax.barh(
        [feature_names[i] for i in top_idx],
        [shap_vals_row[i] for i in top_idx],
        color=colours, edgecolor="none"
    )

    for bar, i in zip(bars, top_idx):
        val = feature_values[i]
        val_str = f"{val:.4f}" if isinstance(val, float) else str(val)
        x_pos = bar.get_width()
        offset = 0.002 if x_pos >= 0 else -0.002
        ax.text(x_pos + offset, bar.get_y() + bar.get_height() / 2,
                f"  val={val_str}", va="center", fontsize=7, color="#555")

    ax.axvline(0, color="grey", linewidth=0.8)
    red_patch = mpatches.Patch(color="#e74c3c", label="Pushes -> AI-Generated")
    blue_patch = mpatches.Patch(color="#2980b9", label="Pushes -> Human-Written")
    ax.legend(handles=[red_patch, blue_patch], loc="lower right", fontsize=9)
    ax.set_xlabel("SHAP value (impact on model output)", fontsize=11)
    ax.set_title(f"Top Feature Contributions - Predicted: {label_str}  (P(AI) = {prob_ai:.3f})",
                 fontsize=13)
    plt.tight_layout()
    bar_path = os.path.join(output_dir, "shap_bar_chart.png")
    plt.savefig(bar_path, dpi=200, bbox_inches="tight")
    plt.close("all")

    # -----------------------------------------------------------------
    # 5. Summary dashboard (single image combining key info)
    # -----------------------------------------------------------------
    fig = plt.figure(figsize=(16, 10))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.30)

    # Panel A: verdict banner
    ax_banner = fig.add_subplot(gs[0, 0])
    ax_banner.axis("off")
    banner_colour = "#e74c3c" if predicted_label == 1 else "#2980b9"
    ax_banner.add_patch(mpatches.FancyBboxPatch(
        (0.02, 0.15), 0.96, 0.7, boxstyle="round,pad=0.05",
        facecolor=banner_colour, alpha=0.12, edgecolor=banner_colour, linewidth=2
    ))
    ax_banner.text(0.5, 0.72, "PREDICTION", ha="center", va="center",
                   fontsize=14, fontweight="bold", color="#333")
    ax_banner.text(0.5, 0.50, label_str, ha="center", va="center",
                   fontsize=26, fontweight="bold", color=banner_colour)
    ax_banner.text(0.5, 0.30, f"Confidence: P(AI) = {prob_ai:.4f}",
                   ha="center", va="center", fontsize=12, color="#555")
    ax_banner.set_xlim(0, 1)
    ax_banner.set_ylim(0, 1)

    # Panel B: top 10 features mini-bar
    ax_bar = fig.add_subplot(gs[0, 1])
    mini_top = sorted_idx[:10][::-1]
    mini_colours = ["#e74c3c" if shap_vals_row[i] > 0 else "#2980b9" for i in mini_top]
    ax_bar.barh([feature_names[i] for i in mini_top],
                [shap_vals_row[i] for i in mini_top],
                color=mini_colours, edgecolor="none")
    ax_bar.axvline(0, color="grey", linewidth=0.8)
    ax_bar.set_title("Top 10 Feature Contributions", fontsize=12, fontweight="bold")
    ax_bar.set_xlabel("SHAP value", fontsize=9)
    ax_bar.tick_params(axis="y", labelsize=8)

    # Panel C: feature-value table (top 10)
    ax_table = fig.add_subplot(gs[1, :])
    ax_table.axis("off")
    table_data = []
    for rank, i in enumerate(sorted_idx[:10], 1):
        fname = feature_names[i]
        fval = feature_values[i]
        sv = shap_vals_row[i]
        direction = "-> AI" if sv > 0 else "-> Human"
        desc = FEATURE_DESCRIPTIONS.get(fname, "")
        table_data.append([
            str(rank), fname,
            f"{fval:.4f}" if isinstance(fval, float) else str(fval),
            f"{sv:+.5f}", direction, desc
        ])
    col_labels = ["Rank", "Feature", "Value", "SHAP", "Direction", "Description"]
    tbl = ax_table.table(cellText=table_data, colLabels=col_labels,
                         loc="center", cellLoc="left")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.auto_set_column_width(list(range(len(col_labels))))

    for j in range(len(col_labels)):
        tbl[0, j].set_facecolor("#34495e")
        tbl[0, j].set_text_props(color="white", fontweight="bold")

    for row_idx in range(1, len(table_data) + 1):
        direction_cell = tbl[row_idx, 4]
        if "AI" in direction_cell.get_text().get_text():
            direction_cell.set_text_props(color="#e74c3c", fontweight="bold")
        else:
            direction_cell.set_text_props(color="#2980b9", fontweight="bold")

    ax_table.set_title("Top 10 Features Driving the Prediction", fontsize=12,
                       fontweight="bold", pad=15)

    dashboard_path = os.path.join(output_dir, "shap_dashboard.png")
    plt.savefig(dashboard_path, dpi=200, bbox_inches="tight")
    plt.close("all")

    # -----------------------------------------------------------------
    # 6. JSON report
    # -----------------------------------------------------------------
    if hasattr(model, 'get_booster'):
        try:
            importance_dict = dict(zip(
                model.get_booster().feature_names,
                model.feature_importances_.tolist()
            ))
        except Exception:
            importance_dict = dict(zip(feature_names, model.feature_importances_.tolist()))
    elif hasattr(model, 'feature_importances_'):
        importance_dict = dict(zip(feature_names, model.feature_importances_.tolist()))
    else:
        importance_dict = {f: 0.0 for f in feature_names}

    report = {
        "prediction": {
            "label": predicted_label,
            "label_text": label_str,
            "probability_ai": round(prob_ai, 6),
            "probability_human": round(1 - prob_ai, 6),
            "base_value": round(float(base_value), 6),
        },
        "features": {}
    }

    for rank, i in enumerate(sorted_idx, 1):
        fname = feature_names[i]
        fval = feature_values[i]
        sv = shap_vals_row[i]
        report["features"][fname] = {
            "value": round(float(fval), 6),
            "shap_value": round(float(sv), 6),
            "direction": "AI" if sv > 0 else "Human",
            "abs_shap": round(float(abs(sv)), 6),
            "contribution_rank": rank,
            "model_importance": round(importance_dict.get(fname, 0), 6),
            "description": FEATURE_DESCRIPTIONS.get(fname, ""),
        }

    json_path = os.path.join(output_dir, "shap_report.json")
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)

    # -----------------------------------------------------------------
    # 7. Console summary
    # -----------------------------------------------------------------
    print("\n" + "=" * 68)
    print(f"  PREDICTION:  {label_str}")
    print(f"  P(AI) = {prob_ai:.4f}    P(Human) = {1 - prob_ai:.4f}")
    print("=" * 68)
    print(f"\n  Base value (log-odds): {base_value:.4f}")
    print(f"\n  Top features pushing the prediction:\n")
    print(f"  {'Rank':<5} {'Feature':<35} {'Value':>10} {'SHAP':>10} {'Direction':>10}")
    print("  " + "-" * 72)
    for rank, i in enumerate(sorted_idx[:15], 1):
        fname = feature_names[i]
        fval = feature_values[i]
        sv = shap_vals_row[i]
        direction = "-> AI" if sv > 0 else "-> Human"
        fval_str = f"{fval:.4f}" if isinstance(fval, float) else str(fval)
        print(f"  {rank:<5} {fname:<35} {fval_str:>10} {sv:>+10.5f} {direction:>10}")
    print()

    outputs = {
        "waterfall": waterfall_path,
        "force_plot": force_path,
        "decision_plot": decision_path,
        "bar_chart": bar_path,
        "dashboard": dashboard_path,
        "json_report": json_path,
    }

    print("  Generated files:")
    for name, path in outputs.items():
        print(f"    - {name:<15} -> {path}")
    print()

    return report, outputs


# ===================================================================
# Entry-point
# ===================================================================

def main():
    """Run SHAP explanation using the global configuration variables."""

    text = INPUT_TEXT.strip()
    if not text:
        print("ERROR: INPUT_TEXT is empty. Set it before running.", file=sys.stderr)
        sys.exit(1)

    if not os.path.isfile(MODEL_PATH):
        print(f"ERROR: Model file not found at '{MODEL_PATH}'.", file=sys.stderr)
        sys.exit(1)

    # Load model
    print(f"  Loading model from {MODEL_PATH} ...")
    model = joblib.load(MODEL_PATH)

    # Extract features
    print("  Extracting linguistic features (this may take a moment) ...")
    sample_features = get_features_from_text(text)
    print(f"  Extracted {len(FEATURES)} features.")

    # Explain
    report, outputs = explain_prediction(
        model, sample_features,
        output_dir=OUTPUT_DIR,
    )

    print("  Done! Open shap_dashboard.png for a visual overview.\n")


if __name__ == "__main__":
    main()