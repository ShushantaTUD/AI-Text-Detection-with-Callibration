"""
Feature Extraction Script for AI-Generated Text Detection
==========================================================
Extracts linguistic features from text data for AI-generated text detection.
Adapted from: creating-new-features-with-train-split-coling.ipynb

Input:  openai_generations.csv  (columns: prompt, generated_text, model, label)
Output: openai_data_with_features.csv

Usage:
    python extract_features.py

Requirements:
    pip install pandas numpy spacy textstat textblob nltk scikit-learn language_tool_python scipy
    python -m spacy download en_core_web_sm
    python -m textblob.download_corpora
    python -c "import nltk; nltk.download('punkt_tab'); nltk.download('stopwords'); nltk.download('wordnet')"
"""

import os
import sys
import re
import string
import gzip
import math
import warnings
from collections import Counter

import numpy as np
import pandas as pd
from scipy.stats import entropy

import spacy
import textstat
from textblob import TextBlob, Word
from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import language_tool_python
from tqdm import tqdm

warnings.filterwarnings("ignore")

# ============================================================
# Configuration
# ============================================================
INPUT_CSV = "/Users/shushanta/Downloads/XAI-main 6/datasets/new model responses/deepseek_generations_updated.csv"
OUTPUT_CSV = "deepseek_new_data_with_features.csv"
TEXT_COLUMN = "generated_text"  # column containing text to extract features from

# ============================================================
# Initialise NLP tools (loaded once globally)
# ============================================================
print("Loading NLP models...")
nlp = spacy.load("en_core_web_sm")
stop_words = set(stopwords.words("english"))
tool = language_tool_python.LanguageTool("en-US")
print("NLP models loaded.\n")

# ============================================================
# Feature functions (from notebook cells 9-13)
# ============================================================

def vocabSize(sentence):
    doc = nlp(sentence.lower())
    tokens = set([token.text for token in doc if not token.is_punct])
    return len(tokens)

def sentence_complexity(sentence):
    flesch_score = textstat.flesch_reading_ease(sentence)
    fk_grade_level = textstat.flesch_kincaid_grade(sentence)
    gunning_fog = textstat.gunning_fog(sentence)
    smog_index = textstat.smog_index(sentence)
    composite_score = (
        flesch_score * 0.2
        + fk_grade_level * 0.3
        + gunning_fog * 0.3
        + smog_index * 0.2
    )
    return composite_score

def punctuation_count(paragraph):
    return sum(1 for char in paragraph if char in string.punctuation)

def sentence_length_difference(paragraph):
    sentences = re.split(r"[.!?]", paragraph)
    sentences = [s.strip() for s in sentences if s.strip()]
    if not sentences:
        return 0
    sentence_lengths = [len(s.split()) for s in sentences]
    return max(sentence_lengths) - min(sentence_lengths)

def type_token_ratio(text):
    words = text.split()
    if len(words) == 0:
        return 0
    unique_words = set(words)
    return len(unique_words) / len(words)

def count_discourse_markers(text):
    discourse_markers = ["however", "therefore", "although", "nevertheless", "hence"]
    return sum(text.lower().count(marker) for marker in discourse_markers)

def word_entropy(text):
    doc = nlp(text)
    words = [t.lemma_.lower() for t in doc if t.is_alpha]
    if not words:
        return 0
    freqs = list(Counter(words).values())
    return entropy(freqs)

def flesch_reading_ease(text):
    try:
        return textstat.flesch_reading_ease(text)
    except Exception:
        return 0

def gzip_ratio(text):
    if len(text) == 0:
        return 0
    compressed = len(gzip.compress(text.encode("utf-8")))
    return compressed / len(text)

def negation_frequency(text):
    doc = nlp(text)
    negations = [
        t
        for t in doc
        if t.dep_ == "neg" or t.lemma_.lower() in ["not", "no", "never", "none", "n't"]
    ]
    total_words = len([t for t in doc if t.is_alpha])
    return len(negations) / (total_words + 1e-5)

def question_statement_ratio(text):
    doc = nlp(text)
    sentences = list(doc.sents)
    if not sentences:
        return 0
    question_count = sum(1 for s in sentences if s.text.strip().endswith("?"))
    statement_count = sum(1 for s in sentences if s.text.strip().endswith("."))
    return question_count / (statement_count + 1e-5)

def clause_to_sentence_ratio(text):
    doc = nlp(text)
    sentences = list(doc.sents)
    if not sentences:
        return 0
    clause_markers = ("mark", "advcl", "ccomp", "xcomp", "acl", "relcl", "conj")
    clause_count = sum(1 for t in doc if t.dep_ in clause_markers)
    return clause_count / len(sentences)

def modal_verb_frequency(text):
    doc = nlp(text)
    modals = {"can", "could", "may", "might", "shall", "should", "will", "would", "must"}
    modal_count = sum(1 for t in doc if t.lemma_.lower() in modals)
    total_words = len([t for t in doc if t.is_alpha])
    return modal_count / (total_words + 1e-5)

def pronoun_ratio(text):
    doc = nlp(text)
    pronouns = [t for t in doc if t.pos_ == "PRON"]
    total_words = len([t for t in doc if t.is_alpha])
    return len(pronouns) / (total_words + 1e-5)

def pos_diversity(text):
    doc = nlp(text)
    pos_tags = [t.pos_ for t in doc if t.is_alpha]
    if not pos_tags:
        return 0
    counts = Counter(pos_tags)
    return entropy(list(counts.values()))

def hapax_legomena_ratio(text):
    doc = nlp(text)
    words = [t.lemma_.lower() for t in doc if t.is_alpha]
    if not words:
        return 0
    freqs = Counter(words)
    hapax = sum(1 for w, f in freqs.items() if f == 1)
    return hapax / len(freqs)

# --- Features from notebook cell 10 ---

def sentence_length_variation(text):
    sentences = sent_tokenize(text)
    lengths = [len(s.split()) for s in sentences if len(s.split()) > 0]
    if len(lengths) < 2:
        return 0.0
    return np.std(lengths)

def repetition_rate(text):
    words = [w.lower() for w in text.split()]
    bigrams = [(words[i], words[i + 1]) for i in range(len(words) - 1)]
    if len(bigrams) == 0:
        return 0
    counts = Counter(bigrams)
    repeated = sum(1 for bg, c in counts.items() if c > 1)
    return repeated / len(bigrams)

def personal_voice_score(text):
    personal_pronouns = {"i", "me", "my", "mine", "we", "us", "our", "ours"}
    words = [w.lower() for w in text.split()]
    count = sum(1 for w in words if w in personal_pronouns)
    if len(words) == 0:
        return 0
    return count / len(words)

def emotion_variation(text):
    sentences = sent_tokenize(text)
    if len(sentences) < 2:
        return 0
    sentiments = [TextBlob(s).sentiment.polarity for s in sentences]
    diffs = [abs(sentiments[i] - sentiments[i + 1]) for i in range(len(sentiments) - 1)]
    return np.mean(diffs)

def specificity_score(text):
    doc = nlp(text)
    concrete_tags = {"NOUN", "PROPN", "NUM"}
    concrete_count = sum(1 for token in doc if token.pos_ in concrete_tags)
    if len(doc) == 0:
        return 0
    return concrete_count / len(doc)

def imperfection_score(text):
    words = [w for w in re.findall(r"\b\w+\b", text)]
    if len(words) == 0:
        return 0
    misspelled = sum(1 for w in words if Word(w).correct().lower() != w.lower())
    return misspelled / len(words)

figurative_markers = [
    "like", "as if", "as though", "metaphor", "symbolic",
    "resembles", "reminds me of", "figurative",
]

def figurative_language_score(text):
    t = text.lower()
    count = sum(t.count(m) for m in figurative_markers)
    return count

def paragraph_coherence_consistency(text):
    paragraphs = [p.strip() for p in text.split("\n") if len(p.strip()) > 0]
    if len(paragraphs) < 2:
        return 0
    vec = TfidfVectorizer().fit_transform(paragraphs)
    sims = []
    for i in range(len(paragraphs) - 1):
        sim = cosine_similarity(vec[i], vec[i + 1])[0][0]
        sims.append(sim)
    return np.mean(sims)

def predictability_score(text):
    words = [w.lower() for w in text.split()]
    counts = Counter(words)
    total = len(words)
    if total == 0:
        return 0
    probs = [counts[w] / total for w in words]
    surprise = [-math.log(p) for p in probs]
    return np.mean(surprise)

hedge_words = {
    "maybe", "perhaps", "sort of", "kind of", "i guess",
    "probably", "possibly", "apparently", "roughly",
}

def hedge_uncertainty_score(text):
    t = text.lower()
    count = sum(t.count(hw) for hw in hedge_words)
    return count

transitions = [
    "however", "therefore", "meanwhile", "moreover", "furthermore",
    "in contrast", "on the other hand", "overall", "in summary",
]

def transition_variety_score(text):
    t = text.lower()
    count = sum(t.count(word) for word in transitions)
    return count

# --- Features from notebook cell 12 ---

def grammatical_mistakes(sentence):
    mistakes = len(tool.check(sentence))
    return mistakes

# --- Features from notebook cell 13 ---

def pos_tag_ngrams(text, n=2):
    doc = nlp(text)
    tags = [token.pos_ for token in doc if token.is_alpha]
    if len(tags) < n:
        return {}
    ngrams = zip(*[tags[i:] for i in range(n)])
    return Counter(ngrams)

def pos_ngram_variety(text, n=2):
    ngrams = pos_tag_ngrams(text, n)
    return len(ngrams)


# ============================================================
# Master feature extractor (from notebook cell 15)
# ============================================================

def get_features_from_text(text: str) -> pd.Series:
    """Extract all linguistic features from a single text string."""
    features = {}

    # Basic counts
    features["character_count"] = len(text)
    features["word_count"] = len(text.split())
    features["sentence_count"] = len(sent_tokenize(text))
    features["paragraph_count"] = len(text.split("\n"))
    features["stopword_count"] = len(
        [word for word in text.split() if word.lower() in stop_words]
    )
    features["unique_word_count"] = len(set(text.split()))

    # Sentiment
    features["sentiment_polarity"] = TextBlob(text).sentiment.polarity
    features["sentiment_subjectivity"] = TextBlob(text).sentiment.subjectivity

    # Discourse & vocabulary
    features["discourse_marker_count"] = count_discourse_markers(text)
    features["vocab_size"] = vocabSize(text)
    features["sentence_complexity"] = sentence_complexity(text)
    features["punctuation_count"] = punctuation_count(text)
    features["sentence_length_difference"] = sentence_length_difference(text)
    features["type_token_ratio"] = type_token_ratio(text)

    # Information-theoretic
    features["word_entropy"] = word_entropy(text)
    features["flesch_reading_ease"] = flesch_reading_ease(text)
    features["gzip_ratio"] = gzip_ratio(text)

    # Syntactic ratios
    features["negation_freq"] = negation_frequency(text)
    features["question_stmt_ratio"] = question_statement_ratio(text)
    features["clause_sentence_ratio"] = clause_to_sentence_ratio(text)
    features["modal_freq"] = modal_verb_frequency(text)
    features["pronoun_ratio"] = pronoun_ratio(text)
    features["pos_diversity"] = pos_diversity(text)
    features["hapax_ratio"] = hapax_legomena_ratio(text)

    # Stylometric
    features["sentence_length_variation"] = sentence_length_variation(text)
    features["repetition_rate"] = repetition_rate(text)
    features["personal_voice_score"] = personal_voice_score(text)
    features["emotion_variation"] = emotion_variation(text)
    features["specificity_score"] = specificity_score(text)
    features["figurative_language_score"] = figurative_language_score(text)
    features["paragraph_coherence_consistency"] = paragraph_coherence_consistency(text)
    features["predictability_score"] = predictability_score(text)
    features["hedge_uncertainty_score"] = hedge_uncertainty_score(text)
    features["transition_variety_score"] = transition_variety_score(text)

    # Grammar & POS n-grams
    features["grammatical_mistakes"] = grammatical_mistakes(text)
    features["pos_2gram_variety"] = pos_ngram_variety(text, n=2)
    features["pos_3gram_variety"] = pos_ngram_variety(text, n=3)
    features["pos_4gram_variety"] = pos_ngram_variety(text, n=4)

    return pd.Series(features)


# ============================================================
# Main
# ============================================================

def main():
    # --- Load CSV ---
    if not os.path.exists(INPUT_CSV):
        sys.exit(f"Error: '{INPUT_CSV}' not found in {os.getcwd()}")

    print(f"Reading {INPUT_CSV}...")
    df = pd.read_csv(INPUT_CSV)
    print(f"  Loaded {len(df)} rows.  Columns: {list(df.columns)}")

    # breakpoint()
    if TEXT_COLUMN not in df.columns:
        sys.exit(f"Error: Column '{TEXT_COLUMN}' not found. Available: {list(df.columns)}")

    # --- Drop rows with empty text ---
    df = df.dropna(subset=[TEXT_COLUMN]).reset_index(drop=True)
    df[TEXT_COLUMN] = df[TEXT_COLUMN].astype(str)
    print(f"  {len(df)} rows after dropping empty texts.\n")

    # --- Extract features with progress bar ---
    print("Extracting features (this may take a while)...")
    tqdm.pandas(desc="Processing rows")
    new_features = df[TEXT_COLUMN].progress_apply(get_features_from_text)

    # --- Combine and save ---
    df = pd.concat([df, new_features], axis=1)

    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nDone! Saved {len(df)} rows × {len(df.columns)} columns to '{OUTPUT_CSV}'")
    print(f"Feature columns added ({new_features.shape[1]}):")
    for col in new_features.columns:
        print(f"  - {col}")


if __name__ == "__main__":
    main()