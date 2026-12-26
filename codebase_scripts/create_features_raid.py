"""
Create notebook-style linguistic features for the RAID dataset.

The RAID text column is named "generation". This script keeps the original
RAID metadata, adds a "text" alias for compatibility with the local pipelines,
derives the binary label as 0=human and 1=AI from the RAID "model" column, and
writes raid_data_with_features.csv by default.

Examples:
    python codebase_scripts/create_features_raid.py
    python codebase_scripts/create_features_raid.py --max-rows 20000
    python codebase_scripts/create_features_raid.py --input-csv train.csv --max-rows 0
    python codebase_scripts/create_features_raid.py --skip-grammar
"""

from __future__ import annotations

import argparse
import gzip
import math
import re
import string
import sys
import warnings
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy.stats import entropy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from textblob import TextBlob

warnings.filterwarnings("ignore")


ALL_FEATURES = [
    "character_count",
    "word_count",
    "sentence_count",
    "paragraph_count",
    "stopword_count",
    "unique_word_count",
    "sentiment_polarity",
    "sentiment_subjectivity",
    "discourse_marker_count",
    "vocab_size",
    "sentence_complexity",
    "punctuation_count",
    "sentence_length_difference",
    "type_token_ratio",
    "word_entropy",
    "flesch_reading_ease",
    "gzip_ratio",
    "negation_freq",
    "question_stmt_ratio",
    "clause_sentence_ratio",
    "modal_freq",
    "pronoun_ratio",
    "pos_diversity",
    "hapax_ratio",
    "sentence_length_variation",
    "repetition_rate",
    "personal_voice_score",
    "emotion_variation",
    "specificity_score",
    "figurative_language_score",
    "paragraph_coherence_consistency",
    "predictability_score",
    "hedge_uncertainty_score",
    "transition_variety_score",
    "grammatical_mistakes",
    "pos_2gram_variety",
    "pos_3gram_variety",
    "pos_4gram_variety",
]

TRAINING_FEATURES = [
    "character_count",
    "word_count",
    "paragraph_count",
    "stopword_count",
    "unique_word_count",
    "sentiment_subjectivity",
    "discourse_marker_count",
    "sentence_complexity",
    "punctuation_count",
    "sentence_length_difference",
    "type_token_ratio",
    "word_entropy",
    "flesch_reading_ease",
    "gzip_ratio",
    "question_stmt_ratio",
    "clause_sentence_ratio",
    "modal_freq",
    "pronoun_ratio",
    "pos_diversity",
    "hapax_ratio",
    "sentence_length_variation",
    "repetition_rate",
    "specificity_score",
    "figurative_language_score",
    "paragraph_coherence_consistency",
    "transition_variety_score",
    "grammatical_mistakes",
    "pos_2gram_variety",
    "pos_3gram_variety",
    "pos_4gram_variety",
]

FALLBACK_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "he",
    "in",
    "is",
    "it",
    "its",
    "of",
    "on",
    "that",
    "the",
    "to",
    "was",
    "were",
    "will",
    "with",
}

FIGURATIVE_MARKERS = [
    "like",
    "as if",
    "as though",
    "metaphor",
    "symbolic",
    "resembles",
    "reminds me of",
    "figurative",
]

HEDGE_WORDS = {
    "maybe",
    "perhaps",
    "sort of",
    "kind of",
    "i guess",
    "probably",
    "possibly",
    "apparently",
    "roughly",
}

TRANSITIONS = [
    "however",
    "therefore",
    "meanwhile",
    "moreover",
    "furthermore",
    "in contrast",
    "on the other hand",
    "overall",
    "in summary",
]

DISCOURSE_MARKERS = ["however", "therefore", "although", "nevertheless", "hence"]


def parse_max_rows(value: str | None) -> int | None:
    if value is None:
        return 10_000
    value = str(value).strip().lower()
    if value in {"0", "all", "full", "none"}:
        return None
    parsed = int(value)
    if parsed < 1:
        return None
    return parsed


def import_feature_dependencies(skip_grammar: bool) -> dict[str, Any]:
    try:
        import spacy
        import textstat
        import nltk
        from nltk.corpus import stopwords
        from nltk.data import find as nltk_find
        from nltk.tokenize import sent_tokenize
    except ImportError as exc:
        raise SystemExit(
            "Missing feature extraction dependency. Install the project "
            "requirements before running this script."
        ) from exc

    for resource, download_name in [
        ("corpora/stopwords", "stopwords"),
        ("tokenizers/punkt", "punkt"),
    ]:
        try:
            nltk_find(resource)
        except LookupError:
            nltk.download(download_name, quiet=True)

    try:
        stop_words = set(stopwords.words("english"))
    except LookupError:
        stop_words = FALLBACK_STOPWORDS

    try:
        nlp = spacy.load("en_core_web_sm")
    except OSError as exc:
        raise SystemExit(
            "spaCy model 'en_core_web_sm' is not installed. Run: "
            "python -m spacy download en_core_web_sm"
        ) from exc

    grammar_tool = None
    if not skip_grammar:
        try:
            import language_tool_python

            grammar_tool = language_tool_python.LanguageTool("en-US")
        except Exception as exc:
            raise SystemExit(
                "Could not start language_tool_python. Re-run with "
                "--skip-grammar to set grammatical_mistakes to 0, or install "
                "Java/language_tool_python correctly."
            ) from exc

    return {
        "nlp": nlp,
        "textstat": textstat,
        "sent_tokenize": sent_tokenize,
        "stop_words": stop_words,
        "grammar_tool": grammar_tool,
    }


def safe_sent_tokenize(text: str, sent_tokenize: Any) -> list[str]:
    try:
        return sent_tokenize(text)
    except LookupError:
        return [s for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def sentence_complexity(text: str, textstat: Any) -> float:
    try:
        flesch_score = textstat.flesch_reading_ease(text)
        fk_grade_level = textstat.flesch_kincaid_grade(text)
        gunning_fog = textstat.gunning_fog(text)
        smog_index = textstat.smog_index(text)
        return (
            flesch_score * 0.2
            + fk_grade_level * 0.3
            + gunning_fog * 0.3
            + smog_index * 0.2
        )
    except Exception:
        return 0.0


def paragraph_coherence_consistency(text: str) -> float:
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    if len(paragraphs) < 2:
        return 0.0
    try:
        vec = TfidfVectorizer().fit_transform(paragraphs)
        sims = [
            cosine_similarity(vec[i], vec[i + 1])[0][0]
            for i in range(len(paragraphs) - 1)
        ]
        return float(np.mean(sims)) if sims else 0.0
    except ValueError:
        return 0.0


def extract_features_from_text(text: str, resources: dict[str, Any]) -> pd.Series:
    text = "" if pd.isna(text) else str(text)
    nlp = resources["nlp"]
    textstat = resources["textstat"]
    sent_tokenize = resources["sent_tokenize"]
    stop_words = resources["stop_words"]
    grammar_tool = resources["grammar_tool"]

    doc = nlp(text)
    lower_text = text.lower()
    raw_words = text.split()
    lower_words = [w.lower() for w in raw_words]
    alpha_tokens = [token for token in doc if token.is_alpha]
    alpha_lemmas = [token.lemma_.lower() for token in alpha_tokens]
    sent_texts = safe_sent_tokenize(text, sent_tokenize)
    sentence_lengths = [len(sentence.split()) for sentence in sent_texts if sentence.split()]

    pos_tags = [token.pos_ for token in alpha_tokens]
    pos_counts = Counter(pos_tags)
    lemma_counts = Counter(alpha_lemmas)
    bigrams = list(zip(lower_words, lower_words[1:]))
    bigram_counts = Counter(bigrams)
    word_counts = Counter(lower_words)
    total_words = len(raw_words)
    total_alpha = len(alpha_tokens)

    grammar_errors = 0
    if grammar_tool is not None:
        grammar_errors = len(grammar_tool.check(text))

    question_count = sum(1 for sentence in doc.sents if sentence.text.strip().endswith("?"))
    statement_count = sum(1 for sentence in doc.sents if sentence.text.strip().endswith("."))
    doc_sentences = list(doc.sents)
    clause_markers = {"mark", "advcl", "ccomp", "xcomp", "acl", "relcl", "conj"}
    clause_count = sum(1 for token in doc if token.dep_ in clause_markers)
    modals = {"can", "could", "may", "might", "shall", "should", "will", "would", "must"}
    concrete_tags = {"NOUN", "PROPN", "NUM"}

    if lower_words:
        probs = [word_counts[word] / total_words for word in lower_words]
        predictability = float(np.mean([-math.log(prob) for prob in probs]))
    else:
        predictability = 0.0

    pos_ngram_features = {}
    for n in (2, 3, 4):
        if len(pos_tags) < n:
            pos_ngram_features[f"pos_{n}gram_variety"] = 0
        else:
            pos_ngram_features[f"pos_{n}gram_variety"] = len(
                Counter(zip(*[pos_tags[i:] for i in range(n)]))
            )

    data = {
        "character_count": len(text),
        "word_count": total_words,
        "sentence_count": len(sent_texts),
        "paragraph_count": len(text.split("\n")),
        "stopword_count": sum(1 for word in lower_words if word in stop_words),
        "unique_word_count": len(set(raw_words)),
        "sentiment_polarity": TextBlob(text).sentiment.polarity,
        "sentiment_subjectivity": TextBlob(text).sentiment.subjectivity,
        "discourse_marker_count": sum(lower_text.count(marker) for marker in DISCOURSE_MARKERS),
        "vocab_size": len({token.text for token in doc if not token.is_punct}),
        "sentence_complexity": sentence_complexity(text, textstat),
        "punctuation_count": sum(1 for char in text if char in string.punctuation),
        "sentence_length_difference": (
            max(sentence_lengths) - min(sentence_lengths) if sentence_lengths else 0
        ),
        "type_token_ratio": len(set(raw_words)) / total_words if total_words else 0.0,
        "word_entropy": float(entropy(list(lemma_counts.values()))) if lemma_counts else 0.0,
        "flesch_reading_ease": textstat.flesch_reading_ease(text) if text else 0.0,
        "gzip_ratio": len(gzip.compress(text.encode("utf-8"))) / len(text) if text else 0.0,
        "negation_freq": (
            sum(
                1
                for token in doc
                if token.dep_ == "neg"
                or token.lemma_.lower() in {"not", "no", "never", "none", "n't"}
            )
            / (total_alpha + 1e-5)
        ),
        "question_stmt_ratio": question_count / (statement_count + 1e-5),
        "clause_sentence_ratio": clause_count / len(doc_sentences) if doc_sentences else 0.0,
        "modal_freq": (
            sum(1 for token in doc if token.lemma_.lower() in modals) / (total_alpha + 1e-5)
        ),
        "pronoun_ratio": (
            sum(1 for token in doc if token.pos_ == "PRON") / (total_alpha + 1e-5)
        ),
        "pos_diversity": float(entropy(list(pos_counts.values()))) if pos_counts else 0.0,
        "hapax_ratio": (
            sum(1 for count in lemma_counts.values() if count == 1) / len(lemma_counts)
            if lemma_counts
            else 0.0
        ),
        "sentence_length_variation": (
            float(np.std(sentence_lengths)) if len(sentence_lengths) >= 2 else 0.0
        ),
        "repetition_rate": (
            sum(1 for count in bigram_counts.values() if count > 1) / len(bigrams)
            if bigrams
            else 0.0
        ),
        "personal_voice_score": (
            sum(
                1
                for word in lower_words
                if word in {"i", "me", "my", "mine", "we", "us", "our", "ours"}
            )
            / total_words
            if total_words
            else 0.0
        ),
        "emotion_variation": emotion_variation(sent_texts),
        "specificity_score": (
            sum(1 for token in doc if token.pos_ in concrete_tags) / len(doc) if len(doc) else 0.0
        ),
        "figurative_language_score": sum(lower_text.count(marker) for marker in FIGURATIVE_MARKERS),
        "paragraph_coherence_consistency": paragraph_coherence_consistency(text),
        "predictability_score": predictability,
        "hedge_uncertainty_score": sum(lower_text.count(word) for word in HEDGE_WORDS),
        "transition_variety_score": sum(lower_text.count(word) for word in TRANSITIONS),
        "grammatical_mistakes": grammar_errors,
        **pos_ngram_features,
    }

    return pd.Series(data, index=ALL_FEATURES)


def emotion_variation(sentences: list[str]) -> float:
    if len(sentences) < 2:
        return 0.0
    sentiments = [TextBlob(sentence).sentiment.polarity for sentence in sentences]
    diffs = [abs(sentiments[i] - sentiments[i + 1]) for i in range(len(sentiments) - 1)]
    return float(np.mean(diffs)) if diffs else 0.0


def derive_label_from_model(df: pd.DataFrame) -> pd.DataFrame:
    if "model" not in df.columns:
        return df
    df = df.copy()
    derived = (df["model"].astype(str).str.lower() != "human").astype(int)
    if "label" in df.columns:
        df["original_label"] = df["label"]
    df["label"] = derived
    return df


def normalize_text_column(df: pd.DataFrame, text_column: str | None) -> tuple[pd.DataFrame, str]:
    candidates = [text_column, "generation", "text", "generated_text", "content", "document"]
    actual = next((column for column in candidates if column and column in df.columns), None)
    if actual is None:
        raise SystemExit(
            "Could not find a text column. Pass --text-column explicitly. "
            f"Available columns: {list(df.columns)}"
        )

    df = df.dropna(subset=[actual]).copy()
    df[actual] = df[actual].astype(str)
    if "text" not in df.columns:
        df["text"] = df[actual]
    return df.reset_index(drop=True), actual


def iter_huggingface_rows(args: argparse.Namespace) -> Iterable[dict[str, Any]]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit(
            "The Hugging Face 'datasets' package is required to download RAID "
            "directly. Install it with: pip install datasets"
        ) from exc

    ds = load_dataset("liamdugan/raid", split=args.split, streaming=True)
    if args.shuffle:
        ds = ds.shuffle(buffer_size=args.shuffle_buffer, seed=args.random_state)
    return iter(ds)


def load_from_huggingface(args: argparse.Namespace) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    max_rows = args.max_rows
    target_per_class = max_rows // 2 if args.balance and max_rows else None
    counts = {0: 0, 1: 0}

    for row in iter_huggingface_rows(args):
        model = str(row.get("model", "")).lower()
        label = 0 if model == "human" else 1
        if target_per_class is not None:
            if counts[label] >= target_per_class:
                continue
            counts[label] += 1
        rows.append(row)
        if max_rows and len(rows) >= max_rows:
            if target_per_class is None or min(counts.values()) >= target_per_class:
                break

    if not rows:
        raise SystemExit("No RAID rows were loaded.")
    return pd.DataFrame(rows)


def load_local_csv(args: argparse.Namespace) -> pd.DataFrame:
    input_path = Path(args.input_csv)
    if not input_path.exists():
        raise SystemExit(f"Input CSV not found: {input_path}")

    if not args.balance or args.max_rows is None:
        return pd.read_csv(input_path, nrows=args.max_rows)

    target_per_class = args.max_rows // 2
    pieces = []
    counts = {0: 0, 1: 0}
    for chunk in pd.read_csv(input_path, chunksize=args.chunk_size):
        chunk = derive_label_from_model(chunk)
        for label in (0, 1):
            need = target_per_class - counts[label]
            if need <= 0:
                continue
            selected = chunk[chunk["label"] == label].head(need)
            if not selected.empty:
                pieces.append(selected)
                counts[label] += len(selected)
        if min(counts.values()) >= target_per_class:
            break
    if not pieces:
        raise SystemExit("No rows were selected from the local CSV.")
    return pd.concat(pieces, ignore_index=True)


def load_raid_dataframe(args: argparse.Namespace) -> pd.DataFrame:
    if args.input_csv:
        print(f"Reading local CSV: {args.input_csv}")
        df = load_local_csv(args)
    else:
        print(f"Streaming RAID split '{args.split}' from Hugging Face.")
        df = load_from_huggingface(args)

    df = derive_label_from_model(df)
    df, text_column = normalize_text_column(df, args.text_column)
    if args.max_rows:
        df = df.head(args.max_rows).reset_index(drop=True)

    print(f"Loaded {len(df)} rows.")
    print(f"Using text column: {text_column}")
    if "label" in df.columns:
        print("Label distribution:")
        print(df["label"].value_counts().sort_index().to_string())
    return df


def extract_feature_frame(
    df: pd.DataFrame,
    text_column: str,
    resources: dict[str, Any],
    progress_every: int,
) -> pd.DataFrame:
    rows = []
    total = len(df)
    for idx, text in enumerate(df[text_column], start=1):
        rows.append(extract_features_from_text(text, resources))
        if progress_every and (idx == 1 or idx % progress_every == 0 or idx == total):
            print(f"Processed {idx}/{total} rows")
    return pd.DataFrame(rows, columns=ALL_FEATURES)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", default=None, help="Optional local RAID CSV path.")
    parser.add_argument("--output-csv", default="raid_data_with_features.csv")
    parser.add_argument("--split", default="train", choices=["train", "test", "extra"])
    parser.add_argument("--text-column", default=None)
    parser.add_argument(
        "--max-rows",
        type=parse_max_rows,
        default=10_000,
        help="Rows to process. Use 0, all, full, or none for the full input.",
    )
    parser.add_argument("--balance", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--shuffle", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--shuffle-buffer", type=int, default=50_000)
    parser.add_argument("--random-state", type=int, default=47)
    parser.add_argument("--chunk-size", type=int, default=50_000)
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument(
        "--skip-grammar",
        action="store_true",
        help="Set grammatical_mistakes to 0 instead of using LanguageTool.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    output_path = Path(args.output_csv)

    if args.max_rows is None:
        print(
            "Processing the full RAID input. This can take a very long time "
            "because spaCy and LanguageTool features are expensive."
        )
    else:
        print(f"Processing up to {args.max_rows} rows.")

    df = load_raid_dataframe(args)
    text_column = args.text_column or ("generation" if "generation" in df.columns else "text")

    print("Loading feature extraction dependencies.")
    resources = import_feature_dependencies(skip_grammar=args.skip_grammar)

    print("Extracting notebook feature set.")
    feature_df = extract_feature_frame(df, text_column, resources, args.progress_every)

    duplicate_features = [column for column in ALL_FEATURES if column in df.columns]
    if duplicate_features:
        df = df.drop(columns=duplicate_features)

    output_df = pd.concat([df.reset_index(drop=True), feature_df], axis=1)
    output_df = output_df.replace([np.inf, -np.inf], np.nan)
    output_df[ALL_FEATURES] = output_df[ALL_FEATURES].fillna(0)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(output_path, index=False)

    missing_training_features = [f for f in TRAINING_FEATURES if f not in output_df.columns]
    if missing_training_features:
        raise SystemExit(f"Missing training features: {missing_training_features}")

    print(f"Saved {len(output_df)} rows x {len(output_df.columns)} columns to {output_path}")
    print(f"Feature columns added: {len(ALL_FEATURES)}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("Interrupted by user.")
