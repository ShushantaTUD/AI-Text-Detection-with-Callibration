"""
AIGCTrustDetect @ COLING 2027, Shared Task 1: Multilingual LLM-Generated Text Detection
=======================================================================================
Three-class version of whole_pipeline.py for the competition data.

  Labels: 0 = HWT (human-written), 1 = LGT (LLM-generated), 2 = HLT (LLM-refined)
  Ranking metric: Macro-F1

What it does
  1. Loads train.json (group_id + three texts) and turns each group into 3 rows
  2. Extracts language-independent stylometric features from the raw text
  3. Trains XGBoost, Random Forest, Logistic Regression and SVM on those features,
     a character n-gram model on the raw text, and an XGBoost + n-gram ensemble
  4. Evaluates each model in two ways:
       - Validation: 20% of the groups, same languages as training
       - Unseen language: train without one language, test on it, repeat for each.
         The training file has no Spanish or Russian, but the task covers both.
  5. Saves metrics (including calibration), confusion matrices, feature importance
     and SHAP plots
  6. Retrains the chosen model on all training data and writes prediction.json

Competition rules built into the code
  - The three texts of a group always stay on the same side of a split
  - Test files are only used for prediction. Each text is processed on its own;
    no feature, scaling, threshold or model choice uses test-set statistics
  - No external data
  - feature_statistics.csv reports how often every feature occurs in the official
    training set, as the rules ask for formatting-artifact features

Usage
    python pipeline_aigc_data.py
    python pipeline_aigc_data.py --train train.json --test testp2.json --output-dir out
    python pipeline_aigc_data.py --max-groups 1000      # quick trial run
"""

import argparse
import gzip
import json
import re
import warnings
from collections import Counter
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
import seaborn as sns
import shap
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from metrics.common_metrics import calculate_aurc
from metrics.proper_scoring_rules import compute_proper_scoring_rules

try:
    from metrics.calibration_metrics import compute_calibration_metrics
except ImportError as error:
    compute_calibration_metrics = None
    print(f"WARNING: metrics.calibration_metrics is unavailable ({error}).\n"
          "         Only ECE will be reported as a calibration error.")

warnings.filterwarnings('ignore')
sns.set_style('whitegrid')
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 200

# File paths - UPDATE THESE or use the command-line options
TRAIN_PATH = '/Users/shushanta/Downloads/train.json'
TEST_PATH = '/Users/shushanta/Downloads/testp2.json'
OUTPUT_DIR = Path(__file__).resolve().parent / 'aigc_model'

TEXT_FIELDS = ['human_written_text', 'llm_generated_text', 'llm_refined_text']
LABELS = [0, 1, 2]
LABEL_NAMES = ['Human', 'LLM-generated', 'LLM-refined']
SEED = 47
VALIDATION_SIZE = 0.2
ENSEMBLE_MEMBERS = ('XGBoost', 'Char n-gram')

CALIBRATION_METRICS = [
    'ECE', 'ECE stable-binning', 'MCE', 'RMSCE', 'classwise-ECE', 'SCE', 'ACE',
    'SKCE unbiased-linear', 'top_k_calibration_error', 'overconfidence_error']
# Needs several N x N matrices, so it is computed on a random subset
QUADRATIC_SKCE_ROWS = 3000


# ---------------------------------------------------------------------------
# Language-independent features
# ---------------------------------------------------------------------------
CJK = '\u3400-\u4dbf\u4e00-\u9fff'
# One token per Chinese character, otherwise runs of letters (keeping diacritics)
TOKEN_RE = re.compile(
    rf'[{CJK}]|(?:[^\W\d_{CJK}]|[\u0300-\u036f\u064b-\u065f])+')
SENTENCE_RE = re.compile(r'[.!?。！？؟…]+')

# Counted per 100 characters. Equivalent marks of different scripts are merged.
RATE_PATTERNS = {
    'comma_rate': r'[,，、،]',
    'period_rate': r'[.。]',
    'colon_rate': r'[:：]',
    'semicolon_rate': r'[;；؛]',
    'question_rate': r'[?？؟]',
    'exclamation_rate': r'[!！]',
    'long_dash_rate': r'[–—]',
    'hyphen_rate': r'-',
    'ellipsis_rate': r'…|\.{3}',
    'straight_quote_rate': r'["\']',
    'curly_quote_rate': r'[“”‘’„«»「」]',
    'bracket_rate': r'[()\[\]（）【】]',
    'digit_rate': r'\d',
    'markdown_rate': r'\*\*|__|^#+ | #{2,} |`',
    'bullet_rate': r'[•●▪·]| [-*] ',
    'numbered_item_rate': r'(?:^| )\d{1,2}[.)] ',
    'url_email_rate': r'https?://|www\.|\S@\S',
    'double_space_rate': r' {2,}',
    'space_before_punctuation_rate': r' [,.;:!?،؛؟，。]',
    'missing_space_rate': r'[^\W\d_][,;:!?](?=[A-Za-zÀ-ÿ])',
    'broken_hyphen_rate': r'[^\W\d_]- [^\W\d_]',
}
RATE_REGEX = {name: re.compile(p) for name, p in RATE_PATTERNS.items()}


def entropy(counts):
    p = np.fromiter(counts, float)
    p /= p.sum()
    return float(-(p * np.log2(p)).sum())


def extract_features(text):
    """All features of one text. Uses nothing but the text itself."""
    n_chars = max(len(text), 1)
    words = TOKEN_RE.findall(text.lower())
    n_words = max(len(words), 1)
    word_counts = Counter(words)
    word_lengths = [len(w) for w in words] or [0]
    sentence_lengths = [
        n for n in (len(TOKEN_RE.findall(s)) for s in SENTENCE_RE.split(text)) if n
    ] or [0]
    starts = Counter(m[0] for m in (TOKEN_RE.findall(s.lower())
                                    for s in SENTENCE_RE.split(text)) if m)
    letters = [c for c in text if c.isalpha()]
    raw = text.encode('utf-8')
    stripped = text.strip()
    # Vocabulary richness depends on length, so also measure it on the first 100 words
    head = words[:100]

    features = {
        'character_count': len(text),
        'word_count': len(words),
        'sentence_count': len(sentence_lengths),
        'unique_word_count': len(word_counts),
        'type_token_ratio': len(word_counts) / n_words,
        'type_token_ratio_100': len(set(head)) / max(len(head), 1),
        'hapax_ratio': sum(c == 1 for c in word_counts.values()) / n_words,
        'word_entropy': entropy(word_counts.values()) if words else 0.0,
        'character_entropy': entropy(Counter(text).values()) if text else 0.0,
        'gzip_ratio': len(gzip.compress(raw)) / max(len(raw), 1),
        'word_length_mean': np.mean(word_lengths),
        'word_length_std': np.std(word_lengths),
        'sentence_length_mean': np.mean(sentence_lengths),
        'sentence_length_variation': np.std(sentence_lengths),
        'sentence_length_cv': (np.std(sentence_lengths)
                               / max(np.mean(sentence_lengths), 1e-9)),
        'sentence_length_difference': max(sentence_lengths) - min(sentence_lengths),
        'sentence_start_variety': len(starts) / len(sentence_lengths),
        'uppercase_ratio': sum(c.isupper() for c in letters) / max(len(letters), 1),
        'whitespace_ratio': sum(c.isspace() for c in text) / n_chars,
        'punctuation_variety': len({c for c in text
                                    if not c.isalnum() and not c.isspace()}),
        'starts_with_capital': float(stripped[:1].isupper()),
        'ends_with_punctuation': float(stripped[-1:] in tuple('.!?。！？؟…')),
    }
    for n in (2, 3):
        grams = Counter(zip(*(words[i:] for i in range(n))))
        features[f'repeated_{n}gram_rate'] = (
            sum(c for c in grams.values() if c > 1) / max(sum(grams.values()), 1))
    for name, regex in RATE_REGEX.items():
        features[name] = 100 * len(regex.findall(text)) / n_chars
    return features


def feature_table(texts):
    chunks = [texts[i:i + 500] for i in range(0, len(texts), 500)]
    parts = joblib.Parallel(n_jobs=-2)(
        joblib.delayed(lambda c: [extract_features(t) for t in c])(c) for c in chunks)
    return pd.DataFrame([row for part in parts for row in part]).astype(float)


# ---------------------------------------------------------------------------
# Language tag: used ONLY to report results and to hold out languages, never as
# a model input (it could not help on a language that is missing from training)
# ---------------------------------------------------------------------------
FUNCTION_WORDS = {
    'English': 'the of and to in is that for with was are this',
    'French': 'le les des et est une dans que pour du sur au',
    'German': 'der die und das ist den von mit nicht ein auf eine',
    'Portuguese': 'o os as e que em uma para com do da não',
    'Spanish': 'el los las y que en una por con del para es',
}
FUNCTION_WORDS = {k: set(v.split()) for k, v in FUNCTION_WORDS.items()}
SCRIPTS = {'Chinese': f'[{CJK}]', 'Arabic': '[\u0600-\u06ff]',
           'Russian': '[\u0400-\u04ff]'}


def detect_language(text):
    n_letters = max(sum(c.isalpha() for c in text), 1)
    for language, pattern in SCRIPTS.items():
        if len(re.findall(pattern, text)) / n_letters > 0.3:
            return language
    words = TOKEN_RE.findall(text.lower())
    return max(FUNCTION_WORDS,
               key=lambda k: sum(w in FUNCTION_WORDS[k] for w in words))


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def hash_ngrams(texts):
    """Character 1-3-gram counts. Stateless, so nothing is learned here."""
    vectorizer = HashingVectorizer(
        analyzer='char', ngram_range=(1, 3), n_features=2 ** 20, norm=None,
        alternate_sign=False, lowercase=False, dtype=np.float32)
    chunks = [texts[i:i + 1000] for i in range(0, len(texts), 1000)]
    return sp.vstack(joblib.Parallel(n_jobs=-2)(
        joblib.delayed(vectorizer.transform)(c) for c in chunks)).tocsr()


def make_model(name):
    if name == 'XGBoost':
        return XGBClassifier(
            objective='multi:softprob', eval_metric='mlogloss', n_estimators=400,
            max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
            random_state=SEED, n_jobs=-1)
    if name == 'Random Forest':
        return RandomForestClassifier(
            n_estimators=300, min_samples_leaf=3, random_state=SEED, n_jobs=-1)
    if name == 'Logistic Regression':
        return Pipeline([('scaler', StandardScaler()),
                         ('classifier', LogisticRegression(max_iter=2000))])
    if name == 'SVM':
        return Pipeline([('scaler', StandardScaler()),
                         ('classifier', SVC(kernel='rbf', probability=True,
                                            cache_size=1000, random_state=SEED))])
    if name == 'Char n-gram':
        return Pipeline([('tfidf', TfidfTransformer(sublinear_tf=True)),
                         ('classifier', SGDClassifier(
                             loss='log_loss', alpha=1e-6, max_iter=30, average=True,
                             random_state=SEED, n_jobs=3))])
    raise ValueError(name)


BASE_MODELS = ['XGBoost', 'Random Forest', 'Logistic Regression', 'SVM', 'Char n-gram']


def add_ensemble(probabilities):
    probabilities['Ensemble'] = np.mean(
        [probabilities[m] for m in ENSEMBLE_MEMBERS], axis=0)
    return probabilities


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def macro_f1(y, pred):
    return f1_score(y, pred, labels=LABELS, average='macro', zero_division=0)


def simple_ece(probabilities, y, n_bins=15):
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == y
    bins = np.minimum((confidence * n_bins).astype(int), n_bins - 1)
    return np.abs(np.bincount(bins, confidence - correct, n_bins)).sum() / len(y)


def evaluate(y, probabilities):
    """Rows must be in random order: linear SKCE compares neighbouring rows."""
    probabilities = np.asarray(probabilities, float)
    probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)
    pred = probabilities.argmax(axis=1)
    result = {
        'Macro-F1': macro_f1(y, pred),
        'Accuracy': accuracy_score(y, pred),
        'Macro Precision': precision_score(y, pred, average='macro', zero_division=0),
        'Macro Recall': recall_score(y, pred, average='macro', zero_division=0),
    }
    for name, value in zip(LABEL_NAMES, f1_score(y, pred, labels=LABELS, average=None,
                                                 zero_division=0)):
        result[f'F1 {name}'] = value
    # Human text flagged as LLM (generated or refined), and LLM text passed as human
    result['FPR'] = np.mean(pred[y == 0] != 0)
    result['FNR'] = np.mean(pred[y != 0] == 0)

    if compute_calibration_metrics is None:
        result['ECE'] = simple_ece(probabilities, y)
    else:
        result.update(compute_calibration_metrics(
            probabilities, y, CALIBRATION_METRICS, k=2, n_bins=15))
        subset = np.random.default_rng(SEED).permutation(len(y))[:QUADRATIC_SKCE_ROWS]
        result.update(compute_calibration_metrics(
            probabilities[subset], y[subset], ['SKCE unbiased-quadratic']))
    result.update(compute_proper_scoring_rules(probabilities, y, ['Brier', 'NLL']))
    result['AURC'] = calculate_aurc(y, probabilities)
    return result


def section(title):
    print(f"\n{'=' * 80}\n{title}\n{'=' * 80}", flush=True)


def labelled_heatmap(ax, values, text, columns, rows, fontsize=11):
    # Labels are drawn by hand: some seaborn/matplotlib versions only label row 1
    sns.heatmap(values, cmap='Blues', vmin=0, vmax=1, cbar=False, linewidths=2,
                ax=ax, xticklabels=columns, yticklabels=rows)
    for i, row in enumerate(text):
        for j, label in enumerate(row):
            ax.text(j + 0.5, i + 0.5, label, ha='center', va='center',
                    fontsize=fontsize,
                    color='white' if values[i, j] > 0.5 else 'black')


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
class AIGCDetectionPipeline:

    def __init__(self, train_path, test_path, output_dir, max_groups=None,
                 svm_groups=4000):
        self.train_path, self.test_path = Path(train_path), Path(test_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.max_groups, self.svm_groups = max_groups, svm_groups

    # -- data ---------------------------------------------------------------
    def load_data(self):
        section('LOADING DATA AND EXTRACTING FEATURES')
        with open(self.train_path, encoding='utf-8') as f:
            groups = json.load(f)
        rng = np.random.default_rng(SEED)
        if self.max_groups and self.max_groups < len(groups):
            groups = [groups[i] for i in
                      rng.choice(len(groups), self.max_groups, replace=False)]

        df = pd.DataFrame([
            {'group_id': g['group_id'], 'language': language, 'label': label,
             'text': g[field]}
            for g in groups
            for language in [detect_language(g['human_written_text'])]
            for label, field in enumerate(TEXT_FIELDS)])
        # Shuffled so that texts of one group are not neighbours
        self.df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
        self.y = self.df['label'].to_numpy()
        self.X = feature_table(self.df['text'].tolist())
        self.FEATURES = list(self.X.columns)
        self.ngrams = hash_ngrams(self.df['text'].tolist())

        counts = self.df['language'].value_counts() // 3
        print(f"Groups: {len(groups)} | Texts: {len(self.df)} | "
              f"Features: {len(self.FEATURES)}")
        print("Groups per detected language:\n" + counts.to_string())
        # Ignore languages that only appear through a few detection errors
        self.languages = sorted(counts[counts >= 0.01 * len(groups)].index)
        missing = sorted(({*FUNCTION_WORDS, *SCRIPTS}) - set(self.languages))
        if missing:
            print(f"Task languages missing from training: {', '.join(missing)}")

        self.train_idx, self.val_idx = next(GroupShuffleSplit(
            1, test_size=VALIDATION_SIZE, random_state=SEED
        ).split(self.X, self.y, self.df['group_id']))
        print(f"Train texts: {len(self.train_idx)} | "
              f"Validation texts: {len(self.val_idx)}")
        return self

    def save_feature_statistics(self):
        """How often each feature occurs per class in the official training set."""
        by_label = self.X.groupby(self.y)
        stats = pd.concat(
            [by_label.mean().T.add_prefix('mean_label_'),
             by_label.agg(lambda c: (c > 0).mean()).T.add_prefix('share_nonzero_label_')],
            axis=1)
        stats.rename_axis('feature').to_csv(self.output_dir / 'feature_statistics.csv')
        return self

    # -- training -----------------------------------------------------------
    def _inputs(self, name):
        return self.ngrams if name == 'Char n-gram' else self.X.to_numpy()

    def _fit(self, name, idx):
        if name == 'SVM':  # RBF SVM time grows faster than quadratically
            ids = self.df['group_id'].iloc[idx]
            keep = pd.unique(ids)[:self.svm_groups]
            idx = idx[ids.isin(keep).to_numpy()]
        return make_model(name).fit(self._inputs(name)[idx], self.y[idx])

    def _fit_predict(self, name, train_idx, eval_idx):
        model = self._fit(name, train_idx)
        return model, model.predict_proba(self._inputs(name)[eval_idx])

    def train_models(self):
        section('TRAINING AND VALIDATION (languages seen in training)')
        self.models, self.probs = {}, {}
        for name in BASE_MODELS:
            print(f"Training {name}...", flush=True)
            self.models[name], self.probs[name] = self._fit_predict(
                name, self.train_idx, self.val_idx)
            joblib.dump(self.models[name], self.output_dir /
                        f"{name.replace(' ', '_')}_model.joblib")
        add_ensemble(self.probs)

        y = self.y[self.val_idx]
        self.results_df = pd.DataFrame(
            [{'Model': m, **evaluate(y, p)} for m, p in self.probs.items()])
        languages = self.df['language'].to_numpy()[self.val_idx]
        self.seen_df = pd.DataFrame({
            m: {lang: macro_f1(y[languages == lang], p.argmax(1)[languages == lang])
                for lang in self.languages}
            for m, p in self.probs.items()}).T

        out = self.df.iloc[self.val_idx][['group_id', 'language', 'label']]
        for m, p in self.probs.items():
            out = out.assign(**{f'{m} prediction': p.argmax(1),
                                f'{m} confidence': p.max(1)})
        out.to_csv(self.output_dir / 'validation_predictions.csv', index=False)
        return self

    def evaluate_unseen_languages(self):
        section('UNSEEN-LANGUAGE TEST (train without a language, test on it)')
        languages = self.df['language'].to_numpy()
        rows = {}
        for lang in self.languages:
            print(f"Holding out {lang}...", flush=True)
            train_idx = np.flatnonzero(languages != lang)
            eval_idx = np.flatnonzero(languages == lang)
            probs = add_ensemble({
                name: self._fit_predict(name, train_idx, eval_idx)[1]
                for name in BASE_MODELS})
            rows[lang] = {m: macro_f1(self.y[eval_idx], p.argmax(1))
                          for m, p in probs.items()}
        self.unseen_df = pd.DataFrame(rows)
        self.results_df.insert(2, 'Unseen-language Macro-F1',
                               self.results_df['Model'].map(self.unseen_df.mean(axis=1)))
        return self

    def save_results(self):
        section('RESULTS')
        self.results_df.to_csv(self.output_dir / 'model_results.csv', index=False)
        print(self.results_df.set_index('Model').T.to_string(
            float_format='{:.4f}'.format))
        tables = {'seen': self.seen_df}
        if hasattr(self, 'unseen_df'):
            tables['unseen'] = self.unseen_df
        pd.concat(tables, names=['setting', 'model']).to_csv(
            self.output_dir / 'language_results.csv')

        fig, axes = plt.subplots(1, len(tables), figsize=(8 * len(tables), 4.5),
                                 squeeze=False)
        titles = {'seen': 'Language seen in training',
                  'unseen': 'Language held out of training'}
        for ax, (key, table) in zip(axes[0], tables.items()):
            print(f"\nMacro-F1 by language - {titles[key]}")
            print(table.to_string(float_format='{:.3f}'.format))
            values = table.to_numpy()
            labelled_heatmap(ax, values, [[f'{v:.2f}' for v in row] for row in values],
                             table.columns, table.index)
            ax.set_title(titles[key], fontweight='bold')
            ax.tick_params(axis='y', rotation=0)
        fig.suptitle('Macro-F1 by language (random guessing is about 0.33)')
        fig.tight_layout()
        fig.savefig(self.output_dir / 'language_results.png')
        plt.close(fig)
        return self

    # -- plots --------------------------------------------------------------
    def plot_confusion_matrices(self):
        fig, axes = plt.subplots(2, 3, figsize=(17, 11))
        for ax, (name, p) in zip(axes.ravel(), self.probs.items()):
            cm = confusion_matrix(self.y[self.val_idx], p.argmax(1), labels=LABELS)
            share = cm / cm.sum(axis=1, keepdims=True)
            text = [[f'{n}\n({s:.1%})' for n, s in zip(*r)] for r in zip(cm, share)]
            labelled_heatmap(ax, share, text, LABEL_NAMES, LABEL_NAMES, fontsize=13)
            ax.set(title=name, xlabel='Predicted', ylabel='True')
        fig.suptitle('Confusion matrices on validation groups (% of each true class)',
                     fontweight='bold')
        fig.tight_layout()
        fig.savefig(self.output_dir / 'confusion_matrices.png')
        plt.close(fig)
        return self

    def plot_xgboost_importance(self):
        importance = pd.Series(self.models['XGBoost'].feature_importances_,
                               index=self.FEATURES).sort_values(ascending=False)
        importance.rename_axis('Feature').rename('Importance').to_csv(
            self.output_dir / 'xgboost_feature_importance.csv')
        fig, ax = plt.subplots(figsize=(9, 9))
        importance.head(30)[::-1].plot.barh(ax=ax, color='steelblue')
        ax.set(title='XGBoost feature importance (top 30)', xlabel='Importance (gain)',
               ylabel='')
        fig.tight_layout()
        fig.savefig(self.output_dir / 'xgboost_feature_importance.png')
        plt.close(fig)
        return self

    def shap_analysis(self, n_samples=1000, sample_indices=(0, 1, 2)):
        """SHAP values of XGBoost for each class, on validation texts."""
        section('SHAP ANALYSIS (XGBoost)')
        viz_dir = self.output_dir / 'shap_visualizations'
        viz_dir.mkdir(exist_ok=True)
        idx = self.val_idx[:n_samples]
        X = self.X.iloc[idx]
        # XGBoost's built-in exact TreeSHAP; shape: texts x classes x (features + bias)
        contributions = self.models['XGBoost'].get_booster().predict(
            xgb.DMatrix(X.to_numpy()), pred_contribs=True)
        values, base = contributions[:, :, :-1], contributions[:, :, -1]

        mean_abs = pd.DataFrame(np.abs(values).mean(axis=0).T, index=self.FEATURES,
                                columns=LABEL_NAMES)
        order = mean_abs.sum(axis=1).sort_values(ascending=False).index
        mean_abs.loc[order].rename_axis('Feature').to_csv(viz_dir / 'shap_importance.csv')
        ax = mean_abs.loc[order[:20][::-1]].plot.barh(
            stacked=True, figsize=(10, 9), color=['#257de0', '#f47230', '#00b894'],
            edgecolor='white')
        ax.set(title='Global feature importance by class', ylabel='',
               xlabel='Mean |SHAP value| (log-odds)')
        plt.tight_layout()
        plt.savefig(viz_dir / '01_global_importance.png')
        plt.close()

        for k, name in enumerate(LABEL_NAMES):
            plt.figure()
            shap.summary_plot(values[:, k], X, show=False, max_display=20,
                              plot_size=(10, 9))
            plt.title(f'What pushes a text towards "{name}"')
            plt.tight_layout()
            plt.savefig(viz_dir / f'02_beeswarm_label_{k}.png')
            plt.close()

        for i in sample_indices:
            if i >= len(idx):
                continue
            p = self.probs['XGBoost'][i]
            k = int(p.argmax())
            plt.figure()
            shap.plots.waterfall(shap.Explanation(
                values=values[i, k], base_values=base[i, k], data=X.iloc[i].to_numpy(),
                feature_names=self.FEATURES), show=False, max_display=15)
            plt.title(f"{self.df['group_id'].iloc[idx[i]]}: true "
                      f"{LABEL_NAMES[self.y[idx[i]]]}, predicted {LABEL_NAMES[k]} "
                      f"({p[k]:.0%})")
            plt.savefig(viz_dir / f'sample_{i}_waterfall.png', bbox_inches='tight')
            plt.close()
        print(f"Saved to: {viz_dir}")
        return self

    # -- submission ---------------------------------------------------------
    def choose_model(self):
        """Best average of seen- and unseen-language Macro-F1 (training data only)."""
        columns = [c for c in ('Macro-F1', 'Unseen-language Macro-F1')
                   if c in self.results_df]
        return self.results_df.set_index('Model')[columns].mean(axis=1).idxmax()

    def write_submission(self, name='auto'):
        section('SUBMISSION')
        if name == 'auto':
            name = self.choose_model()
        print(f"Model: {name}, retrained on all training groups")
        with open(self.test_path, encoding='utf-8') as f:
            test = json.load(f)
        texts = [r['text'] for r in test]
        everything = np.arange(len(self.y))
        probs = []
        for member in ENSEMBLE_MEMBERS if name == 'Ensemble' else (name,):
            model = self._fit(member, everything)
            joblib.dump(model, self.output_dir /
                        f"final_{member.replace(' ', '_')}_model.joblib")
            X = (hash_ngrams(texts) if member == 'Char n-gram'
                 else feature_table(texts)[self.FEATURES].to_numpy())
            probs.append(model.predict_proba(X))
        probs = np.mean(probs, axis=0)
        labels = probs.argmax(axis=1)

        path = self.output_dir / 'prediction.json'
        path.write_text(json.dumps(
            [{'id': r['id'], 'label': int(k)} for r, k in zip(test, labels)],
            indent=1), encoding='utf-8')
        pd.DataFrame({'id': [r['id'] for r in test], 'label': labels,
                      'confidence': probs.max(axis=1),
                      **{f'prob_{k}': probs[:, k] for k in LABELS}}).to_csv(
            self.output_dir / 'test_confidence.csv', index=False)
        print(f"{len(test)} predictions saved to: {path}")
        return self


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    parser.add_argument('--train', default=TRAIN_PATH)
    parser.add_argument('--test', default=TEST_PATH)
    parser.add_argument('--output-dir', default=OUTPUT_DIR)
    parser.add_argument('--max-groups', type=int, help='use a random subset of groups')
    parser.add_argument('--svm-groups', type=int, default=4000,
                        help='training groups for the SVM, which scales badly')
    parser.add_argument('--skip-unseen-language', action='store_true',
                        help='skip the slower leave-one-language-out evaluation')
    parser.add_argument('--submit-model', default='auto',
                        choices=['auto', *BASE_MODELS, 'Ensemble'])
    args = parser.parse_args()

    pipeline = AIGCDetectionPipeline(args.train, args.test, args.output_dir,
                                     args.max_groups, args.svm_groups)
    pipeline.load_data().save_feature_statistics().train_models()
    if not args.skip_unseen_language:
        pipeline.evaluate_unseen_languages()
    pipeline.save_results().plot_confusion_matrices().plot_xgboost_importance()
    pipeline.shap_analysis().write_submission(args.submit_model)


if __name__ == '__main__':
    main()
