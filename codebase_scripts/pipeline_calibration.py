"""
Probability Calibration for the AI-Generated Text Detection Models
==================================================================
Answers: "When a model says it is 90% confident, is it right 90% of the time?"

Uses the same features and model settings as whole_pipeline.py, then:
  1. Splits the training CSV into a fit part (80%) and a calibration part (20%)
  2. Trains each model on the fit part only
  3. Records its predicted probabilities on the test set      -> "Uncalibrated"
  4. Learns two calibration maps on the calibration part:
       Sigmoid  (Platt scaling: logistic regression on the model's log-odds)
       Isotonic (non-parametric, monotonic step function)
  5. Evaluates before vs. after on the untouched test set

The same trained model is used before and after, so every difference in the
results comes from calibration. The test set is never used for fitting.

Note on SVM: SVC(probability=True) already applies Platt scaling internally, so
its "Uncalibrated" row is not a raw score and less improvement is expected.

Usage:
    python pipeline_calibration.py
    python pipeline_calibration.py --train a.csv --test b.csv --output-dir out
"""

import argparse
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score
)
from sklearn.model_selection import train_test_split

from whole_pipeline import AITextDetectionPipeline

TRAIN_PATH = '/Users/shushanta/Downloads/pan_clef_train.csv'
TEST_PATH = '/Users/shushanta/Downloads/pan_clef_test.csv'
OUTPUT_DIR = Path(__file__).resolve().parent / 'panclef_calibration'

CALIBRATION_SIZE = 0.2
RANDOM_STATE = 47
N_BINS = 10
MIN_PLOT_COUNT = 20  # smaller bins are too noisy to plot (still in the CSV and ECE)
N_BOOTSTRAP = 1000
EPS = 1e-6  # keeps log-odds and log loss finite when a probability is 0 or 1

BEFORE = 'Uncalibrated'
STAGES = [BEFORE, 'Sigmoid', 'Isotonic']
COLORS = {BEFORE: '#257de0', 'Sigmoid': '#f47230', 'Isotonic': '#00b894'}
MARKERS = {BEFORE: 'o', 'Sigmoid': 's', 'Isotonic': '^'}


# --------------------------------------------------------------------------
# Calibrators: map P(AI) from a trained model to a calibrated P(AI)
# --------------------------------------------------------------------------
class SigmoidCalibrator:
    """Platt scaling on the log-odds of the model's probability."""

    @staticmethod
    def _log_odds(p):
        p = np.clip(p, EPS, 1 - EPS)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def fit(self, p, y):
        self.model_ = LogisticRegression(C=1e6).fit(self._log_odds(p), y)
        return self

    def predict(self, p):
        return self.model_.predict_proba(self._log_odds(p))[:, 1]


class IsotonicCalibrator:
    """Non-parametric monotonic calibration."""

    def fit(self, p, y):
        self.model_ = IsotonicRegression(
            y_min=0, y_max=1, out_of_bounds='clip').fit(p, y)
        return self

    def predict(self, p):
        return self.model_.predict(p)


CALIBRATORS = {'Sigmoid': SigmoidCalibrator, 'Isotonic': IsotonicCalibrator}


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def confidence_of(p):
    """Confidence = probability assigned to the predicted class (0.5 to 1)."""
    return np.maximum(p, 1 - p)


def bin_ids(p):
    return np.minimum((p * N_BINS).astype(int), N_BINS - 1)


def reliability_table(y, p):
    """Mean predicted P(AI) vs. actual fraction of AI texts, per bin."""
    df = pd.DataFrame({'Bin': bin_ids(p), 'p': p, 'y': y})
    table = df.groupby('Bin').agg(
        Count=('y', 'size'), Mean_Predicted=('p', 'mean'),
        Actual_AI_Fraction=('y', 'mean')).reset_index()
    table.insert(1, 'Bin_Range', [
        f'{b / N_BINS:.1f}-{(b + 1) / N_BINS:.1f}' for b in table['Bin']])
    return table


def ece(y, p):
    """Expected Calibration Error: bin-weighted |predicted - actual|."""
    return np.abs(np.bincount(bin_ids(p), weights=p - y,
                              minlength=N_BINS)).sum() / len(y)


def brier(y, p):
    return np.mean((p - y) ** 2)


def neg_log_loss(y, p):
    p = np.clip(p, EPS, 1 - EPS)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


CALIBRATION_METRICS = {'ECE': ece, 'Brier': brier, 'Log Loss': neg_log_loss}


def evaluate(y, p):
    pred = (p >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    accuracy = accuracy_score(y, pred)
    mean_conf = confidence_of(p).mean()
    return {
        'Accuracy': accuracy,
        'Precision': precision_score(y, pred, zero_division=0),
        'Recall': recall_score(y, pred, zero_division=0),
        'F1 Score': f1_score(y, pred, zero_division=0),
        'FPR': fp / (fp + tn) if fp + tn else 0.0,
        'FNR': fn / (fn + tp) if fn + tp else 0.0,
        'ROC AUC': roc_auc_score(y, p),
        **{name: fn_(y, p) for name, fn_ in CALIBRATION_METRICS.items()},
        'Mean Confidence': mean_conf,
        # > 0: overconfident, < 0: underconfident
        'Confidence Gap': mean_conf - accuracy,
    }


def bootstrap_changes(y, p_before, p_after):
    """95% CI of (after - before), resampling the same test texts for both."""
    rng = np.random.default_rng(RANDOM_STATE)
    samples = rng.integers(0, len(y), size=(N_BOOTSTRAP, len(y)))
    rows = []
    for name, metric in CALIBRATION_METRICS.items():
        diffs = [metric(y[i], p_after[i]) - metric(y[i], p_before[i])
                 for i in samples]
        low, high = np.percentile(diffs, [2.5, 97.5])
        verdict = ('improved' if high < 0 else
                   'worse' if low > 0 else 'no clear change')
        rows.append({'Metric': name,
                     'Before': metric(y, p_before), 'After': metric(y, p_after),
                     'Change': metric(y, p_after) - metric(y, p_before),
                     'CI Low': low, 'CI High': high, 'Verdict': verdict})
    return rows


# --------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------
def fit_and_predict(name, model, X_fit, y_fit, X_cal, X_test):
    model.fit(X_fit, y_fit)
    return (name, model, model.predict_proba(X_cal)[:, 1].astype(float),
            model.predict_proba(X_test)[:, 1].astype(float))


class CalibrationPipeline(AITextDetectionPipeline):
    """Reuses data loading, features and model definitions from whole_pipeline."""

    def train_and_calibrate(self):
        X_fit, X_cal, y_fit, y_cal = train_test_split(
            self.X_train, self.y_train, test_size=CALIBRATION_SIZE,
            stratify=self.y_train, random_state=RANDOM_STATE)
        print(f"\nFit: {len(X_fit)} | Calibration: {len(X_cal)} | "
              f"Test: {len(self.X_test)}")
        print("Training models (the SVM is the slowest)...")

        # SVM is by far the slowest, so start it first and train the rest beside it
        order = sorted(self.models, key=lambda n: n != 'SVM')
        fitted = joblib.Parallel(n_jobs=2)(
            joblib.delayed(fit_and_predict)(
                n, self.models[n], X_fit, y_fit, X_cal, self.X_test)
            for n in order)
        fitted = {name: rest for name, *rest in fitted}

        y_test = self.y_test.to_numpy()
        self.probs = {}
        results, changes, reliability = [], [], []
        for name in list(self.models):
            model, p_cal, p_test = fitted[name]
            self.models[name] = model
            calibrators = {m: cls().fit(p_cal, y_cal.to_numpy())
                           for m, cls in CALIBRATORS.items()}
            self.probs[name] = {BEFORE: p_test, **{
                m: c.predict(p_test) for m, c in calibrators.items()}}

            for stage, p in self.probs[name].items():
                results.append({'Model': name, 'Calibration': stage,
                                **evaluate(y_test, p)})
                table = reliability_table(y_test, p)
                table.insert(0, 'Calibration', stage)
                table.insert(0, 'Model', name)
                reliability.append(table)
                if stage != BEFORE:
                    changes += [{'Model': name, 'Calibration': stage, **row}
                                for row in bootstrap_changes(y_test, p_test, p)]

            joblib.dump({'model': model, 'features': self.FEATURES,
                         'sigmoid': calibrators['Sigmoid'].model_,
                         'isotonic': calibrators['Isotonic'].model_},
                        self.output_dir / f"{name.replace(' ', '_')}_calibrated.joblib")

        self.results_df = pd.DataFrame(results)
        self.changes_df = pd.DataFrame(changes)
        self.reliability_df = pd.concat(reliability, ignore_index=True)
        return self

    def save_tables(self):
        self.results_df.to_csv(
            self.output_dir / 'calibration_results.csv', index=False)
        self.changes_df.to_csv(
            self.output_dir / 'calibration_changes.csv', index=False)
        self.reliability_df.to_csv(
            self.output_dir / 'reliability_bins.csv', index=False)

        # One row per test text, model and stage
        y_test = self.y_test.to_numpy()
        meta = self.test_df[[c for c in ('id', 'genre', 'model')
                             if c in self.test_df]].rename(
                                 columns={'model': 'text_source'})
        frames = []
        for name, stages in self.probs.items():
            for stage, p in stages.items():
                pred = (p >= 0.5).astype(int)
                frames.append(meta.assign(
                    true_label=y_test, classifier=name, calibration=stage,
                    prob_ai=p, predicted_label=pred,
                    confidence=confidence_of(p), correct=pred == y_test))
        pd.concat(frames, ignore_index=True).to_csv(
            self.output_dir / 'prediction_confidence.csv', index=False)
        return self

    def plot(self):
        names = list(self.probs)
        fig, axes = plt.subplots(2, len(names), figsize=(4.2 * len(names), 8),
                                 sharey='row', squeeze=False)
        conf_bins = np.linspace(0.5, 1, 11)
        for col, name in enumerate(names):
            top, bottom = axes[:, col]
            top.plot([0, 1], [0, 1], '--', color='#888888', lw=1,
                     label='Perfect calibration')
            for stage in STAGES:
                t = self.reliability_df.query(
                    'Model == @name and Calibration == @stage '
                    'and Count >= @MIN_PLOT_COUNT')
                top.plot(t['Mean_Predicted'], t['Actual_AI_Fraction'], lw=2,
                         ms=7, marker=MARKERS[stage], color=COLORS[stage],
                         markeredgecolor='white', label=stage)
                bottom.hist(confidence_of(self.probs[name][stage]),
                            bins=conf_bins, histtype='step', lw=2,
                            color=COLORS[stage], label=stage)
            top.set(title=name, xlabel='Mean predicted P(AI)',
                    xlim=(0, 1), ylim=(0, 1))
            bottom.set(xlabel='Confidence in predicted class', xlim=(0.5, 1))
        axes[0, 0].set_ylabel('Actual fraction of AI texts')
        axes[1, 0].set_ylabel('Number of test texts')
        for ax in axes.ravel():
            ax.grid(alpha=0.3)
        fig.suptitle('Reliability (top) and confidence distribution (bottom), '
                     'before and after calibration\n'
                     f'(reliability points with fewer than {MIN_PLOT_COUNT} '
                     'texts are hidden)', fontweight='bold')
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=4, frameon=False)
        fig.tight_layout(rect=(0, 0.05, 1, 0.98))
        fig.savefig(self.output_dir / 'reliability_diagrams.png', dpi=200)
        plt.close(fig)
        return self

    def print_summary(self):
        label_cols = ['Model', 'Calibration']
        quality = ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'FPR', 'FNR',
                   'ROC AUC']
        calib = [*CALIBRATION_METRICS, 'Mean Confidence', 'Confidence Gap']
        for title, table in [
            ('CLASSIFICATION PERFORMANCE (threshold 0.5)',
             self.results_df[label_cols + quality]),
            ('CALIBRATION QUALITY (ECE, Brier, Log Loss: lower is better; '
             'gap > 0 = overconfident)', self.results_df[label_cols + calib]),
            ('CHANGE FROM CALIBRATION (after - before, 95% bootstrap CI)',
             self.changes_df),
        ]:
            print(f"\n{'=' * 80}\n{title}\n{'=' * 80}")
            print(table.to_string(index=False, float_format='{:.4f}'.format))
        print(f"\nAll outputs saved to: {self.output_dir.absolute()}")
        return self


def main():
    parser = argparse.ArgumentParser(
        description='Compare model confidence before and after calibration.')
    parser.add_argument('--train', default=TRAIN_PATH)
    parser.add_argument('--test', default=TEST_PATH)
    parser.add_argument('--output-dir', default=OUTPUT_DIR)
    args = parser.parse_args()

    pipeline = CalibrationPipeline(args.train, args.test, args.output_dir)
    pipeline.load_data()
    pipeline.define_models()
    pipeline.train_and_calibrate().save_tables().plot().print_summary()


if __name__ == '__main__':
    main()
