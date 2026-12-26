"""
Shapiro-Wilk Normality Test on 10-Fold Cross-Validation Results
================================================================
Tests whether per-fold metric scores follow a normal distribution
to decide between parametric vs non-parametric statistical tests.

Decision rule:
  - p > 0.05  →  Cannot reject normality (possibly normal)
  - p <= 0.05 →  Reject normality (non-normal)

If ALL model-metric combinations pass → parametric tests are reasonable.
If ANY fails → use non-parametric tests (Friedman + Nemenyi).
"""

import numpy as np
import pandas as pd
from scipy.stats import shapiro

# ── Per-fold results for each classifier ──────────────────────────────────────

data = {
    "XGBoost": {
        "Accuracy":  [0.9696, 0.9692, 0.9684, 0.9620, 0.9671, 0.9717, 0.9730, 0.9650, 0.9662, 0.9658],
        "Precision": [0.9728, 0.9747, 0.9747, 0.9666, 0.9701, 0.9735, 0.9742, 0.9700, 0.9688, 0.9713],
        "Recall":    [0.9781, 0.9754, 0.9740, 0.9719, 0.9767, 0.9808, 0.9822, 0.9733, 0.9767, 0.9733],
        "F1":        [0.9754, 0.9750, 0.9743, 0.9693, 0.9734, 0.9772, 0.9782, 0.9716, 0.9727, 0.9723],
        "ROC-AUC":   [0.9942, 0.9945, 0.9942, 0.9924, 0.9943, 0.9955, 0.9953, 0.9932, 0.9939, 0.9950],
    },
    "Random Forest": {
        "Accuracy":  [0.9456, 0.9490, 0.9553, 0.9447, 0.9511, 0.9540, 0.9587, 0.9485, 0.9481, 0.9498],
        "Precision": [0.9477, 0.9509, 0.9559, 0.9408, 0.9427, 0.9508, 0.9531, 0.9535, 0.9469, 0.9479],
        "Recall":    [0.9665, 0.9706, 0.9713, 0.9637, 0.9713, 0.9781, 0.9774, 0.9692, 0.9692, 0.9699],
        "F1":        [0.9563, 0.9591, 0.9640, 0.9555, 0.9607, 0.9633, 0.9668, 0.9587, 0.9583, 0.9597],
        "ROC-AUC":   [0.9873, 0.9876, 0.9881, 0.9838, 0.9884, 0.9905, 0.9901, 0.9863, 0.9872, 0.9883],
    },
    "Logistic Regression": {
        "Accuracy":  [0.9401, 0.9418, 0.9502, 0.9363, 0.9439, 0.9477, 0.9464, 0.9435, 0.9384, 0.9422],
        "Precision": [0.9477, 0.9509, 0.9559, 0.9408, 0.9427, 0.9508, 0.9531, 0.9535, 0.9469, 0.9479],
        "Recall":    [0.9555, 0.9548, 0.9637, 0.9569, 0.9678, 0.9651, 0.9603, 0.9548, 0.9534, 0.9589],
        "F1":        [0.9516, 0.9529, 0.9598, 0.9488, 0.9551, 0.9579, 0.9567, 0.9541, 0.9502, 0.9534],
        "ROC-AUC":   [0.9812, 0.9816, 0.9836, 0.9798, 0.9821, 0.9833, 0.9848, 0.9843, 0.9822, 0.9832],
    },
    "SVM": {
        "Accuracy":  [0.9684, 0.9688, 0.9717, 0.9684, 0.9692, 0.9772, 0.9755, 0.9671, 0.9692, 0.9612],
        "Precision": [0.9747, 0.9760, 0.9754, 0.9734, 0.9696, 0.9789, 0.9795, 0.9707, 0.9708, 0.9622],
        "Recall":    [0.9740, 0.9733, 0.9788, 0.9754, 0.9808, 0.9843, 0.9808, 0.9760, 0.9795, 0.9753],
        "F1":        [0.9743, 0.9746, 0.9771, 0.9744, 0.9752, 0.9816, 0.9802, 0.9734, 0.9751, 0.9687],
        "ROC-AUC":   [0.9932, 0.9934, 0.9937, 0.9932, 0.9948, 0.9972, 0.9960, 0.9918, 0.9944, 0.9944],
    },
}

# ── Run Shapiro-Wilk test ─────────────────────────────────────────────────────

ALPHA = 0.05
results = []

for model, metrics in data.items():
    for metric, scores in metrics.items():
        stat, p_value = shapiro(scores)
        normal = p_value > ALPHA
        results.append({
            "Model": model,
            "Metric": metric,
            "W-Statistic": round(stat, 4),
            "p-value": round(p_value, 4),
            "Normal (α=0.05)": "Yes" if normal else "No",
        })

df = pd.DataFrame(results)

# ── Display results ───────────────────────────────────────────────────────────

print("=" * 78)
print("SHAPIRO-WILK NORMALITY TEST RESULTS  (α = 0.05)")
print("=" * 78)
print()

for model in data.keys():
    subset = df[df["Model"] == model]
    print(f"── {model} {'─' * (60 - len(model))}")
    print(subset[["Metric", "W-Statistic", "p-value", "Normal (α=0.05)"]].to_string(index=False))
    print()

# ── Overall verdict ───────────────────────────────────────────────────────────

n_non_normal = (df["Normal (α=0.05)"] == "No").sum()
total_tests = len(df)

print("=" * 78)
print("OVERALL VERDICT")
print("=" * 78)
print(f"  Tests performed : {total_tests}  (4 models × 5 metrics)")
print(f"  Normal (p>0.05) : {total_tests - n_non_normal}")
print(f"  Non-normal      : {n_non_normal}")
print()

if n_non_normal == 0:
    print("  ✓ ALL distributions appear normal.")
    print("    → Parametric tests (repeated-measures ANOVA + paired t-tests) are reasonable.")
else:
    failed = df[df["Normal (α=0.05)"] == "No"][["Model", "Metric", "p-value"]]
    print("  ✗ Some distributions deviate from normality:")
    for _, row in failed.iterrows():
        print(f"      - {row['Model']} / {row['Metric']}  (p = {row['p-value']})")
    print()
    print("  → Non-parametric tests recommended (Friedman + Nemenyi post-hoc).")

print()