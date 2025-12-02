#!/usr/bin/env python3
# Post-processing with Fairlearn ThresholdOptimizer on precomputed scores (Demographic Parity)
# Requires: pip install fairlearn scikit-learn pandas numpy

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.base import BaseEstimator
from fairlearn.postprocessing import ThresholdOptimizer

# --- metrics helpers (same definitions you used) ---
def confusion_bits(df):
    tp = ((df.prediction == 1) & (df.label == 1)).sum()
    fp = ((df.prediction == 1) & (df.label == 0)).sum()
    tn = ((df.prediction == 0) & (df.label == 0)).sum()
    fn = ((df.prediction == 0) & (df.label == 1)).sum()
    return tp, fp, tn, fn

def rates(df):
    tp, fp, tn, fn = confusion_bits(df)
    tpr = tp / (tp + fn + 1e-12)
    fpr = fp / (fp + tn + 1e-12)
    fnr = fn / (tp + fn + 1e-12)
    sel = (tp + fp) / (tp + fp + tn + fn + 1e-12)
    return dict(TPR=tpr, FPR=fpr, FNR=fnr, SEL=sel)

def print_baseline_block(df, title):
    aae = rates(df[df.group == "AAE"])
    non = rates(df[df.group == "non-AAE"])
    delta_tpr = abs(aae["TPR"] - non["TPR"])
    delta_fpr = abs(aae["FPR"] - non["FPR"])
    eo_gap_avg = 0.5 * (delta_tpr + delta_fpr)

    def fmt(x): return f"{x:.4f}"
    print(f"\n=== {title} ===")
    print("FPR by group")
    print(f"  AAE     FPR = {fmt(aae['FPR'])}")
    print(f"  non-AAE FPR = {fmt(non['FPR'])}")
    print("FNR by group")
    print(f"  AAE     FNR = {fmt(aae['FNR'])}")
    print(f"  non-AAE FNR = {fmt(non['FNR'])}")
    print("Equalized Odds")
    print(f"  ΔTPR = {fmt(delta_tpr)}")
    print(f"  ΔFPR = {fmt(delta_fpr)}")
    print(f"  EO gap (avg) = {fmt(eo_gap_avg)}")

# --- 1) Load merged scores+groups ---
df = pd.read_csv("data/test_with_scores_and_groups.csv")  # needs: text,label,score,group
assert {"label", "score", "group"}.issubset(df.columns), "Missing required columns."

# --- 2) Baseline metrics at t=0.5 (as reference) ---
df_base = df.copy()
df_base["prediction"] = (df_base["score"] >= 0.5).astype(int)
print_baseline_block(df_base, "Baseline (t=0.5)")

# --- 3) Fairlearn ThresholdOptimizer (Demographic Parity) ---
# Wrap the score as a sklearn-compatible estimator
class ScoreAsEstimator(BaseEstimator):
    def __init__(self):
        pass
    def fit(self, X, y=None):
        self._is_fitted = True
        return self
    def predict_proba(self, X):
        s = np.asarray(X).reshape(-1)  # X is the 'score' column
        s = np.clip(s, 1e-9, 1 - 1e-9)
        return np.vstack([1 - s, s]).T

# X = the scores (Fairlearn expects features; we pass the score as the single feature)
X = df["score"].astype(float).values.reshape(-1, 1)
y = df["label"].astype(int).values
A = df["group"].astype(str).values  # sensitive feature

opt = ThresholdOptimizer(
    estimator=ScoreAsEstimator(),
    constraints="demographic_parity",      # <-- DP here
    predict_method="predict_proba",
    prefit=False,                          # let Fairlearn clone & "fit" our wrapper
    flip=True,                             # allow label flipping if beneficial
    grid_size=100,                         # search granularity
)
opt.fit(X, y, sensitive_features=A)

# --- 4) Predict with group-aware thresholds & recompute metrics ---
# Note: ThresholdOptimizer may randomize decisions at some operating points.
pred_adj = opt.predict(X, sensitive_features=A).astype(int)

df_adj = df.copy()
df_adj["prediction"] = pred_adj

print_baseline_block(df_adj, "After ThresholdOptimizer (Demographic Parity)")

# Optional: save adjusted predictions if you want to inspect later
Path("data").mkdir(parents=True, exist_ok=True)
out_path = "data/test_with_scores_dempar_adjusted.csv"
df_adj[["text", "label", "score", "group", "prediction"]].to_csv(out_path, index=False)
print(f"\nWrote adjusted predictions → {out_path}")
