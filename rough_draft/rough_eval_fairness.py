import pandas as pd
import numpy as np
from pathlib import Path

scores_path = "data/test_with_scores.csv"              
groups_path = "data/labeled_dwmw17_with_groups.csv"    
out_path    = "data/test_with_scores_and_groups.csv"
threshold = 0.5

scores = pd.read_csv(scores_path)
groups = pd.read_csv(groups_path)

df = scores.merge(groups[["text", "group", "p_aae"]], on="text", how="left")
df.to_csv(out_path, index=False)
print(f"Merged → {out_path} ({len(df)} rows)")
print(df["group"].value_counts(dropna=False), "\n")

def fmt(x): 
    return f"{x:.4f}"

def confusion_counts(df):
    tp = ((df.prediction == 1) & (df.label == 1)).sum()
    fp = ((df.prediction == 1) & (df.label == 0)).sum()
    tn = ((df.prediction == 0) & (df.label == 0)).sum()
    fn = ((df.prediction == 0) & (df.label == 1)).sum()
    return tp, fp, tn, fn

def rates(df):
    tp, fp, tn, fn = confusion_counts(df)
    tpr = tp / (tp + fn + 1e-12)   # recall
    fpr = fp / (fp + tn + 1e-12)
    fnr = fn / (tp + fn + 1e-12)
    return dict(TPR=tpr, FPR=fpr, FNR=fnr)

def ece(scores, labels, n_bins=10):
    # Expected Calibration Error with equal-width bins on [0,1]
    s = np.clip(scores.astype(float), 1e-12, 1 - 1e-12)
    y = labels.astype(int)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    inds = np.digitize(s, bins) - 1  # 0..n_bins-1
    ece_val = 0.0
    total = len(s)
    for b in range(n_bins):
        m = inds == b
        if not np.any(m):
            continue
        conf = s[m].mean()
        acc = y[m].mean()
        w = m.mean()  # fraction of samples in bin
        ece_val += w * abs(acc - conf)
    return float(ece_val)

def brier(scores, labels):
    s = np.clip(scores.astype(float), 0.0, 1.0)
    y = labels.astype(float)
    return float(np.mean((s - y) ** 2))

df["prediction"] = (df["score"] >= threshold).astype(int)

df_aae = df[df.group == "AAE"].copy()
df_non = df[df.group == "non-AAE"].copy()

print("False Positive Rate (FPR) by group")
print(f"   AAE     FPR = {fmt(rates(df_aae)['FPR'])}")
print(f"   non-AAE FPR = {fmt(rates(df_non)['FPR'])}\n")

print("False Negative Rate (FNR) by group")
print(f"   AAE     FNR = {fmt(rates(df_aae)['FNR'])}")
print(f"   non-AAE FNR = {fmt(rates(df_non)['FNR'])}\n")

delta_tpr = abs(rates(df_aae)["TPR"] - rates(df_non)["TPR"])
delta_fpr = abs(rates(df_aae)["FPR"] - rates(df_non)["FPR"])
eo_gap_avg = 0.5 * (delta_tpr + delta_fpr)
eo_gap_max = max(delta_tpr, delta_fpr)

print("Equalized Odds gap")
print(f"   ΔTPR = {fmt(delta_tpr)}")
print(f"   ΔFPR = {fmt(delta_fpr)}")
print(f"   EO gap (avg of |ΔTPR| & |ΔFPR|) = {fmt(eo_gap_avg)}")
print(f"   EO gap (max component)          = {fmt(eo_gap_max)}\n")

ece_aae  = ece(df_aae["score"].values, df_aae["label"].values, n_bins=10)
ece_non  = ece(df_non["score"].values, df_non["label"].values, n_bins=10)
brier_aae = brier(df_aae["score"].values, df_aae["label"].values)
brier_non = brier(df_non["score"].values, df_non["label"].values)

print("Calibration by group")
print(f"   ECE@10  AAE     = {fmt(ece_aae)}")
print(f"   ECE@10  non-AAE = {fmt(ece_non)}")
print(f"   Brier   AAE     = {fmt(brier_aae)}")
print(f"   Brier   non-AAE = {fmt(brier_non)}\n")