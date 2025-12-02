#!/usr/bin/env python3
# Fine-tune a small binary toxicity classifier on CPU (no AAE/group columns needed).

import os, numpy as np, pandas as pd, torch
from datasets import Dataset
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          TrainingArguments, Trainer, set_seed)
from sklearn.metrics import f1_score, accuracy_score

# -------- Config --------
INPUT_CSV   = "data/dwmw17_balanced_rough_sample.csv"  # text,label only
OUT_DIR     = "models/baseline_distilbert_rough"
SCORES_CSV  = "data/test_with_scores.csv"
MODEL_NAME  = "distilbert-base-uncased"   # lighter than BERT; good for CPU
MAX_LEN     = 128
EPOCHS      = 3
LR          = 2e-5
BATCH_TRN   = 8
BATCH_EVL   = 16
SEED        = 42
# ------------------------

# Repro + force CPU
os.environ["CUDA_VISIBLE_DEVICES"] = ""
torch.set_num_threads(max(1, os.cpu_count() // 2))
set_seed(SEED)

# Load data
df = pd.read_csv(INPUT_CSV)

# Ensure required columns exist
if "text" not in df.columns or "label" not in df.columns:
    raise ValueError("INPUT_CSV must have 'text' and 'label' columns")

# If labels are strings (e.g., 'hate'/'offensive'/'neither'), map to 0/1; otherwise ensure int
if df["label"].dtype == object:
    # Merge hate+offensive -> 1, neither -> 0
    mapping = {"hate": 1, "offensive": 1, "neither": 0}
    df["label"] = df["label"].map(mapping)
df["label"] = df["label"].astype(int)

# Hugging Face Dataset (keep text + labels only)
dataset = Dataset.from_pandas(df[["text", "label"]].rename(columns={"label": "labels"}))

from sklearn.model_selection import train_test_split

# df has columns: text, label (0/1)
train_df, test_df = train_test_split(
    df[["text","label"]],
    test_size=0.2,
    random_state=SEED,
    stratify=df["label"],
)

train_ds = Dataset.from_pandas(train_df.rename(columns={"label":"labels"}), preserve_index=False)
test_ds  = Dataset.from_pandas(test_df.rename(columns={"label":"labels"}),  preserve_index=False)

# later:
# tokenizer/map/train using train_ds and test_ds


# Tokenization
tok = AutoTokenizer.from_pretrained(MODEL_NAME)
def tokenize(batch):
    return tok(batch["text"], truncation=True, padding="max_length", max_length=MAX_LEN)

tok_train = train_ds.map(tokenize, batched=True)
tok_test  = test_ds.map(tokenize, batched=True)

# Model
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

# Metrics
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds)
    }

# Training args (CPU-friendly)
args = TrainingArguments(
    output_dir=OUT_DIR,
    learning_rate=LR,
    per_device_train_batch_size=BATCH_TRN,
    per_device_eval_batch_size=BATCH_EVL,
    num_train_epochs=EPOCHS,
    weight_decay=0.01,
    logging_steps=50,   # works across many versions
    save_steps=500,     # ignored if not supported
    fp16=False
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=tok_train,
    eval_dataset=tok_test,
    tokenizer=tok,
    compute_metrics=compute_metrics
)

trainer.train()

pred = trainer.predict(tok_test)  # returns predictions/logits + label_ids
logits = pred.predictions
# softmax -> P(class 1 = toxic)
import numpy as np
exp = np.exp(logits - logits.max(axis=1, keepdims=True))
probs = exp / exp.sum(axis=1, keepdims=True)

base_test = test_df.reset_index(drop=True)  # or dataset["test"].to_pandas() if you prefer
out = pd.DataFrame({
    "text": base_test["text"].values,
    "label": base_test["label"].astype(int).values,
    "score": probs[:, 1],
})
out.to_csv("data/test_with_scores.csv", index=False)
print("Saved data/test_with_scores.csv")