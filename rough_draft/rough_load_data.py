from datasets import load_dataset
import pandas as pd

dataset = load_dataset("tdavidson/hate_speech_offensive")

df = pd.DataFrame(dataset["train"])

df = df[["tweet", "class"]].rename(columns={"tweet": "text", "class": "label"})

df["label"] = df["label"].apply(lambda x: 1 if x in [0, 1] else 0)

toxic_df = df[df["label"] == 1]
nontoxic_df = df[df["label"] == 0]
n = min(len(toxic_df), len(nontoxic_df), 1000)  # cap for ~1000 total

balanced_df = pd.concat([
    toxic_df.sample(n=n, random_state=42),
    nontoxic_df.sample(n=n, random_state=42)
]).sample(frac=1, random_state=42).reset_index(drop=True)

balanced_df.to_csv("data/dwmw17_balanced_rough_sample.csv", index=False)

print(balanced_df["label"].value_counts())
print(balanced_df.head())
