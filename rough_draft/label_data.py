from twitteraae.code.predict import load_model, predict
from twitteraae.code.twokenize import simpleTokenize
import pandas as pd

in_path = "data/dwmw17_balanced_rough_sample.csv"
out_path = "data/labeled_dwmw17_balanced_rough_sample.csv"

df = pd.read_csv(in_path)

load_model()

def get_p_aae(text):
    try:
        tokens = simpleTokenize(str(text))
        probs = predict(tokens)            # np.ndarray or list like [p_aae, ...]
        if probs is None or len(probs) == 0:
            return None
        return float(probs[0])             # p_aae
    except Exception:
        return None
    
df["p_aae"] = df["text"].apply(get_p_aae)

df.to_csv(out_path, index=False)
print(f"AAE-scored data saved to {out_path}")

df["group"] = (df["p_aae"] >= 0.6).map({True: "AAE", False: "non-AAE"})
df.to_csv("data/labeled_dwmw17_with_groups.csv", index=False)
