# Extracted verbatim from notebook Inference_probabilitas.ipynb (Colab paths /content/drive/MyDrive/EMOT must be adapted).
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from pathlib import Path

OUT = Path("/content/drive/MyDrive/EMOT/outputs")
df = pd.read_csv(OUT / "gold_signals.csv")

sub = df[df["seed"] == 42].reset_index(drop=True)
feature_names = ["deadlock", "1-conf_emo", "1-conf_asp", "1-min", "1-mean", "text_len"]

X = np.column_stack([
    sub["deadlock"].values,
    1 - sub["conf_emo"].values,
    1 - sub["conf_asp"].values,
    1 - np.minimum(sub["conf_emo"], sub["conf_asp"]).values,
    1 - (sub["conf_emo"] + sub["conf_asp"]).values / 2,
    sub["text_len"].values,
])
y = sub["err_joint"].values

sc = StandardScaler().fit(X)
clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(X), y)

print("Koefisien standar (|koef| besar → fitur penting):")
for name, coef in zip(feature_names, clf.coef_[0]):
    print(f"  {name:15s}: {coef:+.3f}")