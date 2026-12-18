"""Classify a single celestial object from a JSON feature file.

Usage:
    python src/predict.py ../examples/star.json
"""

import json
import sys

import joblib
import pandas as pd

from preprocess import TARGET, clean


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    bundle = joblib.load("models/model.pkl")
    pipe, classes = bundle["pipeline"], bundle["classes"]
    with open(sys.argv[1]) as fh:
        features = json.load(fh)
    features.pop(TARGET, None)
    obj = clean(pd.DataFrame([features]))
    pred_idx = int(pipe.predict(obj)[0])
    print(f"Predicted class : {classes[pred_idx]}")
    if hasattr(pipe.named_steps["clf"], "predict_proba"):
        proba = pipe.predict_proba(obj)[0]
        for name, p in sorted(zip(classes, proba), key=lambda x: -x[1]):
            print(f"  {name:10s} {p:.3f}")


if __name__ == "__main__":
    main()
