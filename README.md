# Automated Stellar Classification

Classify Sloan Digital Sky Survey objects into **STAR, GALAXY,** or
**QSO** (quasar) from five-band photometry (u, g, r, i, z) and redshift.
Built on the public SDSS stellar classification dataset (100,000 objects).

## Results

| Model | Test accuracy (7,200 objects) |
|---|---|
| Logistic Regression | 0.9468 |
| **Random Forest** | **0.9776** |
| XGBoost | 0.9771 |

Best model (Random Forest) per class F1: STAR 1.00, GALAXY 0.97, QSO 0.97.
Macro F1 is 0.98, so mistakes are spread evenly rather than hiding in one class.

## Project structure

```
stellar-classification/
├── data/
│   └── star_sample.csv    # 36,000 objects, balanced (12,000/class)
├── src/
│   ├── preprocess.py      # band colours, drops IDs and survey metadata
│   ├── train.py           # trains LR / RF / XGBoost, saves best
│   └── predict.py         # single-object JSON classification CLI
├── examples/
│   ├── star.json
│   ├── galaxy.json
│   └── quasar.json
├── notebooks/
│   └── stellar_classification_notebook.ipynb  # Kaggle-ready pipeline
└── models/                # created by train.py (model.pkl)
```

## Quickstart

```bash
pip install -r requirements.txt
python src/train.py
python src/predict.py examples/star.json
```

## How it works

1. Only spectral information is kept: the u, g, r, i, z magnitudes,
   redshift, and four adjacent band colours (u-g, g-r, r-i, i-z).
   Object IDs, sky coordinates and survey run metadata are dropped.
2. Missing values are median imputed; Logistic Regression also gets
   standardized features.
3. Three classifiers train on 28,800 objects and are compared on a
   held-out 7,200; the best pipeline is saved to `models/model.pkl`.

Stars are the easiest class (near perfect recall) because their colours
sit in a tight locus. Galaxies and quasars overlap more, which is where
most of the remaining errors come from.

## Kaggle notebook

`notebooks/stellar_classification_notebook.ipynb` is self-contained
(downloads the public CSV itself, needs no API keys). Upload it via
Kaggle, New Notebook, Upload, then Run All.

## Dataset credit

Stellar Classification Dataset, SDSS DR17 (Kaggle, fedesoriano; SDSS
data is public domain). The CSV here is a balanced 36k-row sample of
the public 100k-row dataset.
