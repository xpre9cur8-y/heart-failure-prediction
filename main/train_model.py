"""Train the final heart-disease model and save it for the Streamlit app.

Run from the repo root:   python train_model.py
Custom data path:         python train_model.py --data path/to/heart.csv

Mirrors the notebook: raw data -> stratified 80/20 split -> pipeline fitted on
training data only -> tuned Random Forest. Metrics come from the held-out test
set; the model that is saved is then refitted on ALL patients (more data for the
final model, once evaluation is finished).
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
NUM = ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"]
BIN = ["FastingBS"]
CAT = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]
# Best settings found by the grid search in the notebook
RF_PARAMS = dict(n_estimators=200, max_depth=8, min_samples_leaf=3, random_state=SEED)


def build_pipeline() -> Pipeline:
    prep = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                          ("scale", StandardScaler())]), NUM),
        ("bin", "passthrough", BIN),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
    ])
    return Pipeline([("prep", prep), ("model", RandomForestClassifier(**RF_PARAMS))])


def main(data_path: str) -> None:
    raw = pd.read_csv(data_path)
    raw = raw[raw["RestingBP"] != 0].copy()                       # one impossible row
    raw["Cholesterol"] = raw["Cholesterol"].replace(0, np.nan)    # zeros = missing

    X, y = raw.drop(columns="HeartDisease"), raw["HeartDisease"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

    # 1) Honest evaluation: fit on train only, score on unseen test patients
    pipe = build_pipeline()
    cv_auc = cross_val_score(pipe, X_tr, y_tr, scoring="roc_auc",
                             cv=StratifiedKFold(5, shuffle=True, random_state=SEED)).mean()
    pipe.fit(X_tr, y_tr)
    pred, proba = pipe.predict(X_te), pipe.predict_proba(X_te)[:, 1]
    test = {"accuracy": accuracy_score(y_te, pred), "precision": precision_score(y_te, pred),
            "recall": recall_score(y_te, pred), "roc_auc": roc_auc_score(y_te, proba)}

    # 2) Final model: refit on every patient
    final = build_pipeline().fit(X, y)

    # Typical-patient reference values, used by the app's "what drove this estimate" view
    reference = {c: float(X[c].median()) for c in NUM}
    reference.update({c: str(X[c].mode()[0]) for c in CAT})
    reference.update({c: int(X[c].mode()[0]) for c in BIN})

    card = {"model": "Random Forest", "params": RF_PARAMS, "sklearn_version": sklearn.__version__,
            "n_total": len(X), "n_train": len(X_tr), "n_test": len(X_te),
            "disease_rate": float(y.mean()), "cv_auc": float(cv_auc),
            "test": {k: float(v) for k, v in test.items()}, "reference": reference}

    here = Path(__file__).parent
    joblib.dump(final, here / "model.joblib")
    (here / "model_card.json").write_text(json.dumps(card, indent=2))
    print(f"Saved model.joblib + model_card.json (scikit-learn {sklearn.__version__})")
    print(f"CV AUC {cv_auc:.3f} | test accuracy {test['accuracy']:.3f}, "
          f"recall {test['recall']:.3f}, AUC {test['roc_auc']:.3f}")
    print(f"-> pin this in requirements.txt:  scikit-learn=={sklearn.__version__}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="datasets/heart.csv")
    main(ap.parse_args().data)
