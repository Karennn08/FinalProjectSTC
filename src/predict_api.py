
# -*- coding: utf-8 -*-
"""
Utilidades de predicción: carga checkpoint activo y hace inferencia con "unknown".
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np, pandas as pd, joblib
from scipy.stats import entropy
from scipy.signal import medfilt

CKPT = Path("models/checkpoints/latest")

def smooth_labels(labels: np.ndarray, k: int = 5):
    lab = labels.astype(object).copy()
    lab[lab == "unknown"] = -1
    lab = lab.astype(int)
    lab_s = medfilt(lab, kernel_size=k)  # k impar
    lab_s = lab_s.astype(object)
    lab_s[lab_s == -1] = "unknown"
    return lab_s

def _load_checkpoint():
    scaler = joblib.load(CKPT / "scaler.joblib")
    model  = joblib.load(CKPT / "model.joblib")
    ood    = json.loads((CKPT / "ood_config.json").read_text())
    return scaler, model, ood

def predict_with_unknown(model, Xs, ood):
    # Xs debe venir YA escalado con scaler.joblib
    proba = model.predict_proba(Xs)
    yhat  = model.classes_[np.argmax(proba, axis=1)].astype(str)

    # OOD por KNN (distancia + entropía)
    k = int(ood.get("knn_k", 15))
    dmean = _mean_knn_dist_for_model(model, Xs, k)
    ent = entropy(proba.T)

    dist_thr = float(ood.get("dist_thresh", np.inf))
    ent_thr  = float(ood.get("ent_thresh",  np.inf))
    unknown = (dmean > dist_thr) | (ent > ent_thr)

    ypred = np.where(unknown, "unknown", yhat)
    ypred = smooth_labels(ypred, k=5)
    return ypred, proba

def predict_subject(features_path: Path):
    scaler, model, ood = _load_checkpoint()
    df  = pd.read_parquet(features_path)
    X   = df.drop(columns=["label","subject","known"]).values
    Xs  = scaler.transform(X)
    ypr, conf = predict_with_unknown(model, Xs, ood)
    return df, ypr, conf, ood

def _mean_knn_dist_for_model(model, X, k):
    if hasattr(model, "best_estimator_"):
        model = model.best_estimator_
    if hasattr(model, "named_steps") and "knn" in model.named_steps:
        X2 = model.named_steps["pca"].transform(X) if "pca" in model.named_steps else X
        knn = model.named_steps["knn"]
    else:
        X2 = X
        knn = model
    d, _ = knn.kneighbors(X2, n_neighbors=k, return_distance=True)
    return d.mean(axis=1)
