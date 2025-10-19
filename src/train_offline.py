
# -*- coding: utf-8 -*-
"""
Entrenamiento OFFLINE: carga arrays_split.npz, entrena clasificador de 5 clases,
calibra umbrales OOD y guarda checkpoint en models/checkpoints/<timestamp>/
No expone endpoints; se ejecuta por consola.
"""
from __future__ import annotations

from sklearn.neighbors import KNeighborsClassifier
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from scipy.stats import entropy

import argparse, json, time
from pathlib import Path
import numpy as np, joblib
from sklearn.metrics import roc_auc_score

def compute_centroids(X, y):
    classes = np.unique(y)
    C = np.vstack([X[y==c].mean(axis=0) for c in classes])
    return classes, C

def tune_thresholds(proba_known, proba_unknown, dist_known, dist_unknown):
    # Busca umbral por probabilidad y distancia simple (grid pequeño)
    import numpy as np
    # thresholds por probabilidad en [0.5, 0.95]; por distancia en percentiles
    ps = np.linspace(0.5, 0.95, 10)
    ds = np.linspace(np.percentile(dist_known, 90), np.percentile(dist_unknown, 90), 10)
    best = {"score": -np.inf, "proba": 0.7, "dist": float("inf")}
    # métrica simple: AUROC de OOD combinando reglas OR
    y_true = np.r_[np.zeros_like(proba_known), np.ones_like(proba_unknown)]
    for pt in ps:
        unk_p = np.r_[proba_known < pt, proba_unknown < pt]
        for dt in ds:
            unk_d = np.r_[dist_known > dt, dist_unknown > dt]
            unk = np.logical_or(unk_p, unk_d).astype(int)
            try:
                auc = roc_auc_score(y_true, unk)
            except Exception:
                auc = 0.5
            if auc > best["score"]:
                best = {"score": float(auc), "proba": float(pt), "dist": float(dt)}
    return best

def mean_knn_dist(model, X, k):
    """
    Distancia media a los k vecinos más cercanos.
    Soporta Pipeline(pca->knn) y GridSearchCV(best_estimator_).
    """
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

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", type=Path, default=Path("data/artifacts_db2_e1"))
    ap.add_argument("--out", type=Path, default=Path("models/checkpoints"))
    # SIN elección de modelo: SOLO KNN
    args = ap.parse_args()

    npz = np.load(args.artifacts / "arrays_split.npz", allow_pickle=True)
    Xtr, ytr = npz["Xtr"], npz["ytr"]
    Xte, yte = npz["Xte"], npz["yte"]
    is_known_te = npz["is_known_te"].astype(bool)

    # --- KNN con PCA + pequeña grid de hiperparámetros ---
    pipe = Pipeline([
        ("pca", PCA(n_components=0.95, svd_solver="full", random_state=42)),
        ("knn", KNeighborsClassifier())
    ])
    param_grid = {
        "knn__n_neighbors": [9, 13, 17, 21],
        "knn__weights": ["distance"],
        "knn__metric": ["cosine", "euclidean"],
    }
    clf = GridSearchCV(pipe, param_grid, cv=3, n_jobs=-1)
    clf.fit(Xtr, ytr)

    final_model = clf.best_estimator_

    # --- Umbrales OOD (distancia media a k vecinos + entropía de proba) ---
    Xk = Xte[is_known_te]
    best_k = int(final_model.named_steps["knn"].n_neighbors)

    dk = mean_knn_dist(final_model, Xk, best_k)
    proba_k = final_model.predict_proba(Xk)
    ek = entropy(proba_k.T)

    dist_thresh = float(np.quantile(dk, 0.95))   # acepta ~95% conocidas
    ent_thresh  = float(np.quantile(ek, 0.95))

    # --- Guardado checkpoint ---
    ts = time.strftime("%Y-%m-%d_%H-%M-%S")
    out_dir = args.out / ts
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, out_dir / "model.joblib")

    ood_cfg = {
        "ood_mode": "knn",
        "knn_k": best_k,
        "dist_thresh": dist_thresh,
        "ent_thresh":  ent_thresh,
        "known_labels": [int(x) for x in sorted(np.unique(ytr))]
    }
    (out_dir / "ood_config.json").write_text(json.dumps(ood_cfg, indent=2), encoding="utf-8")

    print("[OK] Guardado en:", out_dir)

if __name__ == "__main__":
    main()
