# -*- coding: utf-8 -*-
"""
Evaluación OFFLINE del modelo activo (models/checkpoints/latest/):
- Métricas en clases conocidas (accuracy, F1 macro, matriz de confusión, reporte por clase)
- Detección OOD con KNN (AUROC usando distancia media a k vecinos)
- Gráficos: matriz de confusión, curva ROC, barras de distribución
- Salidas en reports/
"""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import argparse
from scipy.stats import entropy
from sklearn.metrics import (
    confusion_matrix, roc_auc_score, roc_curve
)

# Rutas por defecto
PROJECT_ROOT = Path(__file__).resolve().parents[1]
ART = PROJECT_ROOT / "data" / "artifacts_db2_e1"
CKPT = PROJECT_ROOT / "models" / "checkpoints" / "latest"
REPORTS = PROJECT_ROOT / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)

# ----------------- Utils -----------------
def _load_checkpoint():
    model = joblib.load(CKPT / "model.joblib")
    ood   = json.loads((CKPT / "ood_config.json").read_text())
    return model, ood

def _mean_knn_dist_for_model(model, X, k: int):
    """Distancia media a los k vecinos (soporta Pipeline con pca->knn y GridSearchCV)."""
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

def save_confusion_png(cm: np.ndarray, labels: list[int], path: Path, title: str = "Confusion (known classes)"):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm, interpolation='nearest')  # colores por defecto
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)

def save_roc_png(y_true_ood: np.ndarray, ood_score: np.ndarray, path: Path, title: str = "ROC (OOD via KNN distance)"):
    # y_true_ood: 0=conocida, 1=desconocida
    try:
        fpr, tpr, thr = roc_curve(y_true_ood, ood_score)
        auc = roc_auc_score(y_true_ood, ood_score)
    except Exception:
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.text(0.5, 0.5, "ROC no disponible", ha="center", va="center")
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(path, dpi=160)
        plt.close(fig)
        return
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f"AUROC={auc:.3f}")
    ax.plot([0, 1], [0, 1], linestyle="--", label="azar")
    ax.set_xlabel("FPR (conocidas mal marcadas como OOD)")
    ax.set_ylabel("TPR (desconocidas detectadas)")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)

def save_bar_distribution_png(pred_labels: np.ndarray, path: Path, title: str = "Distribución de predicciones"):
    unique, counts = np.unique(pred_labels, return_counts=True)
    d = {str(k): int(v) for k, v in zip(unique, counts)}
    order = ["6", "13", "14", "15", "16", "unknown"]
    labels = [x for x in order if x in d] + [x for x in d.keys() if x not in order]
    values = [d[x] for x in labels]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(range(len(labels)), values)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45)
    ax.set_ylabel("Número de ventanas")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)

# ----------------- Main -----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retune-ood", action="store_true",
                    help="Ajusta dist_thresh/ent_thresh desde percentiles de conocidas y actualiza ood_config.json")
    ap.add_argument("--q_dist", type=float, default=0.95,
                    help="Cuantil para dist_thresh sobre distancia media KNN en conocidas (default 0.95)")
    ap.add_argument("--q_ent", type=float, default=0.95,
                    help="Cuantil para ent_thresh sobre entropía en conocidas (default 0.95)")
    args = ap.parse_args()

    # 1) Datos de test (YA escalados) + checkpoint
    npz = np.load(ART / "arrays_split.npz", allow_pickle=True)
    Xte, yte = npz["Xte"], npz["yte"].astype(int)
    is_known_te = npz["is_known_te"].astype(bool)
    model, ood = _load_checkpoint()

    # 2) Predicción KNN
    proba = model.predict_proba(Xte)
    yhat  = model.classes_[np.argmax(proba, axis=1)].astype(str)

    # OOD por KNN: distancia media a k vecinos + entropía del voto
    k = int(ood.get("knn_k", 15))
    dmean = _mean_knn_dist_for_model(model, Xte, k)
    ent = entropy(proba.T)

    # Sugerencias por cuantiles en conocidas
    mask_k = is_known_te
    sug_dist = float(np.quantile(dmean[mask_k], args.q_dist))
    sug_ent  = float(np.quantile(ent[mask_k],   args.q_ent))
    print(f"[SUG][KNN] dist_thresh ≈ {sug_dist:.3f} | ent_thresh ≈ {sug_ent:.3f}")

    # Aplicar configuración actual
    dist_thr = float(ood.get("dist_thresh", np.inf))
    ent_thr  = float(ood.get("ent_thresh",  np.inf))
    unknown = (dmean > dist_thr) | (ent > ent_thr)
    ypred = np.where(unknown, "unknown", yhat)

    # Retune opcional
    if args.retune_ood:
        ood["dist_thresh"] = sug_dist
        ood["ent_thresh"]  = sug_ent
        (CKPT / "ood_config.json").write_text(json.dumps(ood, indent=2), encoding="utf-8")
        print("[OK] ood_config.json actualizado (KNN). Recalculando...")
        unknown = (dmean > ood["dist_thresh"]) | (ent > ood["ent_thresh"])
        ypred = np.where(unknown, "unknown", yhat)

    # 3) Métricas en conocidas (5 clases)
    y_true_known = yte[mask_k]
    y_pred_known = ypred[mask_k]  # strings con clases o "unknown"

    # unknown -> -1 para evaluar error; válidos a int
    valid_mask = (y_pred_known != "unknown")
    y_pred_known_int = np.full(y_pred_known.shape, -1, dtype=int)
    y_pred_known_int[valid_mask] = y_pred_known[valid_mask].astype(int)

    known_labels = sorted(ood.get("known_labels", [6, 13, 14, 15, 16]))

    # Accuracy en conocidas contando 'unknown' como error
    acc_known = float(np.mean(y_pred_known_int == y_true_known))

    # Matriz de confusión extendida (clases + 'unknown'=-1), y versión 5x5 para gráfico
    labels_ext = known_labels + [-1]
    cm_ext = confusion_matrix(y_true_known, y_pred_known_int, labels=labels_ext)
    cm_known_only = cm_ext[:-1, :-1]
    cm_known_df = pd.DataFrame(cm_known_only,
                               index=[f"true_{c}" for c in known_labels],
                               columns=[f"pred_{c}" for c in known_labels])
    cm_known_df.to_csv(REPORTS / "confusion_known.csv")
    save_confusion_png(cm_known_only, known_labels, REPORTS / "confusion_known.png")

    # F1 macro en conocidas penalizando 'unknown' como FN del verdadero
    f1s = []
    for i, c in enumerate(known_labels):
        tp = cm_ext[i, i]
        fp = cm_ext[:, i].sum() - tp
        fn = cm_ext[i, :].sum() - tp  # incluye la col de unknown (-1)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1   = 2*prec*rec / (prec + rec) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
    f1_macro_known = float(np.mean(f1s))

    # 4) Métricas OOD (desconocidas)
    # Etiqueta binaria: 0=conocida, 1=desconocida
    y_true_ood = (~is_known_te).astype(int)
    ood_score = dmean  # mayor distancia = más OOD

    try:
        auroc_ood = roc_auc_score(y_true_ood, ood_score)
    except Exception:
        auroc_ood = float("nan")

    # FPR@95%TPR
    fpr95 = None
    try:
        fpr, tpr, thr = roc_curve(y_true_ood, ood_score)
        idx = np.where(tpr >= 0.95)[0]
        if len(idx) > 0:
            fpr95 = float(np.min(fpr[idx]))
    except Exception:
        fpr95 = None

    # % "unknown" en test (según el clasificador)
    unknown_rate = float(np.mean(ypred == "unknown"))

    # Gráficos
    save_roc_png(y_true_ood, ood_score, REPORTS / "roc_ood_knn.png")
    save_bar_distribution_png(ypred, REPORTS / "preds_bar_known_unknown.png")

    # 5) Guardar JSON con resumen
    summary = {
        "known_labels": known_labels,
        "n_test": int(len(yte)),
        "n_test_known": int(mask_k.sum()),
        "n_test_unknown": int((~mask_k).sum()),
        "accuracy_known": float(acc_known),
        "f1_macro_known": float(f1_macro_known),
        "auroc_ood_knn": float(auroc_ood) if auroc_ood == auroc_ood else None,
        "fpr_at_95_tpr_knn": fpr95,
        "unknown_rate_pred": unknown_rate,
        "checkpoint": CKPT.as_posix()
    }
    (REPORTS / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("[OK] Reportes guardados en:", REPORTS.as_posix())
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
