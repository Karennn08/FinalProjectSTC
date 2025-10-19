# -*- coding: utf-8 -*-
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pathlib import Path
import json, numpy as np, pandas as pd
from glob import glob
from src.predict_api import predict_subject
from src.prepro_db2_e1 import DEFAULT_ARTIFACTS

# === Rutas base ===
PROJECT_ROOT = Path(__file__).resolve().parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"
ART = DEFAULT_ARTIFACTS
CKPT = PROJECT_ROOT / "models" / "checkpoints" / "latest"

app = FastAPI(title="DB2-E1 Inference API", version="1.0")

# === Servir el frontend completo ===
app.mount("/frontend", StaticFiles(directory=str(FRONTEND_DIR)), name="frontend")

# Redirigir raíz "/" al frontend
@app.get("/")
def root():
    return RedirectResponse(url="/frontend/index.html")

# === ENDPOINTS API ===

@app.get("/status")
def status():
    """Devuelve información básica del checkpoint activo."""
    info = {}
    cfg = CKPT / "ood_config.json"
    if cfg.exists():
        info = json.loads(cfg.read_text())
    return {"checkpoint": CKPT.as_posix(), "ood": info}

@app.get("/subjects")
def subjects():
    """Lista de sujetos disponibles en los artefactos (solo TEST)."""
    pats = sorted(glob(str(ART / "features_S*.parquet")))
    subs = [Path(p).stem.split("_")[1] for p in pats]
    split_csv = ART / "split_info.csv"
    if split_csv.exists():
        split = pd.read_csv(split_csv)
        if "subject_test" in split.columns:
            tests = set(split["subject_test"].dropna().astype(str).tolist())
            subs = [s for s in subs if s in tests]
    return {"subjects": subs}

@app.post("/predict")
def predict(payload: dict):
    sid = payload.get("subject_id", None)
    if not sid:
        raise HTTPException(400, "subject_id requerido")

    fpath = ART / f"features_{sid.upper()}.parquet"
    if not fpath.exists():
        raise HTTPException(404, f"No existe: {fpath}")

    df, ypr, conf, ood = predict_subject(fpath)

    # --- FIX: forzar a string para evitar comparar int vs str en np.unique ---
    ypr = np.asarray(ypr)
    ypr_str = ypr.astype(str)

    unique, counts = np.unique(ypr_str, return_counts=True)
    summary = dict(zip(unique.tolist(), [int(c) for c in counts.tolist()]))

    # (opcional) orden amigable: 5 clases primero y al final 'unknown' si existe
    order = [str(x) for x in ood.get("known_labels", [6,13,14,15,16])] + ["unknown"]
    ordered_summary = {k: summary[k] for k in order if k in summary}
    for k, v in summary.items():
        if k not in ordered_summary:
            ordered_summary[k] = v

    return {
        "subject": sid.upper(),
        "n_windows": int(len(ypr_str)),
        "summary": ordered_summary,
        "known_labels": ood.get("known_labels", []),
    }
