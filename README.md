
# DB2-E1 · Clasificación (5 gestos) + Desconocido (OOD)

## Estructura
- `src/` preprocesamiento, features, construcción de dataset y utilidades de predicción.
- `data/DB2_E1_only/` tus .mat por sujeto (DB2_sX/SX_E1_*.mat).
- `data/artifacts_db2_e1/` salidas (parquet, arrays_split.npz, split_info.csv).
- `models/checkpoints/` **SOLO modelos entrenados** (scaler.joblib, model.joblib, ood_config.json).
- `frontend/` interfaz web.
- `server.py` API de inferencia (FastAPI).

## Instalar
```bash
pip install -r requirements.txt
```

## Construir dataset y split (offline)
```bash
python src/build_db2_dataset.py --root data/DB2_E1_only --out data/artifacts_db2_e1 --train S1 S2 S3 S4 S5 S6 S7 S8 --test S9 S10
```

## Entrenar y guardar checkpoint (offline)
```bash
python src/train_offline.py --artifacts data/artifacts_db2_e1 --out models/checkpoints
# Después, copia (o enlaza) la carpeta recién creada a models/checkpoints/latest
```

## Servir la API + Frontend
```bash
uvicorn server:app --reload --port 5500
# UI en: http://localhost:5500/app/
```

> Nota: El checkpoint incluido es *mock* para que la API arranque; reemplázalo tras entrenar.
