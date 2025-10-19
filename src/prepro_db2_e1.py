
# -*- coding: utf-8 -*-
"""
Preprocesamiento + extracción de características para Ninapro DB2 (Ejercicio 1).
Genera Parquet por sujeto y dataset combinado; además, split cross-subject
y arrays escalados SOLO con train conocido (5 clases).

Este módulo NO entrena modelos; solo prepara datos.
"""
from __future__ import annotations
import os, re, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt, iirnotch, tf2sos, welch
from sklearn.preprocessing import StandardScaler
from joblib import dump

# ------------------ Config por defecto ------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB2_ROOT = PROJECT_ROOT / "data" / "DB2_E1_only"
DEFAULT_ARTIFACTS = PROJECT_ROOT / "data" / "artifacts_db2_e1"

FS = 2000
KNOWN_LABELS = [6, 13, 14, 15, 16] #[Fist, Wrist flexion, Wrist extension, Wrist radial deviation, Wrist ulnar deviation]
WIN_S, STEP_S, GUARD_S = 0.2, 0.05, 0.1
USE_CHANNELS = list(range(10))  # e.g., list(range(10)) para omitir bíceps/tríceps

# ------------------ Filtros ------------------
def sos_bandpass(fs=FS, low=20, high=450, order=4):
    return butter(order, [low, high], btype='bandpass', fs=fs, output='sos')

def sos_notch(fs=FS, f0=50.0, Q=35.0):
    b, a = iirnotch(w0=f0, Q=Q, fs=fs)
    return tf2sos(b, a)

def preprocess_emg(emg: np.ndarray, fs=FS, do_notch=True) -> np.ndarray:
    x = sosfiltfilt(sos_bandpass(fs), emg.astype(np.float32), axis=0)
    if do_notch:
        for f0 in (50, 100, 150):
            x = sosfiltfilt(sos_notch(fs, f0=f0), x, axis=0)
    return x

# ------------------ Lectura .mat ------------------
def load_db2_mat(path: Path):
    m = loadmat(path, squeeze_me=True)
    emg = m.get('emg', m.get('Emg'))
    if emg is None:
        raise ValueError(f"No se encontró 'Emg' en {path}")
    y = m.get('restimulus', m.get('Restimulus'))
    if y is None:
        raise ValueError(f"No se encontró 'Restimulus' en {path}")
    y = y.astype(int)
    rep = m.get('rerepetition', m.get('Rerepetition'))
    rep = rep.astype(int) if rep is not None else None
    return emg, y, rep

# ------------------ Ventaneo + Etiquetas ------------------
def window_mask_labels(y: np.ndarray, fs=FS, win_s=WIN_S, step_s=STEP_S, guard_s=GUARD_S):
    L = len(y); w, s, g = int(win_s*fs), int(step_s*fs), int(guard_s*fs)
    trans = np.where(np.diff(y) != 0)[0]
    mask = np.ones(L, dtype=bool)
    for t in trans:
        mask[max(0, t-g):min(L, t+g)] = False
    starts = range(0, L - w + 1, s)
    idx = [i for i in starts if mask[i:i+w].all()]
    labs = [np.argmax(np.bincount(y[i:i+w])) for i in idx]
    return np.asarray(idx, int), np.asarray(labs, int), w

# ------------------ Features ------------------
def feat_time(win: np.ndarray):
    """
    Calcula MAV, RMS, WL, ZC y SSC por canal.
    win: (w_samples, n_ch)
    Devuelve: (n_ch, 5)
    """
    eps = 1e-8
    # Básicas
    mav = np.mean(np.abs(win), axis=0)
    rms = np.sqrt(np.mean(win**2, axis=0))
    wl  = np.sum(np.abs(np.diff(win, axis=0)), axis=0)

    # Umbral adaptativo por canal, expandido a (1, n_ch) para broadcast temporal
    thr   = 0.02*np.std(win, axis=0) + eps          # (n_ch,)
    thr2d = thr[None, :]                             # (1, n_ch)

    # Zero Crossings (ZC) con umbral en la diferencia
    zc = np.sum((win[:-1] * win[1:] < 0) &
                (np.abs(win[:-1] - win[1:]) > thr2d), axis=0)

    # Slope Sign Changes (SSC) en la derivada, con umbral por canal
    d = np.diff(win, axis=0)                         # (w-1, n_ch)
    ssc = np.sum(((d[:-1] * d[1:]) < 0) &
                 (np.abs(d[:-1]) > thr2d) &
                 (np.abs(d[1:])  > thr2d), axis=0)

    return np.column_stack([mav, rms, wl, zc, ssc])

def feat_freq(win: np.ndarray, fs=FS):
    f, Pxx = welch(win, fs=fs, nperseg=min(len(win), 256), axis=0)
    Pxx = Pxx + 1e-12
    mnf = np.sum(f[:, None]*Pxx, axis=0)/np.sum(Pxx, axis=0)
    cdf = np.cumsum(Pxx, axis=0)/np.sum(Pxx, axis=0)
    mdf = np.array([f[np.searchsorted(cdf[:, c], 0.5)] for c in range(Pxx.shape[1])])
    return np.column_stack([mnf, mdf])  # (n_ch, 2)

def extract_features(x_filt: np.ndarray, idx: np.ndarray, w: int, fs=FS):
    rows = []
    for i in idx:
        win = x_filt[i:i+w, :]
        Ft = feat_time(win)
        Ff = feat_freq(win, fs)
        F  = np.hstack([Ft, Ff])  # (n_ch, 7)
        rows.append(F.flatten())
    return np.vstack(rows)  # (n_windows, n_ch*7)

# ------------------ Build por sujeto y dataset ------------------
def build_subject_table(path_mat: Path, subject_id: str, use_channels=None) -> pd.DataFrame:
    emg, y, _ = load_db2_mat(path_mat)
    if use_channels is not None:
        emg = emg[:, use_channels]
    x = preprocess_emg(emg, FS, do_notch=True)
    idx, labs, w = window_mask_labels(y, FS)
    X = extract_features(x, idx, w, FS)
    df = pd.DataFrame(X)
    df['label']   = labs
    df['subject'] = subject_id
    df['known']   = df['label'].isin(KNOWN_LABELS).astype(int)
    # Renombra columnas por canal
    n_ch = (df.shape[1]-3)//7
    cols = []
    for ch in range(n_ch):
        cols += [f'ch{ch+1}_MAV', f'ch{ch+1}_RMS', f'ch{ch+1}_WL',
                 f'ch{ch+1}_ZC',  f'ch{ch+1}_SSC', f'ch{ch+1}_MNF', f'ch{ch+1}_MDF']
    df.columns = cols + ['label','subject','known']
    return df

def crawl_db2(root_db2: Path) -> dict[str, Path]:
    """
    Solo soporta .mat ubicados directamente en la carpeta raíz:
      data/DB2_E1_only/S1_E1_A1.mat, S2_E1_A1.mat, ..., S40_E1_A1.mat
    Devuelve un dict: {'S1': Path('...S1_E1_A1.mat'), ...} ordenado por índice.
    """
    root = Path(root_db2)
    if not root.exists():
        raise RuntimeError(f"Ruta no existe: {root}")

    # Busca archivos del ejercicio 1 con prefijo 'S' y etiqueta 'E1'
    mats = list(root.glob('S*_E1_*.mat')) + list(root.glob('S*E1*.mat'))

    subjects = {}
    for mat in sorted(mats):
        m = re.search(r'(S\d+)', mat.name, flags=re.IGNORECASE)
        if not m:
            continue
        sid = m.group(1).upper()         # 'S10'
        subjects[sid] = mat

    if not subjects:
        raise RuntimeError(f"No se encontraron .mat de E1 en {root}")

    # Orden por número de sujeto
    subjects = dict(sorted(subjects.items(), key=lambda kv: int(kv[0][1:])))
    return subjects

def build_dataset(root_db2: Path, out_dir: Path, use_channels=USE_CHANNELS) -> pd.DataFrame:
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    subject_mats = crawl_db2(root_db2)
    dfs = []
    for sid, p in subject_mats.items():
        df = build_subject_table(p, sid, use_channels)
        dfs.append(df)
        df.to_parquet(out_dir / f'features_{sid}.parquet')
    data = pd.concat(dfs, ignore_index=True)
    data.to_parquet(out_dir / 'features_DB2_E1_ALL.parquet')
    params = f'{FS}-{WIN_S}-{STEP_S}-{GUARD_S}-{KNOWN_LABELS}-{use_channels}'
    (out_dir / 'prepro_hash.txt').write_text(hashlib.md5(params.encode()).hexdigest())
    return data

def make_train_test(data: pd.DataFrame, train_subjects: list[str], test_subjects: list[str], out_dir: Path):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Normaliza IDs de sujeto
    train_subjects = [s.upper() for s in train_subjects]
    test_subjects  = [s.upper() for s in test_subjects]

    # Filtra por sujeto
    train = data[data['subject'].isin(train_subjects)].copy()
    test  = data[data['subject'].isin(test_subjects)].copy()

    # Entrenamiento: SOLO clases conocidas
    train_known = train[train['label'].isin(KNOWN_LABELS)].copy()
    Xtr = train_known.drop(columns=['label','subject','known']).values
    ytr = train_known['label'].values

    # Test: todas las clases (servirá para conocidas y OOD)
    Xte = test.drop(columns=['label','subject','known']).values
    yte = test['label'].values
    is_known_te = np.isin(yte, KNOWN_LABELS)

    # Escalador ajustado SOLO con train conocido
    scaler = StandardScaler().fit(Xtr)
    Xtr = scaler.transform(Xtr)
    Xte = scaler.transform(Xte)

    # >>> NUEVO: guardar el scaler para usarlo en producción <<<
    dump(scaler, out_dir / 'scaler.joblib')


    # ---- Guardar split en formato largo (robusto) ----
    split_df = pd.concat([
        pd.DataFrame({"subject": train_subjects, "set": "train"}),
        pd.DataFrame({"subject": test_subjects,  "set": "test"})
    ], ignore_index=True)
    split_df.to_csv(out_dir / 'split_info.csv', index=False)

    # (Opcional) Archivos de texto con los sujetos
    (out_dir / 'train_subjects.txt').write_text("\n".join(train_subjects))
    (out_dir / 'test_subjects.txt').write_text("\n".join(test_subjects))

    # Matrices listas para el entrenamiento/evaluación offline
    np.savez(out_dir / 'arrays_split.npz',
             Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte, is_known_te=is_known_te)

    return (Xtr, ytr), (Xte, yte, is_known_te), scaler

def auto_split_subjects(subjects, train_ratio=0.8):
    """Divide lista de sujetos en 80/20 por índice numérico (S1..S40)."""
    subjects = sorted(subjects, key=lambda s: int(s[1:]))
    n = len(subjects)
    k = max(1, int(round(n * train_ratio)))
    return subjects[:k], subjects[k:]