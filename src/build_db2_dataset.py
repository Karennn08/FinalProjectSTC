# -*- coding: utf-8 -*-
"""
Construye features y split 80/20 automáticos usando rutas fijas del repo.
Ejecución:
    python src/build_db2_dataset.py
"""
from pathlib import Path
from prepro_db2_e1 import (
    build_dataset, make_train_test,
    DEFAULT_DB2_ROOT, DEFAULT_ARTIFACTS, auto_split_subjects
)

def main():
    root = DEFAULT_DB2_ROOT
    out  = DEFAULT_ARTIFACTS

    print(f"[INFO] Leyendo .mat desde: {root}")
    print(f"[INFO] Guardando artefactos en: {out}")

    data = build_dataset(root, out)
    subjects = sorted(data['subject'].unique(), key=lambda s: int(s[1:]))

    train_subjects, test_subjects = auto_split_subjects(subjects, train_ratio=0.8)
    print(f"[INFO] Split 80/20 → Train={len(train_subjects)}, Test={len(test_subjects)}")
    print(f"       Train: {train_subjects}")
    print(f"       Test : {test_subjects}")

    make_train_test(data, train_subjects, test_subjects, out)
    print("[OK] Listo. Revisa:", out)

if __name__ == '__main__':
    main()
