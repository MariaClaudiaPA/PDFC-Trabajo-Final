#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Repite la division 80/20 con 100 semillas para mostrar cuanto varia el resultado de prueba.
Uso: python3 -I repeticiones_122.py CARPETA_PROYECTO CSV_BASE CARPETA_SALIDA"""
import importlib.util
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")
proj, csv, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(proj))
spec = importlib.util.spec_from_file_location("m03", proj / "03_modelo.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
d = pd.read_csv(csv)
feats = m.PRIMARIO
y = d["eat_positivo"].values.astype(int)
idx = np.arange(len(y))


def una(seed):
    dev, te = train_test_split(idx, test_size=0.2, stratify=y, random_state=seed)
    r = {"semilla": seed, "positivos_prueba": int(y[te].sum())}
    for nom, base, cols in [("SVM", "SVM", feats), ("LR_solo_BSQ", "LR", ["bsq_total"])]:
        _, p, pred, thr, _ = m.ajustar_pliegue(base, cols, "smote", d[cols], y, dev, te)
        r[f"AUC_{nom}"] = roc_auc_score(y[te], p)
        r[f"sens_{nom}"] = ((pred == 1) & (y[te] == 1)).sum() / y[te].sum()
        r[f"esp_{nom}"] = ((pred == 0) & (y[te] == 0)).sum() / (y[te] == 0).sum()
    return r


res = pd.DataFrame(Parallel(n_jobs=2)(delayed(una)(s) for s in range(100)))
res.to_csv(out / "repeticiones_division.csv", index=False)
print(res.describe().round(3).to_string())
print("AUC SVM < 0.60 en", int((res.AUC_SVM < 0.60).sum()), "de 100 divisiones")
print("AUC SVM > AUC solo BSQ en", int((res.AUC_SVM > res.AUC_LR_solo_BSQ).sum()), "de 100")
