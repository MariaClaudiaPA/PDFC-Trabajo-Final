#!/usr/bin/env python3
"""
division_122.py - Division entrenamiento / validacion / prueba con los 122 casos reales,
usando las funciones del software del proyecto (03_modelo.py, utils_modelo.py).

Esquema (igual al de la Tabla 87 del informe, aplicado a n = 122):
  80/20 estratificado -> desarrollo (97) y prueba (25)
  desarrollo 80/20 estratificado -> entrenamiento (77) y validacion (20)
Uso: python3 -I division_122.py CARPETA_PROYECTO CSV_BASE CARPETA_SALIDA
"""

import importlib.util
import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

warnings.filterwarnings("ignore")
proj, csv, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(proj))
spec = importlib.util.spec_from_file_location("m03", proj / "03_modelo.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

SEED = 42
d = pd.read_csv(csv)
feats = m.PRIMARIO
X, y = d[feats].copy(), d["eat_positivo"].values.astype(int)
idx = np.arange(len(y))
dev, te = train_test_split(idx, test_size=0.2, stratify=y, random_state=SEED)
tr, va = train_test_split(dev, test_size=0.2, stratify=y[dev], random_state=SEED)
resumen = {
    n: (len(i), int(y[i].sum()))
    for n, i in [("total", idx), ("entrenamiento", tr), ("validacion", va), ("desarrollo", dev), ("prueba", te)]
}
print("Division (casos, positivos):", resumen)

MODELOS = ["LR", "RF", "XGB", "SVM"]


def ajustar(nombre, cols, fit_idx, pred_idx):
    f = cols
    return m.ajustar_pliegue(nombre, f, "smote", d[cols], y, fit_idx, pred_idx)


def fila(nombre, cols, fit_idx, pred_idx):
    _, p, pred, thr, bp = ajustar(nombre, cols, fit_idx, pred_idx)
    met = m.metricas(y[pred_idx], p, pred)
    met["umbral"] = thr
    return met, p, pred


def boot_auc(yv, p, B=2000):
    rng = np.random.default_rng(SEED)
    v = []
    for _ in range(B):
        i = rng.integers(0, len(yv), len(yv))
        if yv[i].min() != yv[i].max():
            v.append(roc_auc_score(yv[i], p[i]))
    return np.percentile(v, [2.5, 97.5])


filas = []
# --- Validacion: ajustar con entrenamiento (77) y comparar en validacion (20)
for nom in MODELOS + ["LR_solo_BSQ"]:
    cols = ["bsq_total"] if nom == "LR_solo_BSQ" else feats
    base = "LR" if nom == "LR_solo_BSQ" else nom
    met, _, _ = fila(base, cols, tr, va)
    filas.append(dict(conjunto="validacion", modelo=nom, **met))
# --- Prueba: ajustar con desarrollo (97) y evaluar en prueba (25)
probs_test = {}
for nom in MODELOS + ["LR_solo_BSQ"]:
    cols = ["bsq_total"] if nom == "LR_solo_BSQ" else feats
    base = "LR" if nom == "LR_solo_BSQ" else nom
    met, p, pred = fila(base, cols, dev, te)
    lo, hi = boot_auc(y[te], p)
    met["AUC_IC95_inf"], met["AUC_IC95_sup"] = lo, hi
    filas.append(dict(conjunto="prueba", modelo=nom, **met))
    probs_test[nom] = p
# --- Regla fija BSQ >= 111 en prueba
b = d["bsq_total"].values[te]
pred = (b >= 111).astype(int)
met = m.metricas(y[te], b.astype(float), pred)
met["umbral"] = 111
lo, hi = boot_auc(y[te], b.astype(float))
met["AUC_IC95_inf"], met["AUC_IC95_sup"] = lo, hi
filas.append(dict(conjunto="prueba", modelo="BSQ>=111 (corte fijo)", **met))
res = pd.DataFrame(filas)
res.to_csv(out / "resultados_division.csv", index=False)
cols_show = [
    "conjunto",
    "modelo",
    "AUC-ROC",
    "Sensibilidad",
    "Especificidad",
    "VPP (precisión)",
    "VPN",
    "F1",
    "Exactitud",
    "umbral",
]
print(res[cols_show].round(3).to_string(index=False))
print(
    res[res.conjunto == "prueba"][["modelo", "AUC-ROC", "AUC_IC95_inf", "AUC_IC95_sup"]].round(3).to_string(index=False)
)

# --- Modelo final del prototipo: SVM (definido en el diseno) ajustado con desarrollo (97)
nombre = "SVM"
gs = m.GridSearchCV(
    m.armar(nombre, feats, "smote"),
    m.GRIDS[nombre],
    cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
    scoring="roc_auc",
).fit(X.iloc[dev], y[dev])
final = gs.best_estimator_
tun = m.TunedThresholdClassifierCV(
    m.GridSearchCV(m.armar(nombre, feats, "smote"), m.GRIDS[nombre], cv=m.cv_interna(), scoring="roc_auc"),
    scoring="balanced_accuracy",
    cv=m.cv_interna(),
    refit=True,
).fit(X.iloc[dev], y[dev])
t_alto = float(tun.best_threshold_)
pm = cross_val_predict(
    clone(final), X.iloc[dev], y[dev], cv=StratifiedKFold(5, shuffle=True, random_state=SEED), method="predict_proba"
)[:, 1]
orden = np.sort(np.unique(pm))
t_bajo = float(max([t for t in orden if ((pm >= t) & (y[dev] == 1)).sum() / y[dev].sum() >= 0.90] or [0.0]))
t_bajo = min(t_bajo, t_alto)
import shap

Xs = final.named_steps["sc"].transform(pd.DataFrame(final.named_steps["imp"].transform(X.iloc[dev]), columns=feats))
fondo = np.asarray(shap.kmeans(Xs, 15).data)
joblib.dump(
    dict(
        modelo=final,
        features=feats,
        umbral_alto=t_alto,
        umbral_bajo=t_bajo,
        nombre=nombre,
        etiquetas=m.ETQ,
        fondo_shap=fondo,
    ),
    out / "modelo_final.joblib",
)
json.dump(
    dict(
        mejor_modelo=nombre,
        hiperparametros_finales={k: str(v) for k, v in gs.best_params_.items()},
        umbral_alto=t_alto,
        umbral_bajo=t_bajo,
        predictores=feats,
        division=resumen,
        semilla=SEED,
        desbalance="smote",
    ),
    open(out / "configuracion_final.json", "w"),
    indent=2,
    ensure_ascii=False,
)
print("Modelo final SVM:", gs.best_params_, "umbrales", round(t_alto, 3), round(t_bajo, 3))
# Entrada del prototipo: los 25 casos de prueba (sin etiqueta)
d.iloc[te][["id"] + feats].to_csv(out / "casos_prueba_entrada.csv", index=False)
d.iloc[te][["id", "eat26_total", "eat_positivo"]].to_csv(out / "casos_prueba_verdad.csv", index=False)
pd.DataFrame(
    {
        "id": d["id"].iloc[idx],
        "conjunto": np.where(np.isin(idx, tr), "entrenamiento", np.where(np.isin(idx, va), "validacion", "prueba")),
    }
).to_csv(out / "asignacion_conjuntos.csv", index=False)
