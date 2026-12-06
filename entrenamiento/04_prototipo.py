#!/usr/bin/env python3
"""
04_prototipo.py - Prototipo: aplica el modelo guardado a respuestas anonimizadas y
entrega, por persona, la probabilidad de cribado EAT-26 positivo, una banda de
probabilidad y los 3 factores que más contribuyeron.

USO
    python3 04_prototipo.py --entrada ../salidas/datos_limpios.csv --salida ../salidas/reporte_prototipo.csv

ALCANCE (coherente con 1.7.2 de la tesis): herramienta de INVESTIGACIÓN sobre datos
anónimos. No emite diagnóstico ni envía alertas a personas. La banda
(baja / intermedia / alta) NO es el nivel bajo/medio/alto definido con el EAT-26 + Parte B.

Entrada: CSV con id (opcional) y las columnas de predictores del modelo
(bsq_total, dass_D, dass_A, dass_S, anio, imc, sexo).
Explicación: regresión logística -> coeficiente x valor estandarizado (equivale a SHAP
lineal con predictores independientes); árboles -> shap.TreeExplainer; SVM -> Kernel SHAP.
"""

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils_modelo import SVCSigmoide  # noqa: E402,F401  (necesaria para cargar el modelo guardado)


def contribuciones(final, X, feats, fondo=None):
    imp = final.named_steps["imp"]
    Xi = pd.DataFrame(imp.transform(X), columns=feats)
    clf = final.named_steps["clf"]
    if "sc" in final.named_steps:
        Xs = final.named_steps["sc"].transform(Xi)
        if hasattr(clf, "coef_"):
            return clf.coef_[0] * Xs  # log-odds por variable
        import shap

        sv = shap.KernelExplainer(lambda z: clf.predict_proba(z)[:, 1], fondo).shap_values(Xs, nsamples=300)
        return np.asarray(sv)
    import shap

    sv = shap.TreeExplainer(clf).shap_values(Xi)
    if isinstance(sv, list):
        sv = sv[1]
    elif np.ndim(sv) == 3:
        sv = sv[:, :, 1]
    return np.asarray(sv)


def main(a):
    obj = joblib.load(a.modelo)
    final, feats, t_alto, t_bajo, etq = (
        obj["modelo"],
        obj["features"],
        obj["umbral_alto"],
        obj["umbral_bajo"],
        obj["etiquetas"],
    )
    d = pd.read_csv(a.entrada)
    faltan = [f for f in feats if f not in d.columns]
    if faltan:
        raise SystemExit(f"Faltan columnas: {faltan}")
    X = d[feats]
    p = final.predict_proba(X)[:, 1]
    C = contribuciones(final, X, feats, obj.get("fondo_shap"))
    filas = []
    for i in range(len(d)):
        orden = np.argsort(-np.abs(C[i]))[:3]
        tops = [f"{etq[feats[j]]} ({'sube' if C[i, j] > 0 else 'baja'} el riesgo)" for j in orden]
        banda = "alta" if p[i] >= t_alto else ("baja" if p[i] < t_bajo else "intermedia")
        filas.append(
            dict(
                id=d["id"].iloc[i] if "id" in d else i + 1,
                probabilidad=round(float(p[i]), 3),
                banda=banda,
                factor_1=tops[0],
                factor_2=tops[1],
                factor_3=tops[2],
            )
        )
    r = pd.DataFrame(filas)
    Path(a.salida).parent.mkdir(parents=True, exist_ok=True)
    r.to_csv(a.salida, index=False, encoding="utf-8")
    print(f"Modelo: {obj['nombre']} | umbral alto={t_alto:.3f} | umbral bajo={t_bajo:.3f}")
    print(r.banda.value_counts().to_string())
    print(r.head(8).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", default="../salidas/modelo/modelo_final.joblib")
    ap.add_argument("--entrada", required=True)
    ap.add_argument("--salida", default="../salidas/reporte_prototipo.csv")
    main(ap.parse_args())
