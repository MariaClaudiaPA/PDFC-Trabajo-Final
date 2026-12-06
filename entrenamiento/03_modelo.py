#!/usr/bin/env python3
"""
03_modelo.py - Propuesta de modelo: entrenamiento, validación anidada, SHAP.
Tesis: Detección temprana de TCA mediante aprendizaje automático (UCSM, 2026).

USO (resultado principal):
    python3 03_modelo.py --datos ../salidas/datos_limpios.csv --salida ../salidas/modelo
Sensibilidad:
    --conjunto extendido         añade edad, convivencia, trabajo, deporte, sueño, redes
    --desbalance peso            class_weight='balanced' en lugar de SMOTENC
    --repeticiones 10            más repeticiones de la validación cruzada

DISEÑO (justificado en el documento "Propuesta del modelo"):
  objetivo     = EAT-26 >= 20 (columna eat_positivo)
  predictores  = SIN ningún ítem del EAT-26 (evita fuga de información/circularidad)
  validación   = CV estratificada 5 pliegues x R repeticiones (externa) +
                 CV 3 pliegues (interna) para hiperparámetros y umbral (Youden)
  desbalance   = SMOTENC SOLO sobre los datos de entrenamiento de cada pliegue
  semilla      = 42 en todo (particiones, SMOTE, modelos, bootstrap)
"""

import argparse
import json
import platform
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE, SMOTENC
from imblearn.pipeline import Pipeline
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, TunedThresholdClassifierCV
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils_modelo import SVCSigmoide  # noqa: E402

warnings.filterwarnings("ignore")
SEED = 42
PRIMARIO = ["bsq_total", "dass_D", "dass_A", "dass_S", "anio", "imc", "sexo"]
EXTRA = ["edad", "vive_solo", "trabaja", "deporte", "horas_sueno", "horas_redes"]
CATEG = {"sexo", "vive_solo", "trabaja", "deporte"}
ETQ = {
    "bsq_total": "Insatisfacción corporal (BSQ)",
    "dass_D": "Depresión (DASS-21)",
    "dass_A": "Ansiedad (DASS-21)",
    "dass_S": "Estrés (DASS-21)",
    "anio": "Año académico",
    "imc": "IMC",
    "sexo": "Sexo (1 = mujer)",
    "edad": "Edad",
    "vive_solo": "Vive solo(a)",
    "trabaja": "Trabaja",
    "deporte": "Practica deporte",
    "horas_sueno": "Horas de sueño",
    "horas_redes": "Horas en redes",
}

GRIDS = {
    "LR": {"clf__C": [0.01, 0.1, 1, 10]},
    "RF": {"clf__max_depth": [3, None], "clf__min_samples_leaf": [1, 3, 5]},
    "XGB": {"clf__max_depth": [2, 3], "clf__learning_rate": [0.05, 0.1]},
    "SVM": {"clf__C": [0.1, 1, 10], "clf__gamma": ["scale", 0.01]},
}


def clasificador(nombre, desbalance):
    peso = "balanced" if desbalance == "peso" else None
    if nombre == "LR":
        return LogisticRegression(max_iter=2000, class_weight=peso, random_state=SEED)
    if nombre == "RF":
        return RandomForestClassifier(n_estimators=200, class_weight=peso, random_state=SEED, n_jobs=1)
    if nombre == "XGB":
        return XGBClassifier(
            n_estimators=100,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            tree_method="hist",
            random_state=SEED,
            n_jobs=1,
            verbosity=0,
        )
    if nombre == "SVM":
        return SVCSigmoide(kernel="rbf", class_weight=peso, random_state=SEED)
    raise ValueError(nombre)


def armar(nombre, feats, desbalance):
    cat = [i for i, f in enumerate(feats) if f in CATEG]
    pasos = [("imp", SimpleImputer(strategy="median"))]
    if desbalance == "smote":
        pasos.append(("os", SMOTENC(categorical_features=cat, random_state=SEED) if cat else SMOTE(random_state=SEED)))
    if nombre in ("LR", "SVM"):
        pasos.append(("sc", StandardScaler()))
    pasos.append(("clf", clasificador(nombre, desbalance)))
    return Pipeline(pasos)


def cv_interna():
    return StratifiedKFold(3, shuffle=True, random_state=SEED)


def ajustar_pliegue(nombre, feats, desbalance, X, y, tr, te):
    base = armar(nombre, feats, desbalance)
    gs = GridSearchCV(base, GRIDS[nombre], cv=cv_interna(), scoring="roc_auc", n_jobs=1)
    tun = TunedThresholdClassifierCV(
        gs, scoring="balanced_accuracy", cv=cv_interna(), refit=True, store_cv_results=False
    )
    tun.fit(X.iloc[tr], y[tr])
    p = tun.predict_proba(X.iloc[te])[:, 1]
    pred = (p >= tun.best_threshold_).astype(int)
    return (
        te,
        p,
        pred,
        tun.best_threshold_,
        tun.estimator_.best_params_ if hasattr(tun.estimator_, "best_params_") else {},
    )


def metricas(y, p, pred):
    tp = ((pred == 1) & (y == 1)).sum()
    tn = ((pred == 0) & (y == 0)).sum()
    fp = ((pred == 1) & (y == 0)).sum()
    fn = ((pred == 0) & (y == 1)).sum()
    d = lambda a, b: a / b if b else np.nan
    return {
        "AUC-ROC": roc_auc_score(y, p),
        "AUC-PR": average_precision_score(y, p),
        "Brier": brier_score_loss(y, np.clip(p, 0, 1)),
        "Exactitud": (tp + tn) / len(y),
        "Exactitud balanceada": balanced_accuracy_score(y, pred),
        "Sensibilidad": d(tp, tp + fn),
        "Especificidad": d(tn, tn + fp),
        "VPP (precisión)": d(tp, tp + fp),
        "VPN": d(tn, tn + fn),
        "F1": f1_score(y, pred),
        "MCC": matthews_corrcoef(y, pred),
    }


def evaluar(nombre, X, y, feats, desbalance, R, K, n_jobs):
    tareas = []
    for r in range(R):
        skf = StratifiedKFold(K, shuffle=True, random_state=SEED + r)
        for tr, te in skf.split(X, y):
            tareas.append((r, tr, te))
    res = Parallel(n_jobs=n_jobs)(
        delayed(ajustar_pliegue)(nombre, feats, desbalance, X, y, tr, te) for _, tr, te in tareas
    )
    P = np.full((R, len(y)), np.nan)
    Y = np.full((R, len(y)), np.nan)
    thr, hp = [], []
    for (r, _, _), (te, p, pred, t, bp) in zip(tareas, res):
        P[r, te] = p
        Y[r, te] = pred
        thr.append(t)
        hp.append(json.dumps(bp, default=str))
    return P, Y, thr, hp


def main(a):
    out = Path(a.salida)
    out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(a.datos)
    feats = PRIMARIO + (EXTRA if a.conjunto == "extendido" else [])
    X, y = d[feats].copy(), d["eat_positivo"].values.astype(int)
    print(f"n={len(y)}, positivos={y.sum()} ({100 * y.mean():.1f} %), predictores={len(feats)}")
    modelos = a.modelos.split(",")
    P, Y, THR, HP = {}, {}, {}, {}

    for m in modelos:
        print("Evaluando", m, flush=True)
        P[m], Y[m], THR[m], HP[m] = evaluar(m, X, y, feats, a.desbalance, a.repeticiones, 5, a.n_jobs)
    # Modelo mínimo: solo BSQ
    P["LR_solo_BSQ"], Y["LR_solo_BSQ"], THR["LR_solo_BSQ"], HP["LR_solo_BSQ"] = evaluar(
        "LR", d[["bsq_total"]], y, ["bsq_total"], a.desbalance, a.repeticiones, 5, a.n_jobs
    )
    # Línea base de cribado de un solo instrumento: BSQ >= 111 (preocupación moderada o marcada)
    score = d["bsq_total"].values.astype(float)
    P["BSQ>=111 (corte fijo)"] = np.tile(score, (a.repeticiones, 1))
    Y["BSQ>=111 (corte fijo)"] = np.tile((score >= 111).astype(float), (a.repeticiones, 1))
    nombres = list(P)

    # ---------- métricas + IC bootstrap por sujetos (misma remuestra para todos) ----------
    rng = np.random.default_rng(SEED)
    puntual = {m: pd.DataFrame([metricas(y, P[m][r], Y[m][r]) for r in range(a.repeticiones)]).mean() for m in nombres}
    B = 1000
    boot = {m: [] for m in nombres}
    for _ in range(B):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        for m in nombres:
            boot[m].append(
                pd.DataFrame([metricas(y[idx], P[m][r][idx], Y[m][r][idx]) for r in range(a.repeticiones)]).mean()
            )
    filas = []
    for m in nombres:
        bm = pd.DataFrame(boot[m])
        for k in puntual[m].index:
            filas.append((m, k, puntual[m][k], bm[k].quantile(0.025), bm[k].quantile(0.975)))
    tab = pd.DataFrame(filas, columns=["modelo", "metrica", "media", "IC95_inf", "IC95_sup"])
    # El corte fijo de BSQ no produce probabilidades: Brier no aplica
    tab.loc[tab.modelo.str.startswith("BSQ>=111") & (tab.metrica == "Brier"), ["media", "IC95_inf", "IC95_sup"]] = (
        np.nan
    )
    tab.to_csv(out / "resultados_validacion.csv", index=False)
    piv = tab.assign(
        v=lambda t: (
            t.media.round(3).astype(str)
            + " ["
            + t.IC95_inf.round(3).astype(str)
            + "–"
            + t.IC95_sup.round(3).astype(str)
            + "]"
        )
    ).pivot(index="modelo", columns="metrica", values="v")
    print("\n", piv[["AUC-ROC", "AUC-PR", "Sensibilidad", "Especificidad", "F1", "Brier"]].to_string())

    # Diferencias de AUC frente al modelo mínimo (misma remuestra) -> ¿aportan algo los demás predictores?
    dif = []
    ref = "LR_solo_BSQ"
    for m in modelos:
        dd = np.array([x["AUC-ROC"] for x in boot[m]]) - np.array([x["AUC-ROC"] for x in boot[ref]])
        dif.append(
            (m, puntual[m]["AUC-ROC"] - puntual[ref]["AUC-ROC"], np.percentile(dd, 2.5), np.percentile(dd, 97.5))
        )
    pd.DataFrame(dif, columns=["modelo", "dAUC_vs_solo_BSQ", "IC95_inf", "IC95_sup"]).to_csv(
        out / "diferencia_AUC_vs_BSQ.csv", index=False
    )
    print(
        "\nΔAUC vs LR_solo_BSQ:\n",
        pd.DataFrame(dif, columns=["modelo", "dAUC", "inf", "sup"]).round(3).to_string(index=False),
    )

    pd.DataFrame({"id": d["id"], "y": y, **{m: P[m].mean(axis=0) for m in nombres}}).to_csv(
        out / "predicciones_fuera_de_muestra.csv", index=False
    )
    pd.DataFrame([(m, h) for m in modelos for h in HP[m]], columns=["modelo", "hiperparametros_pliegue"]).groupby(
        ["modelo", "hiperparametros_pliegue"]
    ).size().rename("veces_elegido").reset_index().to_csv(out / "hiperparametros_elegidos.csv", index=False)

    # ---------- modelo final + umbrales + SHAP (mejor AUC) ----------
    mejor = max(modelos, key=lambda m: puntual[m]["AUC-ROC"])
    print("\nMejor modelo por AUC-ROC:", mejor)
    gs = GridSearchCV(
        armar(mejor, feats, a.desbalance),
        GRIDS[mejor],
        cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
        scoring="roc_auc",
    ).fit(X, y)
    final = gs.best_estimator_
    pm = P[mejor].mean(axis=0)
    t_alto = float(np.median(THR[mejor]))
    orden = np.sort(np.unique(pm))
    t_bajo = float(max([t for t in orden if ((pm >= t) & (y == 1)).sum() / y.sum() >= 0.90] or [0.0]))
    t_bajo = min(t_bajo, t_alto)
    fondo = None
    if mejor == "SVM":  # resumen de los datos de entrenamiento (escalados) que usa Kernel SHAP en el prototipo
        import shap as _shap

        _Xs = final.named_steps["sc"].transform(pd.DataFrame(final.named_steps["imp"].transform(X), columns=feats))
        fondo = np.asarray(_shap.kmeans(_Xs, 15).data)
    joblib.dump(
        dict(
            modelo=final,
            features=feats,
            umbral_alto=t_alto,
            umbral_bajo=t_bajo,
            nombre=mejor,
            etiquetas=ETQ,
            fondo_shap=fondo,
        ),
        out / "modelo_final.joblib",
    )
    json.dump(
        dict(
            mejor_modelo=mejor,
            hiperparametros_finales={k: str(v) for k, v in gs.best_params_.items()},
            umbral_alto_youden=t_alto,
            umbral_bajo_sens90=t_bajo,
            predictores=feats,
            n=int(len(y)),
            positivos=int(y.sum()),
            semilla=SEED,
            desbalance=a.desbalance,
            repeticiones=a.repeticiones,
            python=platform.python_version(),
        ),
        open(out / "configuracion_final.json", "w"),
        indent=2,
        ensure_ascii=False,
    )

    import matplotlib
    import shap

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    Xi = pd.DataFrame(final.named_steps["imp"].transform(X), columns=feats)
    clf = final.named_steps["clf"]
    if "sc" in final.named_steps:
        Xin = final.named_steps["sc"].transform(Xi)
        if mejor == "LR":
            sv = shap.LinearExplainer(clf, Xin).shap_values(Xin)
        else:
            bg = shap.kmeans(Xin, 15)
            sv = shap.KernelExplainer(lambda z: clf.predict_proba(z)[:, 1], bg).shap_values(Xin, nsamples=300)
    else:
        sv = shap.TreeExplainer(clf).shap_values(Xi)
        if isinstance(sv, list):
            sv = sv[1]
        elif np.ndim(sv) == 3:
            sv = sv[:, :, 1]
    sv = np.asarray(sv)
    imp = pd.DataFrame({"variable": [ETQ[f] for f in feats], "SHAP_abs_medio": np.abs(sv).mean(axis=0)}).sort_values(
        "SHAP_abs_medio", ascending=False
    )
    imp.to_csv(out / "shap_importancia_global.csv", index=False)
    pd.DataFrame(sv, columns=feats).assign(id=d["id"]).to_csv(out / "shap_valores_por_caso.csv", index=False)
    print("\nImportancia SHAP global:\n", imp.round(3).to_string(index=False))
    shap.summary_plot(sv, Xi.rename(columns=ETQ), show=False)
    plt.tight_layout()
    plt.savefig(out / "shap_resumen.png", dpi=160)
    plt.close()

    with open(out / "entorno.txt", "w") as f:
        import imblearn
        import numpy
        import pandas
        import scipy
        import sklearn
        import xgboost

        f.write(
            f"python {platform.python_version()}\nscikit-learn {sklearn.__version__}\nxgboost {xgboost.__version__}\n"
            f"imbalanced-learn {imblearn.__version__}\nshap {shap.__version__}\npandas {pandas.__version__}\n"
            f"numpy {numpy.__version__}\nscipy {scipy.__version__}\n"
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", required=True)
    ap.add_argument("--salida", default="../salidas/modelo")
    ap.add_argument("--conjunto", choices=["primario", "extendido"], default="primario")
    ap.add_argument("--desbalance", choices=["smote", "peso"], default="smote")
    ap.add_argument("--repeticiones", type=int, default=5)
    ap.add_argument("--modelos", default="LR,RF,XGB,SVM")
    ap.add_argument("--n_jobs", type=int, default=2)
    main(ap.parse_args())
