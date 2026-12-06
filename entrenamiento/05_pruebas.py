#!/usr/bin/env python3
"""
05_pruebas.py - Pruebas del modelo y del prototipo (Cap. IV, 4.2.4).

USO:  python3 05_pruebas.py --datos ../salidas/datos_limpios.csv --modelo ../salidas/modelo/modelo_final.joblib --salida ../salidas/pruebas

Cada prueba declara qué se espera y si se cumplió. Resultados: pruebas_prototipo.csv,
tiempos_y_tamano.csv, curva_bsq.csv y figura_pruebas.png. Los tiempos dependen del computador
(se reporta media y desviación de varias repeticiones); lo demás es determinista (semilla 42).
"""

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
from utils_modelo import SVCSigmoide  # noqa: F401  (necesaria para cargar el modelo)


def cargar(nombre):
    sp = importlib.util.spec_from_file_location(nombre, AQUI / f"{nombre}.py")
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def figura(out, bsq, pc, t, t_alto, t_bajo):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 11})
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 4.4))
    ax[0].plot(bsq, pc, color="black", lw=2)
    ax[0].axhline(t_alto, color="black", ls="--", lw=1)
    ax[0].axhline(t_bajo, color="gray", ls=":", lw=1.2)
    ax[0].text(100, t_alto + 0.015, f"banda alta (p ≥ {t_alto:.3f})", fontsize=10)
    ax[0].text(100, t_bajo - 0.045, f"banda baja (p < {t_bajo:.3f})", fontsize=10, color="dimgray")
    ax[0].set_xlabel("Puntaje BSQ (resto en la mediana)")
    ax[0].set_ylabel("Probabilidad estimada")
    ax[0].set_title("Prueba P5: respuesta al BSQ", fontsize=12)
    tt = t.iloc[:5]
    ax[1].barh(
        range(len(tt)),
        tt.media_s * 1000,
        xerr=tt.de_s.fillna(0) * 1000,
        color="lightgray",
        edgecolor="black",
        capsize=3,
    )
    ax[1].set_yticks(range(len(tt)))
    ax[1].set_yticklabels(
        ["Carga del\nmodelo", "122 estudiantes\n(lote)", "1 estudiante", "SHAP\n1 estudiante", "SHAP\n20 estudiantes"],
        fontsize=10,
    )
    ax[1].set_xscale("log")
    ax[1].set_xlabel("Tiempo (milisegundos, escala logarítmica)")
    ax[1].set_title("Tiempos de respuesta", fontsize=12)
    ax[1].invert_yaxis()
    for s_ in ("top", "right"):
        ax[0].spines[s_].set_visible(False)
        ax[1].spines[s_].set_visible(False)
    plt.tight_layout()
    plt.savefig(out / "figura_pruebas.png", dpi=170)
    plt.close()


def main(a):
    import warnings

    warnings.filterwarnings("ignore")
    out = Path(a.salida)
    out.mkdir(parents=True, exist_ok=True)
    if a.solo_figura:  # vuelve a dibujar la figura con los CSV ya guardados (sin repetir las pruebas ni los tiempos)
        obj = joblib.load(a.modelo)
        c = pd.read_csv(out / "curva_bsq.csv")
        figura(
            out,
            c.bsq_total.values,
            c.probabilidad.values,
            pd.read_csv(out / "tiempos_y_tamano.csv"),
            obj["umbral_alto"],
            obj["umbral_bajo"],
        )
        return
    proto, mod = cargar("04_prototipo"), cargar("03_modelo")
    d = pd.read_csv(a.datos)
    obj = joblib.load(a.modelo)
    final, feats = obj["modelo"], obj["features"]
    t_alto, t_bajo = obj["umbral_alto"], obj["umbral_bajo"]
    X = d[feats]
    res = []

    def prueba(codigo, nombre, esperado, obtenido, ok):
        res.append(
            dict(
                codigo=codigo,
                prueba=nombre,
                esperado=esperado,
                obtenido=obtenido,
                resultado="Cumple" if ok else "No cumple",
            )
        )

    # P1 carga
    prueba(
        "P1",
        "El modelo guardado se carga y declara los 7 predictores",
        "7 predictores, SVM",
        f"{len(feats)} predictores, {obj['nombre']}",
        len(feats) == 7 and obj["nombre"] == "SVM",
    )
    # P2 salida completa
    p = final.predict_proba(X)[:, 1]
    prueba(
        "P2",
        "El modelo entrega una probabilidad válida para cada estudiante",
        "122 valores entre 0 y 1",
        f"{len(p)} valores, mín {p.min():.3f}, máx {p.max():.3f}",
        len(p) == len(d) and ((p >= 0) & (p <= 1)).all(),
    )
    # P3 coherencia de bandas
    banda = np.where(p >= t_alto, "alta", np.where(p < t_bajo, "baja", "intermedia"))
    ok = all((b == "alta") == (x >= t_alto) and (b == "baja") == (x < t_bajo) for b, x in zip(banda, p))
    prueba(
        "P3",
        "La banda asignada coincide con los puntos de corte",
        f"alta si p ≥ {t_alto:.3f}; baja si p < {t_bajo:.3f}",
        f"baja {int((banda == 'baja').sum())}, intermedia {int((banda == 'intermedia').sum())}, alta {int((banda == 'alta').sum())}",
        ok,
    )
    # P4 perfiles sintéticos
    base = X.median()
    bajo, alto = base.copy(), base.copy()
    bajo[["bsq_total", "dass_D", "dass_A", "dass_S"]] = [40, 0, 0, 0]
    alto[["bsq_total", "dass_D", "dass_A", "dass_S"]] = [150, 24, 20, 24]
    pb, pa = final.predict_proba(pd.DataFrame([bajo, alto])[feats])[:, 1]
    prueba(
        "P4",
        "Un perfil de síntomas bajos recibe menos riesgo que uno de síntomas altos",
        "p(bajo) < p(alto)",
        f"p(bajo) = {pb:.3f} ({'baja' if pb < t_bajo else 'otra'}); p(alto) = {pa:.3f} ({'alta' if pa >= t_alto else 'otra'})",
        pb < pa,
    )
    # P5 monotonía en BSQ
    bsq = np.arange(34, 205, 2)
    g = pd.DataFrame([base] * len(bsq))
    g["bsq_total"] = bsq
    pc = final.predict_proba(g[feats])[:, 1]
    pd.DataFrame(dict(bsq_total=bsq, probabilidad=pc)).to_csv(out / "curva_bsq.csv", index=False)
    prueba(
        "P5",
        "Al subir solo el BSQ la probabilidad no disminuye",
        "curva no decreciente",
        f"{int((np.diff(pc) >= -1e-9).sum())} de {len(pc) - 1} incrementos no negativos (p de {pc[0]:.3f} a {pc[-1]:.3f})",
        bool((np.diff(pc) >= -1e-9).all()),
    )
    # P6 dato faltante
    xm = X.iloc[[0]].copy()
    xm["imc"] = np.nan
    try:
        pm = final.predict_proba(xm)[:, 1][0]
        ok6 = 0 <= pm <= 1
        ob = f"p = {pm:.3f} con IMC vacío (imputado con la mediana)"
    except Exception as e:  # pragma: no cover
        ok6, ob = False, f"error: {e}"
    prueba("P6", "Un dato faltante no detiene el cálculo", "probabilidad válida", ob, ok6)
    # P7 reproducibilidad
    p2 = joblib.load(a.modelo)["modelo"].predict_proba(X)[:, 1]
    prueba(
        "P7",
        "Dos ejecuciones con el mismo modelo dan el mismo resultado",
        "diferencia máxima = 0",
        f"diferencia máxima = {np.abs(p - p2).max():.2e}",
        np.allclose(p, p2, atol=0),
    )
    cfg = {"clf__C": float(obj["modelo"].named_steps["clf"].C), "clf__gamma": obj["modelo"].named_steps["clf"].gamma}
    re = mod.armar("SVM", feats, "smote")
    re.set_params(**cfg)
    re.fit(X, d["eat_positivo"].values)
    p3 = re.predict_proba(X)[:, 1]
    prueba(
        "P8",
        "Reentrenar con los mismos datos, parámetros y semilla reproduce el modelo",
        "diferencia máxima < 1e-9",
        f"diferencia máxima = {np.abs(p - p3).max():.2e}",
        np.abs(p - p3).max() < 1e-9,
    )
    # P9 prototipo completo (CSV)
    r = out / "reporte_prueba.csv"
    import subprocess

    sub = subprocess.run(
        [
            sys.executable,
            "-W",
            "ignore",
            str(AQUI / "04_prototipo.py"),
            "--modelo",
            a.modelo,
            "--entrada",
            a.datos,
            "--salida",
            str(r),
        ],
        capture_output=True,
        text=True,
    )
    rp = pd.read_csv(r) if r.exists() else pd.DataFrame()
    ok9 = (
        sub.returncode == 0
        and len(rp) == len(d)
        and rp[["factor_1", "factor_2", "factor_3"]].notna().all().all()
        and set(rp.banda) <= {"baja", "intermedia", "alta"}
    )
    prueba(
        "P9",
        "El prototipo procesa el archivo completo y entrega probabilidad, banda y 3 factores por estudiante",
        "122 filas completas",
        f"{len(rp)} filas, bandas {sorted(set(rp.banda)) if len(rp) else '-'}",
        ok9,
    )
    pd.DataFrame(res).to_csv(out / "pruebas_prototipo.csv", index=False, encoding="utf-8-sig")

    # ---- Tiempos y tamaño (media ± DE de repeticiones) ----
    filas = []

    def medir(f, n):
        f()  # calentamiento: la primera llamada incluye cargas internas y se descarta
        t = []
        for _ in range(n):
            t0 = time.perf_counter()
            f()
            t.append(time.perf_counter() - t0)
        return np.mean(t), np.std(t, ddof=1)

    m, s = medir(lambda: joblib.load(a.modelo), 10)
    filas.append(("Carga del modelo guardado", m, s, 10))
    m, s = medir(lambda: final.predict_proba(X), 20)
    filas.append(("Probabilidad de los 122 estudiantes (lote)", m, s, 20))
    un = X.iloc[[0]]
    m, s = medir(lambda: final.predict_proba(un), 50)
    filas.append(("Probabilidad de 1 estudiante", m, s, 50))
    m, s = medir(lambda: proto.contribuciones(final, un, feats, obj.get("fondo_shap")), 10)
    filas.append(("Explicación SHAP de 1 estudiante", m, s, 10))
    lote = X.iloc[:20]
    m, s = medir(lambda: proto.contribuciones(final, lote, feats, obj.get("fondo_shap")), 3)
    filas.append(("Explicación SHAP de 20 estudiantes", m, s, 3))
    y = d["eat_positivo"].values
    for nombre, hp in [
        ("LR", {"clf__C": 0.1}),
        ("RF", {"clf__max_depth": 3, "clf__min_samples_leaf": 5}),
        ("XGB", {"clf__max_depth": 2, "clf__learning_rate": 0.05}),
        ("SVM", cfg),
    ]:

        def ajustar(nombre=nombre, hp=hp):
            pp = mod.armar(nombre, feats, "smote")
            pp.set_params(**hp)
            pp.fit(X, y)

        m, s = medir(ajustar, 5)
        filas.append((f"Entrenamiento final de {nombre} con los 122 casos", m, s, 5))
    t = pd.DataFrame(filas, columns=["medida", "media_s", "de_s", "repeticiones"])
    clf = final.named_steps["clf"]
    nsv = int(clf.n_support_.sum()) if hasattr(clf, "n_support_") else np.nan
    t.loc[len(t)] = ["Tamaño del archivo del modelo (KB)", Path(a.modelo).stat().st_size / 1024, np.nan, 1]
    t.loc[len(t)] = ["Vectores de soporte del modelo final (entrenamiento tras SMOTENC)", nsv, np.nan, 1]
    t.to_csv(out / "tiempos_y_tamano.csv", index=False, encoding="utf-8-sig")

    figura(out, bsq, pc, t, t_alto, t_bajo)
    print(pd.DataFrame(res)[["codigo", "resultado", "obtenido"]].to_string(index=False))
    print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", default="../salidas/datos_limpios.csv")
    ap.add_argument("--modelo", default="../salidas/modelo/modelo_final.joblib")
    ap.add_argument("--salida", default="../salidas/pruebas")
    ap.add_argument("--solo-figura", action="store_true")
    main(ap.parse_args())
