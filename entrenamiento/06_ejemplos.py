#!/usr/bin/env python3
"""06_ejemplos.py - Ingresa 25 estudiantes sintéticos (datos de pruebas) al prototipo y mide cuánto tarda en responder cada uno.
USO: python3 06_ejemplos.py --modelo ../salidas/modelo/modelo_final.joblib --salida ../salidas/pruebas"""

import argparse
import importlib.util
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
from utils_modelo import SVCSigmoide  # noqa

sp = importlib.util.spec_from_file_location("p4", AQUI / "04_prototipo.py")
proto = importlib.util.module_from_spec(sp)
sp.loader.exec_module(proto)


def sinteticos(n=25, semilla=42):
    """Genera n estudiantes sintéticos (no son personas reales): el BSQ recorre todo su rango, la depresión, la ansiedad
    y el estrés lo acompañan con ruido (valores pares, como en el DASS-21 x 2), y el año, el IMC y el sexo se sortean."""
    rng = np.random.default_rng(semilla)
    bsq = np.clip(np.linspace(35, 185, n) + rng.integers(-4, 5, n), 34, 204).round().astype(int)
    nivel = (bsq - 35) / 150
    dass = lambda m: (2 * np.round(np.clip(nivel * m + rng.normal(0, 4, n), 0, 42) / 2)).astype(int)
    return pd.DataFrame(
        dict(
            id=[f"Sintético {i + 1:02d}" for i in range(n)],
            bsq_total=bsq,
            dass_D=dass(30),
            dass_A=dass(28),
            dass_S=dass(32),
            anio=rng.integers(1, 6, n),
            imc=np.clip(rng.normal(23.9, 3.8, n), 17, 38).round(1),
            sexo=rng.binomial(1, 0.5, n),
        )
    )  # sexo: 0 = hombre, 1 = mujer


def figuras(r, obj, out):
    ta, tb = obj["umbral_alto"], obj["umbral_bajo"]
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {"font.family": ["Calibri", "Carlito", "DejaVu Sans"], "font.size": 10}
    )  # Calibri 10 pt, blanco y negro
    corto = {
        "Insatisfacción corporal (BSQ)": "BSQ",
        "Depresión (DASS-21)": "Depresión",
        "Ansiedad (DASS-21)": "Ansiedad",
        "Estrés (DASS-21)": "Estrés",
        "Año académico": "Año",
        "IMC": "IMC",
        "Sexo (1 = mujer)": "Sexo",
    }

    def principal(s):
        nom, sig = s.split("; ")[0].rsplit(" (", 1)
        return corto.get(nom, nom) + (" ▲" if sig.startswith("sube") else " ▼")

    n = len(r)
    # Figura A: datos ingresados -> respuesta del prototipo (▲ sube el riesgo, ▼ lo baja)
    fig, ax = plt.subplots(figsize=(6.0, 0.215 * (n + 1) + 0.1))
    ax.axis("off")
    cols = ["Caso", "BSQ", "D", "A", "E", "Año", "IMC", "Sexo", "Prob.", "Banda", "Factor principal", "ms"]
    cel = [
        [
            r.id[i].replace("Sintético ", "S"),
            int(r.bsq_total[i]),
            int(r.dass_D[i]),
            int(r.dass_A[i]),
            int(r.dass_S[i]),
            int(r.anio[i]),
            f"{r.imc[i]:.1f}".replace(".", ","),
            "M" if r.sexo[i] else "H",
            f"{r.probabilidad[i]:.2f}".replace(".", ","),
            r.banda[i],
            principal(r.factores[i]),
            f"{r.t_total_ms[i]:.0f}",
        ]
        for i in range(n)
    ]
    tb_ = ax.table(
        cellText=cel,
        colLabels=cols,
        loc="center",
        cellLoc="center",
        bbox=[0, 0, 1, 1],
        colWidths=[0.06, 0.06, 0.045, 0.045, 0.045, 0.055, 0.07, 0.06, 0.07, 0.135, 0.2, 0.055],
    )
    tb_.auto_set_font_size(False)
    tb_.set_fontsize(10)
    for (i, j), c in tb_.get_celld().items():
        c.set_edgecolor("black")
        c.set_linewidth(0.5)
        if i == 0:
            c.set_facecolor("#d9d9d9")
            c.set_text_props(weight="bold")
        elif j == 9:
            c.set_facecolor({"baja": "white", "intermedia": "#e6e6e6", "alta": "#bdbdbd"}[cel[i - 1][9]])
    plt.savefig(out / "figura_ejemplos.png", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.03)
    plt.close()
    # Figura B: pantalla de ejecución (texto), un estudiante por línea
    lin = [
        "$ python3 06_ejemplos.py --modelo modelo_final.joblib --salida pruebas",
        f"Modelo cargado: {obj['nombre']} | umbral alto = {ta:.3f} | umbral bajo = {tb:.3f}".replace(".", ","),
        "",
    ]
    for i in range(n):
        lin.append(
            f"{r.id[i].replace('Sintético ', 'S')}: BSQ {int(r.bsq_total[i])}, D {int(r.dass_D[i])}, A {int(r.dass_A[i])}, E {int(r.dass_S[i])}, año {int(r.anio[i])}, IMC {r.imc[i]:.1f}, "
            f"sexo {'M' if r.sexo[i] else 'H'} -> p = {r.probabilidad[i]:.3f}, {r.banda[i]}, {r.t_total_ms[i]:.1f} ms".replace(
                ".", ","
            )
        )
    lin += [
        "",
        f"Tiempo medio por estudiante (probabilidad + explicación): {r.t_total_ms.mean():.1f} ms".replace(".", ","),
    ]
    fig = plt.figure(figsize=(6.0, 0.168 * len(lin) + 0.15))
    fig.patch.set_facecolor("white")
    fig.text(0.0, 1, "\n".join(lin), fontsize=10, va="top", ha="left", linespacing=1.3)
    fig.savefig(out / "figura_consola.png", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.05)
    plt.close()


def main(a):
    obj = joblib.load(a.modelo)
    final, feats = obj["modelo"], obj["features"]
    if a.solo_figuras:  # vuelve a dibujar las figuras con ejemplos_prototipo.csv (sin repetir las mediciones)
        out = Path(a.salida)
        figuras(pd.read_csv(out / "ejemplos_prototipo.csv"), obj, out)
        return
    ta, tb, etq = obj["umbral_alto"], obj["umbral_bajo"], obj["etiquetas"]
    d = sinteticos(25, 42)
    d.to_csv(Path(a.salida) / "datos_sinteticos.csv", index=False, encoding="utf-8-sig") if Path(a.salida).mkdir(
        parents=True, exist_ok=True
    ) is None else None
    X = d[feats]
    fondo = obj.get("fondo_shap")
    final.predict_proba(X.iloc[[0]])
    proto.contribuciones(final, X.iloc[[0]], feats, fondo)  # calentamiento
    filas = []
    for i in range(len(d)):
        xi = X.iloc[[i]]
        t0 = time.perf_counter()
        p = final.predict_proba(xi)[:, 1][0]
        t1 = time.perf_counter()
        c = proto.contribuciones(final, xi, feats, fondo)[0]
        t2 = time.perf_counter()
        o = np.argsort(-np.abs(c))[:3]
        filas.append(
            dict(
                id=d.id[i],
                **{k: d[k][i] for k in feats},
                probabilidad=round(float(p), 3),
                banda="alta" if p >= ta else ("baja" if p < tb else "intermedia"),
                factores="; ".join(f"{etq[feats[j]]} ({'sube' if c[j] > 0 else 'baja'})" for j in o),
                t_prob_ms=(t1 - t0) * 1000,
                t_total_ms=(t2 - t0) * 1000,
            )
        )
    r = pd.DataFrame(filas)
    out = Path(a.salida)
    out.mkdir(parents=True, exist_ok=True)
    r.to_csv(out / "ejemplos_prototipo.csv", index=False, encoding="utf-8-sig")
    figuras(r, obj, out)
    print(r[["id", "probabilidad", "banda", "factores", "t_prob_ms", "t_total_ms"]].round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", default="../salidas/modelo/modelo_final.joblib")
    ap.add_argument("--salida", default="../salidas/pruebas")
    ap.add_argument("--solo-figuras", action="store_true")
    main(ap.parse_args())
