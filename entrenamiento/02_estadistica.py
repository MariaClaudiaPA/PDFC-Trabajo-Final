#!/usr/bin/env python3
"""
02_estadistica.py - Estadística descriptiva e inferencial (Cap. IV, 4.2.1 y 4.2.2).

USO:  python3 02_estadistica.py --datos ../salidas/datos_limpios.csv --salida ../salidas/tablas
Determinista: las pruebas de permutación/bootstrapping usan SEED fija.
Pruebas no paramétricas por defecto (n pequeño, escalas ordinales, asimetría): ver Cap. IV.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import scikit_posthocs as sp
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.power import TTestIndPower
from statsmodels.stats.proportion import proportion_confint

SEED = 42
N_PERM = 10000
N_BOOT = 5000
CONT = ["edad", "imc", "horas_sueno", "horas_redes", "bsq_total", "dass_D", "dass_A", "dass_S"]
BIN = ["sexo", "vive_solo", "trabaja", "deporte"]
ETQ = {
    "edad": "Edad (años)",
    "imc": "IMC (kg/m²)",
    "horas_sueno": "Horas de sueño",
    "horas_redes": "Horas en redes",
    "bsq_total": "BSQ total",
    "dass_D": "DASS-21 Depresión",
    "dass_A": "DASS-21 Ansiedad",
    "dass_S": "DASS-21 Estrés",
    "sexo": "Sexo femenino",
    "vive_solo": "Vive solo(a)",
    "trabaja": "Trabaja",
    "deporte": "Practica deporte",
    "anio": "Año académico",
    "eat26_total": "EAT-26 total",
}


def mediana_iqr(x):
    x = x.dropna()
    return f"{x.median():.1f} [{x.quantile(0.25):.1f}–{x.quantile(0.75):.1f}]"


def mw(x1, x0):
    x1, x0 = x1.dropna(), x0.dropna()
    u, p = stats.mannwhitneyu(x1, x0, alternative="two-sided", method="auto")
    return u, p, 2 * u / (len(x1) * len(x0)) - 1  # r biserial por rangos (>0: grupo 1 mayor)


def perm_chi2(tab, rng):
    """Chi-cuadrado con p por permutación (válido con frecuencias esperadas bajas)."""
    tab = np.asarray(tab)
    chi = stats.chi2_contingency(tab, correction=False)[0]
    f = np.repeat(np.arange(tab.shape[0]), tab.sum(axis=1))
    c = np.concatenate([np.repeat(np.arange(tab.shape[1]), tab[i]) for i in range(tab.shape[0])])
    cnt = 0
    for _ in range(N_PERM):
        cp = rng.permutation(c)
        t = np.zeros_like(tab)
        np.add.at(t, (f, cp), 1)
        cnt += stats.chi2_contingency(t, correction=False)[0] >= chi - 1e-12
    n = tab.sum()
    v = np.sqrt(chi / (n * (min(tab.shape) - 1)))
    return chi, (cnt + 1) / (N_PERM + 1), v


def main(datos, salida):
    rng = np.random.default_rng(SEED)
    out = Path(salida)
    out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(datos)
    n = len(d)
    txt = []

    def P(*a):
        s = " ".join(str(x) for x in a)
        print(s)
        txt.append(s)

    # ---------------- 4.2.1 DESCRIPTIVA ----------------
    P(f"## N analítico = {n}")
    filas = []
    for v, e in [
        ("sexo", {0: "Masculino", 1: "Femenino"}),
        ("anio", {1: "1.º", 2: "2.º", 3: "3.º", 4: "4.º", 5: "5.º"}),
        ("vive_solo", {0: "Con familia/compañeros", 1: "Solo(a)"}),
        ("trabaja", {0: "No", 1: "Sí"}),
        ("deporte", {0: "No", 1: "Sí"}),
    ]:
        vc = d[v].value_counts().sort_index()
        for k, c in vc.items():
            filas.append((ETQ.get(v, v), e[int(k)], int(c), f"{100 * c / vc.sum():.1f}"))
    t1 = pd.DataFrame(filas, columns=["variable", "categoria", "n", "porcentaje"])
    t1.to_csv(out / "T1_descriptiva_categorica.csv", index=False)
    P("\n## T1 categóricas\n", t1.to_string(index=False))

    filas = []
    for v in CONT + ["eat26_total"]:
        x = d[v].dropna()
        sw = stats.shapiro(x)
        filas.append(
            (
                ETQ[v],
                len(x),
                f"{x.mean():.2f}",
                f"{x.std(ddof=1):.2f}",
                mediana_iqr(x),
                f"{x.min():.0f}–{x.max():.0f}",
                f"{sw.statistic:.3f}",
                f"{sw.pvalue:.4f}",
            )
        )
    t2 = pd.DataFrame(
        filas, columns=["variable", "n_validos", "media", "DE", "mediana_[Q1-Q3]", "rango", "Shapiro_W", "Shapiro_p"]
    )
    t2.to_csv(out / "T2_descriptiva_numerica.csv", index=False)
    P("\n## T2 numéricas (Shapiro-Wilk)\n", t2.to_string(index=False))

    # Niveles de riesgo y prevalencia con IC de Wilson
    vc = d["nivel_riesgo"].value_counts().reindex(["bajo", "medio", "alto"])
    t3 = pd.DataFrame({"nivel": vc.index, "n": vc.values, "porcentaje": (100 * vc / n).round(1).values})
    t3.to_csv(out / "T3_niveles_riesgo.csv", index=False)
    pos = int(d["eat_positivo"].sum())
    lo, hi = proportion_confint(pos, n, alpha=0.05, method="wilson")
    P("\n## T3 niveles\n", t3.to_string(index=False))
    P(f"EAT-26 >= 20: {pos}/{n} = {100 * pos / n:.1f} % (IC95 % Wilson {100 * lo:.1f}–{100 * hi:.1f})")

    # Margen de error real con la muestra obtenida (población N=800)
    N = 800
    for m in (138, n):
        e = 1.96 * np.sqrt(0.25 / m * (N - m) / (N - 1))
        P(f"Margen de error (p=0.5, N=800) con n={m}: ±{100 * e:.1f} %")

    # ---------------- 4.2.2 INFERENCIAL: factores vs riesgo ----------------
    g1, g0 = d[d.eat_positivo == 1], d[d.eat_positivo == 0]
    filas = []
    for v in CONT + ["anio"]:
        u, p, r = mw(g1[v], g0[v])
        filas.append((ETQ[v], mediana_iqr(g1[v]), mediana_iqr(g0[v]), "Mann-Whitney", u, p, r))
    for v in BIN:
        a = g1[v].dropna()
        b = g0[v].dropna()
        tab = [[(a == 1).sum(), (a == 0).sum()], [(b == 1).sum(), (b == 0).sum()]]
        orr, p = stats.fisher_exact(tab)
        pa, pb = 100 * (a == 1).mean(), 100 * (b == 1).mean()
        filas.append(
            (ETQ[v], f"{pa:.1f} %", f"{pb:.1f} %", "Fisher exacto", np.nan, p, np.log(orr) if orr > 0 else np.nan)
        )
    t4 = pd.DataFrame(filas, columns=["variable", "EAT>=20", "EAT<20", "prueba", "estadistico", "p", "efecto"])
    t4["p_Holm"] = multipletests(t4["p"], method="holm")[1]
    t4.rename(columns={"efecto": "efecto (r biserial | ln OR)"}, inplace=True)
    t4.to_csv(out / "T4_factores_vs_riesgo.csv", index=False)
    P("\n## T4 factores según EAT-26>=20 (Holm sobre 13 pruebas)\n", t4.round(4).to_string(index=False))

    filas = []
    for v in CONT + BIN + ["anio"]:
        x = d[[v, "eat26_total"]].dropna()
        rho, p = stats.spearmanr(x[v], x["eat26_total"])
        filas.append((ETQ[v], len(x), rho, p))
    t5 = pd.DataFrame(filas, columns=["variable", "n", "rho_Spearman", "p"])
    t5["p_Holm"] = multipletests(t5["p"], method="holm")[1]
    t5.to_csv(out / "T5_spearman_eat.csv", index=False)
    P("\n## T5 Spearman con EAT-26 total\n", t5.round(4).to_string(index=False))

    # ---------------- 4.2.2 INFERENCIAL: riesgo por año ----------------
    ct = pd.crosstab(d["anio"], d["nivel_riesgo"]).reindex(columns=["bajo", "medio", "alto"])
    ct["total"] = ct.sum(axis=1)
    ct["EAT>=20 (%)"] = (100 * d.groupby("anio")["eat_positivo"].mean()).round(1)
    ct["EAT26_mediana_[Q1-Q3]"] = d.groupby("anio")["eat26_total"].apply(mediana_iqr)
    ct.to_csv(out / "T6_riesgo_por_anio.csv")
    P("\n## T6 riesgo por año\n", ct.to_string())

    grupos = [d.loc[d.anio == a, "eat26_total"] for a in range(1, 6)]
    lev = stats.levene(*grupos, center="median")
    kw = stats.kruskal(*grupos)
    eps2 = kw.statistic * (n + 1) / (n**2 - 1)  # épsilon² (Tomczak & Tomczak, 2014)
    P(f"\nLevene (mediana) EAT-26 por año: W={lev.statistic:.3f}, p={lev.pvalue:.4f}")
    P(f"Kruskal-Wallis EAT-26 por año: H={kw.statistic:.3f}, gl=4, p={kw.pvalue:.4f}, epsilon²={eps2:.3f}")
    if kw.pvalue < 0.05:
        dn = sp.posthoc_dunn(d, val_col="eat26_total", group_col="anio", p_adjust="holm")
        P("Dunn-Holm:\n", dn.round(4).to_string())
    tab_pos = pd.crosstab(d["anio"], d["eat_positivo"]).values
    chi, p, v = perm_chi2(tab_pos, rng)
    P(f"Chi² (permutación, {N_PERM}) EAT>=20 x año: chi²={chi:.3f}, p={p:.4f}, V de Cramér={v:.3f}")
    tab_lvl = pd.crosstab(d["anio"], d["nivel_riesgo"]).values
    chi, p, v = perm_chi2(tab_lvl, rng)
    P(f"Chi² (permutación) nivel 3 categorías x año: chi²={chi:.3f}, p={p:.4f}, V={v:.3f}")
    rho, p = stats.spearmanr(d["anio"], d["eat26_total"])
    P(f"Tendencia monótona año~EAT-26 (Spearman): rho={rho:.3f}, p={p:.4f}")

    # primero vs quinto
    a1, a5 = d[d.anio == 1], d[d.anio == 5]
    u, p, r = mw(a1["eat26_total"], a5["eat26_total"])
    P(f"\n1.º (n={len(a1)}) vs 5.º (n={len(a5)}): U={u:.1f}, p={p:.4f}, r biserial={r:.3f}")
    orr, pf = stats.fisher_exact(
        [
            [a1.eat_positivo.sum(), len(a1) - a1.eat_positivo.sum()],
            [a5.eat_positivo.sum(), len(a5) - a5.eat_positivo.sum()],
        ]
    )
    p1, p5 = a1.eat_positivo.mean(), a5.eat_positivo.mean()
    boot = [
        rng.choice(a1.eat_positivo.values, len(a1)).mean() - rng.choice(a5.eat_positivo.values, len(a5)).mean()
        for _ in range(N_BOOT)
    ]
    P(
        f"EAT>=20: 1.º {100 * p1:.1f} % vs 5.º {100 * p5:.1f} %; Fisher p={pf:.4f}; OR={orr:.2f}; "
        f"dif. riesgo={100 * (p1 - p5):.1f} pp (IC95 % bootstrap {100 * np.percentile(boot, 2.5):.1f} a {100 * np.percentile(boot, 97.5):.1f})"
    )
    # potencia
    pw = TTestIndPower()
    dmin = pw.solve_power(nobs1=len(a1), ratio=len(a5) / len(a1), alpha=0.05, power=0.80)
    P(f"Efecto mínimo detectable 1.º vs 5.º (80 % potencia, alfa 0.05): d de Cohen = {dmin:.2f}")

    # EPV para el modelo
    P(
        f"\nEventos (EAT>=20) = {pos}; predictores del modelo primario = 7 -> EPV = {pos / 7:.1f} (Peduzzi et al., 1996: >=10)"
    )
    (out / "resultados_estadistica.txt").write_text("\n".join(txt), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", required=True)
    ap.add_argument("--salida", default="../salidas/tablas")
    a = ap.parse_args()
    main(a.datos, a.salida)
