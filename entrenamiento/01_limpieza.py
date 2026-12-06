#!/usr/bin/env python3
"""
01_limpieza.py  -  Limpieza, anonimización y construcción de variables.
Tesis: Detección temprana de TCA mediante aprendizaje automático (UCSM, 2026).

USO
    python3 01_limpieza.py --entrada "Cuestionario - Tesis.csv" --salida ../salidas

REPRODUCIBILIDAD
  * Es determinista: no usa aleatoriedad (la semilla solo se declara por consistencia).
  * Cada decisión de limpieza queda registrada en salidas/registro_limpieza.csv
    (qué fila, qué variable, qué regla, qué acción). Los valores que contienen
    texto identificable (nombres, documentos) se REDACTAN en el registro.
  * Los parámetros de decisión están en CONFIG: cambiarlos y volver a correr
    produce la base alternativa (análisis de sensibilidad).
  * Versiones probadas: Python 3.13, pandas 3.0, numpy 2.5 (ver requirements.txt).

SALIDAS
    datos_limpios.csv         base anonimizada (ítems numéricos + puntajes + objetivo)
    registro_limpieza.csv     bitácora de cada decisión
    flujo_casos.csv           tabla de flujo de casos (para el CONSORT-like de la tesis)
    diccionario_variables.csv correspondencia columna original -> variable analítica
"""

import argparse
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# PARÁMETROS DE DECISIÓN (todos justificados en el Capítulo IV, sección 4.1.2)
# --------------------------------------------------------------------------- #
CONFIG = dict(
    SEED=42,
    EXCLUIR_MENORES=True,  # <18 años: sin consentimiento de apoderado en el formulario
    EDAD_VALIDA=(15, 60),
    PESO_VALIDO=(35.0, 150.0),  # kg
    TALLA_VALIDA=(1.40, 2.10),  # m
    IMC_VALIDO=(13.0, 50.0),
    SUENO_VALIDO=(2.0, 14.0),  # horas/noche
    REDES_VALIDO=(0.0, 16.0),  # horas/día (no más que las horas de vigilia)
    MAX_FALTANTE_ESCALA=0.20,  # >20 % de ítems vacíos en una escala -> se excluye el caso
    EAT_CORTE=20,  # Garner et al., 1982
)

N_ESPERADO = (138, 102)

# Posición de columnas en el archivo de Google Forms (se verifica con asserts).
POS = dict(
    marca=0,
    consent=1,
    edad=2,
    sexo=3,
    anio=4,
    vive=5,
    trabaja=6,
    peso=7,
    talla=8,
    sueno=9,
    deporte=10,
    redes=11,
    eat_stray=12,
    eat=list(range(13, 38)),
    eat_stray2=38,
    eat26=39,
    eatb=list(range(40, 45)),
    bsq_stray=45,
    bsq=list(range(46, 80)),
    dass_stray=80,
    dass=list(range(81, 102)),
)

DASS_SUBESCALAS = {  # numeración de los 21 ítems (Lovibond & Lovibond, 1995)
    "D": [3, 5, 10, 13, 16, 17, 21],
    "A": [2, 4, 7, 9, 15, 19, 20],
    "S": [1, 6, 8, 11, 12, 14, 18],
}

LOG = []


def log(paso, fila, variable, original, accion, regla):
    LOG.append(
        dict(paso=paso, fila_original=fila, variable=variable, valor_original=original, accion=accion, regla=regla)
    )


def norm(x):
    """minúsculas, sin tildes, sin espacios sobrantes."""
    if pd.isna(x):
        return np.nan
    s = unicodedata.normalize("NFKD", str(x)).encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", s.strip().lower())


def a_numero(x):
    """Extrae el primer número de un texto; coma/dos puntos/espacio entre dígitos = decimal."""
    if pd.isna(x):
        return np.nan
    s = str(x).strip().lower()
    s = re.sub(r"(?<=\d)[,:\s](?=\d)", ".", s)
    m = re.search(r"\d+(?:\.\d+)?", s)
    return float(m.group()) if m else np.nan


# --------------------------------------------------------------------------- #
# Codificación de respuestas
# --------------------------------------------------------------------------- #
EAT_MAP = {"nunca": 0, "casi nunca": 0, "a veces": 0, "a menudo": 1, "muy a menudo": 2, "siempre": 3}
EAT_REV = {"nunca": 3, "casi nunca": 2, "a veces": 1, "a menudo": 0, "muy a menudo": 0, "siempre": 0}
BSQ_MAP = {"nunca": 1, "raramente": 2, "a veces": 3, "a menudo": 4, "muy a menudo": 5, "siempre": 6}
DASS_MAP = {"no me aplico": 0, "me aplico un poco": 1, "me aplico bastante": 2, "me aplico mucho": 3}
FREC_MAP = {
    "nunca": 0,
    "una vez al mes o menos": 1,
    "2-3 veces al mes": 2,
    "una vez a la semana": 3,
    "2-6 veces a la semana": 4,
    "una vez al dia o mas": 5,
}
ANIO_MAP = {"primer ano": 1, "segundo ano": 2, "tercer ano": 3, "cuarto ano": 4, "quinto ano": 5}


def codificar(df, cols, mapa, nombres, paso):
    out = pd.DataFrame(index=df.index, columns=nombres, dtype=float)
    for c, n in zip(cols, nombres):
        for idx, v in df.iloc[:, c].items():
            if pd.isna(v):
                continue
            k = norm(v)
            if k in mapa:
                out.loc[idx, n] = mapa[k]
            else:
                log(paso, idx + 2, n, "[valor no reconocido]", "NaN", "Categoría fuera del diccionario")
    return out


def main(entrada, salida):
    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(entrada)
    assert raw.shape == N_ESPERADO, f"Estructura inesperada {raw.shape}; revisar el formulario"
    for k in ("eat_stray", "eat_stray2", "bsq_stray", "dass_stray"):
        assert str(raw.columns[POS[k]]).startswith(("Escala", "Considere")), (
            f"La columna {POS[k]} ya no es el encabezado de escala esperado"
        )

    raw["fila_original"] = np.arange(len(raw)) + 2  # fila en el CSV (1 = encabezado)
    flujo = [("Respuestas recibidas", len(raw))]
    df = raw.copy()

    # ---- Paso 1: consentimiento -------------------------------------------
    acepta = df.iloc[:, POS["consent"]].map(norm).str.startswith("acepto", na=False)
    for _, r in df[~acepta].iterrows():
        log(
            "1_consentimiento",
            r["fila_original"],
            "consentimiento",
            "No acepta",
            "FILA ELIMINADA",
            "Sin consentimiento no se usa ningún dato (Ley 29733)",
        )
    df = df[acepta].copy()
    flujo.append(("Aceptaron el consentimiento", len(df)))

    # ---- Paso 2: variables sociodemográficas ------------------------------
    d = pd.DataFrame(index=df.index)
    d["fila_original"] = df["fila_original"]

    # Edad (puede contener nombres o documentos escritos por error -> se redactan)
    lo, hi = CONFIG["EDAD_VALIDA"]
    edad = df.iloc[:, POS["edad"]].map(lambda x: pd.to_numeric(x, errors="coerce"))
    for idx in edad.index[(edad.isna()) | (edad < lo) | (edad > hi)]:
        log(
            "2_edad",
            df.at[idx, "fila_original"],
            "edad",
            "[REDACTADO: texto/número no es una edad]",
            "NaN",
            f"Edad fuera de {lo}-{hi} o no numérica; posible dato personal escrito por error",
        )
        edad[idx] = np.nan
    d["edad"] = edad

    d["sexo"] = df.iloc[:, POS["sexo"]].map(norm).map({"masculino": 0, "femenino": 1})  # 1 = mujer
    d["anio"] = df.iloc[:, POS["anio"]].map(norm).map(ANIO_MAP)
    d["vive_solo"] = df.iloc[:, POS["vive"]].map(norm).map({"solo": 1, "familia": 0, "companeros(as)": 0})
    d["trabaja"] = df.iloc[:, POS["trabaja"]].map(norm).map({"si": 1, "no": 0})
    d["deporte"] = df.iloc[:, POS["deporte"]].map(norm).map({"si": 1, "no": 0})

    # Peso
    pmin, pmax = CONFIG["PESO_VALIDO"]
    peso_raw = df.iloc[:, POS["peso"]]
    peso = peso_raw.map(a_numero)
    for idx, v in peso_raw.items():
        if pd.notna(v) and not re.fullmatch(r"\d+(\.\d+)?", str(v).strip()) and pd.notna(peso[idx]):
            log(
                "2_peso",
                df.at[idx, "fila_original"],
                "peso",
                v,
                f"-> {peso[idx]}",
                "Se extrae el número y se descartan unidades/texto",
            )
    for idx in peso.index[(peso < pmin) | (peso > pmax)]:
        log(
            "2_peso",
            df.at[idx, "fila_original"],
            "peso",
            peso[idx],
            "NaN",
            f"Fuera de {pmin}-{pmax} kg (probable error de digitación)",
        )
        peso[idx] = np.nan
    d["peso_kg"] = peso

    # Talla
    tmin, tmax = CONFIG["TALLA_VALIDA"]
    talla_raw = df.iloc[:, POS["talla"]]
    talla = talla_raw.map(a_numero)
    for idx in talla.index:
        v = talla[idx]
        if pd.isna(v):
            if pd.notna(talla_raw[idx]):
                log("2_talla", df.at[idx, "fila_original"], "talla", talla_raw[idx], "NaN", "No numérico")
            continue
        nuevo = v
        regla = None
        if v >= 100:
            nuevo, regla = v / 100.0, "Valor en cm -> m"
        elif 50 <= v < 100:
            nuevo, regla = 1 + v / 100.0, "Se asume omisión del '1.' inicial (p. ej. 78 -> 1.78); SUPUESTO"
        if regla:
            log("2_talla", df.at[idx, "fila_original"], "talla", talla_raw[idx], f"-> {nuevo:.2f}", regla)
        if not (tmin <= nuevo <= tmax):
            log(
                "2_talla",
                df.at[idx, "fila_original"],
                "talla",
                talla_raw[idx],
                "NaN",
                f"Fuera de {tmin}-{tmax} m tras normalizar",
            )
            nuevo = np.nan
        talla[idx] = nuevo
    d["talla_m"] = talla

    # IMC
    imc = d["peso_kg"] / d["talla_m"] ** 2
    imin, imax = CONFIG["IMC_VALIDO"]
    for idx in imc.index[(imc < imin) | (imc > imax)]:
        log("2_imc", df.at[idx, "fila_original"], "imc", round(imc[idx], 1), "NaN", f"IMC fuera de {imin}-{imax}")
        imc[idx] = np.nan
    d["imc"] = imc

    # Sueño y redes
    smin, smax = CONFIG["SUENO_VALIDO"]
    sueno = pd.to_numeric(df.iloc[:, POS["sueno"]], errors="coerce")
    for idx in sueno.index[(sueno < smin) | (sueno > smax)]:
        log("2_sueno", df.at[idx, "fila_original"], "horas_sueno", sueno[idx], "NaN", f"Fuera de {smin}-{smax} h/noche")
        sueno[idx] = np.nan
    d["horas_sueno"] = sueno
    rmin, rmax = CONFIG["REDES_VALIDO"]
    redes = pd.to_numeric(df.iloc[:, POS["redes"]], errors="coerce")
    for idx in redes.index[(redes < rmin) | (redes > rmax)]:
        log("2_redes", df.at[idx, "fila_original"], "horas_redes", redes[idx], "NaN", f"Fuera de {rmin}-{rmax} h/día")
        redes[idx] = np.nan
    d["horas_redes"] = redes

    # ---- Paso 3: ítems -----------------------------------------------------
    eat_names = [f"EAT{i:02d}" for i in range(1, 27)]
    eat = codificar(df, POS["eat"], EAT_MAP, eat_names[:25], "3_eat")
    e26 = df.iloc[:, POS["eat26"]].map(norm).map(EAT_REV)
    eat["EAT26"] = e26  # ítem 26 con puntuación INVERSA (eat-26.com/scoring)
    eat = eat[eat_names]
    bsq_names = [f"BSQ{i:02d}" for i in range(1, 35)]
    bsq = codificar(df, POS["bsq"], BSQ_MAP, bsq_names, "3_bsq")
    dass_names = [f"DASS{i:02d}" for i in range(1, 22)]
    dass = codificar(df, POS["dass"], DASS_MAP, dass_names, "3_dass")

    # Parte B del EAT-26 (conductas)
    eb = df.iloc[:, POS["eatb"]]
    partB = pd.DataFrame(index=df.index)
    for j, n in enumerate(["B_atracon", "B_vomito", "B_laxantes", "B_ejercicio"]):
        partB[n] = eb.iloc[:, j].map(norm).map(FREC_MAP)
    e = eb.iloc[:, 4].map(norm)
    partB["B_perdida5kg"] = e.map({"si": 1, "no": 0, "nunca": 0})
    for idx in e.index[e.notna() & ~e.isin(["si", "no", "nunca"])]:
        log(
            "3_eatB",
            df.at[idx, "fila_original"],
            "B_perdida5kg",
            e[idx],
            "NaN",
            "Respuesta de frecuencia en pregunta Sí/No: ambigua",
        )
    for idx in e.index[e == "nunca"]:
        log(
            "3_eatB",
            df.at[idx, "fila_original"],
            "B_perdida5kg",
            "Nunca",
            "0 (No)",
            "Pregunta Sí/No contestada con 'Nunca': se interpreta como No",
        )

    # ---- Paso 4: faltantes por escala ------------------------------------
    n_drop = {}
    for nombre, bloque, tot in (("EAT-26", eat, 26), ("BSQ-34", bsq, 34), ("DASS-21", dass, 21)):
        pf = bloque.isna().mean(axis=1)
        malos = pf.index[pf > CONFIG["MAX_FALTANTE_ESCALA"]]
        for idx in malos:
            log(
                "4_faltantes",
                df.at[idx, "fila_original"],
                nombre,
                f"{int(bloque.loc[idx].isna().sum())}/{tot} ítems vacíos",
                "FILA ELIMINADA",
                f"> {int(CONFIG['MAX_FALTANTE_ESCALA'] * 100)} % de ítems vacíos",
            )
        n_drop[nombre] = set(malos)
    drop_rows = set().union(*n_drop.values())
    keep = ~df.index.isin(drop_rows)
    d, eat, bsq, dass, partB = d[keep], eat[keep], bsq[keep], dass[keep], partB[keep]
    flujo.append(("Con escalas completas (<=20 % ítems vacíos)", len(d)))

    # ---- Paso 5: menores de edad -----------------------------------------
    if CONFIG["EXCLUIR_MENORES"]:
        menor = d["edad"] < 18
        for idx in d.index[menor]:
            log(
                "5_menores",
                d.at[idx, "fila_original"],
                "edad",
                int(d.at[idx, "edad"]),
                "FILA ELIMINADA",
                "Menor de 18 años; el consentimiento del formulario no incluye apoderado",
            )
        keep2 = ~menor
        d, eat, bsq, dass, partB = d[keep2], eat[keep2], bsq[keep2], dass[keep2], partB[keep2]
        flujo.append(("Mayores de 18 años (o edad no informada)", len(d)))

    # ---- Paso 6: puntajes --------------------------------------------------
    # Faltantes puntuales (<= 20 % de la escala, paso 4): se prorratea con una regla única,
    # la media de los ítems respondidos de la escala por el número total de ítems
    # (Parent, 2013). Guías: EAT-26 eat-26.com/scoring; BSQ psyctc.org.
    n_imput = 0
    for bloque in (eat, bsq, dass):
        n_imput += int(bloque.isna().sum().sum())

    def total(bloque, n):
        return bloque.mean(axis=1, skipna=True) * n  # prorrateo (Parent, 2013)

    d["eat26_total"] = total(eat, 26).round(0)
    d["bsq_total"] = total(bsq, 34).round(0)
    for k, items in DASS_SUBESCALAS.items():
        cols = [f"DASS{i:02d}" for i in items]
        d[f"dass_{k}"] = (total(dass[cols], 7) * 2).round(0)  # x2 para equivaler a DASS-42
    d["dass_total"] = d[["dass_D", "dass_A", "dass_S"]].sum(axis=1)

    # Parte B -> indicador de conducta de riesgo (criterio operativo, ver Cap. IV 4.1.3)
    f = partB
    # Criterio operativo propio de la tesis (no se usan los puntos de corte publicados de la
    # Parte B): atracón o ejercicio compensatorio >= 1 vez/semana, o vómito/laxantes a
    # cualquier frecuencia. La pérdida de >5 kg NO entra: el EAT-26 original usa 20 libras
    # (~9 kg), así que no es equivalente; queda como variable descriptiva.
    d["conducta_riesgo"] = (
        (f["B_atracon"] >= 3) | (f["B_vomito"] >= 1) | (f["B_laxantes"] >= 1) | (f["B_ejercicio"] >= 3)
    ).astype(float)
    d.loc[f[["B_atracon", "B_vomito", "B_laxantes", "B_ejercicio"]].isna().all(axis=1), "conducta_riesgo"] = np.nan

    # Objetivo
    d["eat_positivo"] = (d["eat26_total"] >= CONFIG["EAT_CORTE"]).astype(int)

    def nivel(r):
        if r["eat26_total"] >= CONFIG["EAT_CORTE"]:
            return "alto"
        return "medio" if r["conducta_riesgo"] == 1 else "bajo"

    d["nivel_riesgo"] = d.apply(nivel, axis=1)

    # Categorías clínicas descriptivas
    d["bsq_cat"] = pd.cut(
        d["bsq_total"], [0, 79, 110, 140, 999], labels=["sin preocupacion", "leve", "moderada", "marcada"]
    )
    d["dass_D_cat"] = pd.cut(
        d["dass_D"], [-1, 9, 13, 20, 27, 99], labels=["normal", "leve", "moderado", "severo", "extremo"]
    )
    d["dass_A_cat"] = pd.cut(
        d["dass_A"], [-1, 7, 9, 14, 19, 99], labels=["normal", "leve", "moderado", "severo", "extremo"]
    )
    d["dass_S_cat"] = pd.cut(
        d["dass_S"], [-1, 14, 18, 25, 33, 99], labels=["normal", "leve", "moderado", "severo", "extremo"]
    )

    # ---- Paso 7: anonimización -------------------------------------------
    d = d.drop(columns=["peso_kg", "talla_m"], errors="ignore").join(pd.concat([eat, bsq, dass, partB], axis=1))
    d = d.reset_index(drop=True)
    d.insert(0, "id", [f"P{str(i + 1).zfill(3)}" for i in range(len(d))])
    d = d.drop(columns=["fila_original"])  # sin vínculo con la fila del archivo original
    flujo.append(("Muestra analítica final", len(d)))

    # ---- Guardado ----------------------------------------------------------
    d.to_csv(salida / "datos_limpios.csv", index=False, encoding="utf-8")
    pd.DataFrame(LOG).to_csv(salida / "registro_limpieza.csv", index=False, encoding="utf-8")
    pd.DataFrame(flujo, columns=["etapa", "n"]).to_csv(salida / "flujo_casos.csv", index=False)
    cols_orig = [str(c).split("\n")[0][:110] for c in raw.columns]
    dic = []
    for i, c in enumerate(cols_orig):
        dic.append((i, c))
    pd.DataFrame(dic, columns=["posicion_csv", "texto_original"]).to_csv(
        salida / "diccionario_variables.csv", index=False, encoding="utf-8"
    )

    print("\n== FLUJO DE CASOS ==")
    for a, b in flujo:
        print(f"{a:50s} {b}")
    print("\nFaltantes puntuales prorrateados (celdas):", n_imput)
    print("Decisiones registradas:", len(LOG))
    print("Archivos en:", salida.resolve())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--entrada", required=True)
    ap.add_argument("--salida", default="../salidas")
    a = ap.parse_args()
    np.random.seed(CONFIG["SEED"])
    main(a.entrada, a.salida)
