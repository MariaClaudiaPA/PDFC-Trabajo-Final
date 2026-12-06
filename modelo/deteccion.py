# -*- coding: utf-8 -*-
"""Detección (S6): probabilidad de cribado EAT-26 positivo y banda de lectura.

La probabilidad de la SVM ordena el riesgo pero NO está calibrada; por eso se presenta en bandas.
La banda no es un diagnóstico ni equivale al nivel bajo/medio/alto del EAT-26.
"""
import numpy as np
import pandas as pd


def a_fila(obj, datos):
    """Arma la fila de predictores en el orden con que se entrenó el modelo."""
    valores = {
        "bsq_total": datos["bsq_total"],
        "dass_D": datos["dass"]["D"],
        "dass_A": datos["dass"]["A"],
        "dass_S": datos["dass"]["S"],
        "anio": datos["anio"],
        "imc": np.nan if datos.get("imc") is None else datos["imc"],
        "sexo": 1 if datos["sexo"] == "Femenino" else 0,  # 1 = mujer
    }
    return pd.DataFrame([[valores[f] for f in obj["features"]]], columns=obj["features"])


def banda(obj, p):
    if p >= obj["umbral_alto"]:
        return "alta"
    if p < obj["umbral_bajo"]:
        return "baja"
    return "intermedia"


def detectar(obj, datos):
    X = a_fila(obj, datos)
    p = float(obj["modelo"].predict_proba(X)[:, 1][0])
    return X, p, banda(obj, p)
