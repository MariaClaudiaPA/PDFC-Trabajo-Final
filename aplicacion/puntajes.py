# -*- coding: utf-8 -*-
"""Preproceso y puntajes (servicios S4 y S5 del diseño).

Reglas tomadas de 01_limpieza.py: BSQ-34 = suma de 34 ítems (1 a 6); DASS-21 = suma de 7 ítems
por subescala (0 a 3) multiplicada por 2; IMC = peso (kg) / talla (m) al cuadrado.
"""
import math

DASS_SUBESCALAS = {  # numeración de los 21 ítems (Lovibond y Lovibond, 1995)
    "D": [3, 5, 10, 13, 16, 17, 21],
    "A": [2, 4, 7, 9, 15, 19, 20],
    "S": [1, 6, 8, 11, 12, 14, 18],
}

BSQ_CATEGORIAS = [(79, "sin preocupación"), (110, "leve"), (140, "moderada"), (999, "marcada")]


def bsq_total(respuestas):
    """Suma de los 34 ítems del BSQ (cada uno de 1 a 6)."""
    if len(respuestas) != 34:
        raise ValueError("El BSQ-34 necesita 34 respuestas.")
    return int(sum(respuestas))


def dass_subescalas(respuestas):
    """Devuelve {'D':…, 'A':…, 'S':…} con la suma de 7 ítems por 2 (equivale al DASS-42)."""
    if len(respuestas) != 21:
        raise ValueError("El DASS-21 necesita 21 respuestas.")
    return {k: int(sum(respuestas[i - 1] for i in items) * 2) for k, items in DASS_SUBESCALAS.items()}


def imc(peso_kg, talla_m):
    """IMC; None si falta el peso o la talla."""
    if not peso_kg or not talla_m:
        return None
    return round(peso_kg / (talla_m ** 2), 1)


def rango_edad(edad):
    """Rango de edad que se guarda en lugar de la edad exacta."""
    if edad <= 20:
        return "18-20"
    if edad <= 23:
        return "21-23"
    if edad <= 26:
        return "24-26"
    return "27 o más"


def categoria_bsq(total):
    for tope, nombre in BSQ_CATEGORIAS:
        if total <= tope:
            return nombre
    return "marcada"


def es_numero(x):
    return x is not None and not (isinstance(x, float) and math.isnan(x))
