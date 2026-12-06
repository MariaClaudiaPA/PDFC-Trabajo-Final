"""Orquesta la atención de un caso (UC02): validar → preprocesar → puntajes → detectar → explicar."""

from modelo.deteccion import detectar
from modelo.explicacion import factores, texto_factor

from . import puntajes, validacion


def preparar(entrada):
    """entrada: edad, sexo, anio, peso, talla y bsq (lista de 34) o bsq_total, dass (lista de 21) o dass_sub;

    Devuelve (datos, errores). Si hay errores, datos es None."""
    d = {
        "edad": entrada.get("edad"),
        "sexo": entrada.get("sexo"),
        "anio": entrada.get("anio"),
        "peso": entrada.get("peso") or None,
        "talla": entrada.get("talla") or None,
    }
    d["bsq_total"] = puntajes.bsq_total(entrada["bsq"]) if entrada.get("bsq") else entrada.get("bsq_total")
    d["dass"] = puntajes.dass_subescalas(entrada["dass"]) if entrada.get("dass") else entrada.get("dass_sub")
    errores = validacion.validar(d)
    if errores:
        return None, errores
    d["imc"] = puntajes.imc(d["peso"], d["talla"])
    d["edad_rango"] = puntajes.rango_edad(d["edad"])
    return d, []


def atender(entrada, obj):
    """Devuelve (datos, resultado, errores). resultado: probabilidad, banda, factores (detalle y texto)."""
    datos, errores = preparar(entrada)
    if errores:
        return None, None, errores
    X, p, b = detectar(obj, datos)
    detalle = factores(obj, X)
    resultado = {
        "probabilidad": p,
        "banda": b,
        "detalle": detalle,
        "factores": [texto_factor(f) for f in detalle],
        "version": obj["version"],
    }
    return datos, resultado, []
