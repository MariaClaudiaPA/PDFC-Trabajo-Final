# -*- coding: utf-8 -*-
"""Registro del modelo (R6): carga el artefacto solo si su SHA-256 coincide con metadata.json."""
import hashlib
import json
import sys
from pathlib import Path

import joblib

RAIZ = Path(__file__).resolve().parent.parent
if str(RAIZ) not in sys.path:  # utils_modelo.py debe poder importarse: el modelo guardado lo referencia
    sys.path.insert(0, str(RAIZ))
from utils_modelo import SVCSigmoide  # noqa: E402,F401


def sha256(ruta):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 16), b""):
            h.update(bloque)
    return h.hexdigest()


ZONA_DUDA = 0.04  # propuesta: ±0.04 alrededor del punto de corte de validación (por confirmar con el asesor)


def cargar(carpeta, nombre="modelo_division_97.joblib"):
    """Devuelve el diccionario del modelo (modelo, features, umbrales, etiquetas, fondo_shap, version)."""
    carpeta = Path(carpeta)
    meta = json.loads((carpeta / "metadata.json").read_text(encoding="utf-8"))
    esperado = meta["artefactos_sha256"].get(nombre)
    ruta = carpeta / nombre
    if esperado is None or sha256(ruta) != esperado:
        raise RuntimeError(f"El archivo {nombre} no coincide con su SHA-256 registrado: no se carga.")
    obj = joblib.load(ruta)
    if obj["umbral_alto"] == obj["umbral_bajo"]:  # un solo corte: se abre la zona de duda a su alrededor
        corte = obj["umbral_alto"]
        obj["umbral_bajo"], obj["umbral_alto"] = corte - ZONA_DUDA, corte + ZONA_DUDA
    obj["version"] = meta["version"]
    obj["n_entrenamiento"] = meta.get("n_entrenamiento")
    return obj
