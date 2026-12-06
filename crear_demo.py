"""Crea casos_demo.db con 40 casos SIMULADOS (no son estudiantes reales) para mostrar el panel en la feria.

Uso:   python crear_demo.py      y luego:   bash ejecutar_demo.sh
La base real (casos.db) no se toca. Al abrir la app con esta base se ve el aviso «BASE DE DEMOSTRACIÓN».
"""

import random
from pathlib import Path

from aplicacion import base_datos, flujo, seguridad
from modelo import registro

RAIZ = Path(__file__).resolve().parent
RUTA = RAIZ / "casos_demo.db"
if RUTA.exists():
    RUTA.unlink()
base_datos.inicializar(
    RUTA, [("especialista", "bienestar2026", "Especialista"), ("equipo", "equipo-demo-2026", "Equipo")]
)
obj = registro.cargar(RAIZ / "modelo" / "artefactos")
# Datos simulados de demostración: el generador pseudoaleatorio no se usa con fines criptográficos.
azar = random.Random(2026)  # noqa: S311  # nosec B311
secreto = seguridad.obtener_secreto(RAIZ / ".secreto")
# Estudiantes de ejemplo con historial (varias atenciones con el mismo código numérico).
HISTORIAL = {"20260001": 4, "20260002": 3, "20260003": 2}


def caso_nuevo(base=None):
    e = {
        "edad": azar.randint(18, 26),
        "sexo": azar.choice(["Femenino", "Femenino", "Masculino"]),
        "anio": azar.randint(1, 5),
        "peso": round(azar.uniform(48, 85), 1),
        "talla": round(azar.uniform(1.52, 1.82), 2),
        "bsq_total": azar.randint(45, 175),
        "dass_sub": {"D": azar.randrange(0, 32, 2), "A": azar.randrange(0, 28, 2), "S": azar.randrange(0, 32, 2)},
    }
    if base:  # mismo estudiante: mismos datos personales y escalas que varían un poco entre atenciones
        e.update({k: base[k] for k in ("edad", "sexo", "anio", "talla")})
        e["peso"] = round(base["peso"] + azar.uniform(-2, 2), 1)
        e["bsq_total"] = max(34, min(204, base["bsq_total"] + azar.randint(-25, 30)))
        e["dass_sub"] = {k: max(0, min(42, v + azar.randrange(-6, 8, 2))) for k, v in base["dass_sub"].items()}
    return e


total = 0
for codigo, veces in HISTORIAL.items():
    base = caso_nuevo()
    for j in range(veces):
        e = caso_nuevo(base)
        base = e
        datos, r, errores = flujo.atender(e, obj)
        fecha = f"2026-{6 + j:02d}-{10 + j * 3:02d} 10:{15 + j * 7:02d}"
        base_datos.guardar_caso(
            RUTA, seguridad.hash_codigo(codigo, secreto), "especialista", datos, r, r["version"], fecha
        )
        total += 1
while total < 40:
    datos, r, errores = flujo.atender(caso_nuevo(), obj)
    base_datos.guardar_caso(RUTA, None, "especialista", datos, r, r["version"])
    total += 1
print(f"Listo: {RUTA.name} con {base_datos.contar_casos(RUTA)} casos simulados. Ejecute: bash ejecutar_demo.sh")
print(
    "Códigos de ejemplo para probar el historial (en «Casos guardados» → «Historial de un estudiante»): "
    + ", ".join(f"{c} ({v} atenciones)" for c, v in HISTORIAL.items())
)
