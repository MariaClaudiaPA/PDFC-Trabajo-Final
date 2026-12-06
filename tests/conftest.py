"""Registro de resultados por caso de prueba (Práctica 9).

Cada prueba se marca con @pytest.mark.cp("CP-01", "RF01", "Caja negra", "Sistema"). Si se define la variable de entorno
TCA_REPORTE (ruta de un .json), al terminar la sesión se escribe una fila por caso con su resultado real.
"""

import json
import os

import pytest

os.environ.setdefault("TCA_BCRYPT_RONDAS", "4")  # bcrypt con costo mínimo para que las pruebas sean rápidas

_FILAS = []


def pytest_configure(config):
    config.addinivalue_line("markers", "cp(id, requerimiento, tecnica, nivel): identifica el caso de prueba del plan")


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    resultado = yield
    rep = resultado.get_result()
    marca = item.get_closest_marker("cp")
    if marca is None or rep.when != "call" and not (rep.when == "setup" and rep.skipped):
        return
    if hasattr(rep, "wasxfail"):
        estado = "Fallido (defecto abierto)" if rep.skipped else "Aprobado (defecto corregido)"
    else:
        estado = {"passed": "Aprobado", "failed": "Fallido", "skipped": "Omitido"}[rep.outcome]
    _FILAS.append(
        {
            "id": marca.args[0],
            "requerimiento": marca.args[1],
            "tecnica": marca.args[2],
            "nivel": marca.args[3],
            "prueba": item.name,
            "descripcion": (item.function.__doc__ or "").strip(),
            "estado": estado,
            "duracion_s": round(rep.duration, 3),
        }
    )


def pytest_sessionfinish(session, exitstatus):
    ruta = os.environ.get("TCA_REPORTE")
    if ruta and _FILAS:
        with open(ruta, "w", encoding="utf-8") as f:
            json.dump(sorted(_FILAS, key=lambda x: x["id"]), f, ensure_ascii=False, indent=1)
