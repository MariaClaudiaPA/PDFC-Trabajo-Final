"""Carga sobre el servicio de clasificación sin navegador.

N hilos llaman a flujo.atender (validar, puntajes, modelo y SHAP).

Uso:  python pruebas/carga_servicio.py HILOS LLAMADAS_POR_HILO
Sirve para separar el costo del modelo del costo de la interfaz web en la prueba de carga de extremo a extremo.
"""

import statistics
import sys
import threading
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from aplicacion import flujo  # noqa: E402
from modelo import registro  # noqa: E402

modelo = registro.cargar(RAIZ / "modelo" / "artefactos")
tiempos, lock = [], threading.Lock()


def trabajo(k, n):
    for i in range(n):
        e = {
            "edad": 20,
            "sexo": "Femenino",
            "anio": 2,
            "peso": 60.0,
            "talla": 1.62,
            "bsq_total": 40 + (k * 13 + i * 17) % 160,
            "dass_sub": {"D": 2 + (i * 6) % 34, "A": 2 + (i * 4) % 30, "S": 4 + (i * 8) % 36},
        }
        t0 = time.perf_counter()
        flujo.atender(e, modelo)
        dt = time.perf_counter() - t0
        with lock:
            tiempos.append(dt)


hilos, n = int(sys.argv[1]), int(sys.argv[2])
ts = [threading.Thread(target=trabajo, args=(k, n)) for k in range(hilos)]
t0 = time.perf_counter()
for t in ts:
    t.start()
for t in ts:
    t.join()
q = statistics.quantiles(tiempos, n=100)
print(
    {
        "hilos": hilos,
        "llamadas": len(tiempos),
        "total_s": round(time.perf_counter() - t0, 1),
        "promedio_s": round(statistics.mean(tiempos), 3),
        "p95_s": round(q[94], 3),
        "max_s": round(max(tiempos), 3),
    }
)
