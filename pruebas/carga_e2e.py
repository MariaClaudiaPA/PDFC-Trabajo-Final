"""Prueba de carga de extremo a extremo (RNF04) con navegadores reales.

Cada «especialista» simulado abre su propia sesión, inicia sesión y atiende varios estudiantes. Se mide, con el reloj
del navegador, el tiempo entre pulsar «Calcular riesgo» y ver la pantalla «Resultado» (el cronómetro de RNF04).

Uso:  python pruebas/carga_e2e.py URL USUARIOS REPETICIONES SALIDA.json
Requisitos: playwright con Chromium instalado, y la aplicación en marcha (streamlit run app.py).
"""

import asyncio
import json
import statistics
import sys
import time

from playwright.async_api import async_playwright


async def especialista(browser, url, repeticiones, semilla):
    ctx = await browser.new_context(viewport={"width": 1366, "height": 768})
    pg = await ctx.new_page()
    tiempos, errores = [], 0
    await pg.goto(url)
    await pg.get_by_label("Usuario").fill("especialista")
    await pg.get_by_label("Contraseña").fill("bienestar2026")
    await pg.get_by_role("button", name="Ingresar al sistema").click()
    await pg.get_by_role("button", name="Empezar atención").click()
    for i in range(repeticiones):
        try:
            await pg.get_by_text("Confirmo que el estudiante dio su consentimiento").click()
            await pg.get_by_role("button", name="Continuar a las respuestas").click()
            await pg.get_by_text("Puntajes totales").click()
            await pg.get_by_label("Sexo").click()
            await pg.get_by_role("option", name="Femenino").click()
            await pg.get_by_label("Año académico").click()
            await pg.get_by_role("option", name="2", exact=True).click()
            bsq = 40 + (semilla * 13 + i * 17) % 160
            await pg.get_by_label("BSQ total").fill(str(bsq))
            await pg.get_by_label("DASS-21 Depresión").fill(str(2 + (i * 6) % 34))
            await pg.get_by_label("DASS-21 Ansiedad").fill(str(2 + (i * 4) % 30))
            await pg.get_by_label("DASS-21 Estrés").fill(str(4 + (i * 8) % 36))
            await pg.get_by_label("Estrés").press("Tab")
            t0 = time.perf_counter()
            await pg.get_by_role("button", name="Calcular riesgo").click()
            await pg.get_by_role("heading", name="Resultado").wait_for(timeout=30000)
            tiempos.append(time.perf_counter() - t0)
            await pg.get_by_role("button", name="Descartar sin guardar").click()
        except Exception as e:  # noqa: BLE001
            errores += 1
            print("error", semilla, i, str(e)[:120], file=sys.stderr)
            await pg.goto(url)
            await pg.get_by_role("button", name="Empezar atención").click()
    await ctx.close()
    return tiempos, errores


async def main(url, usuarios, repeticiones, salida):
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        t0 = time.perf_counter()
        res = await asyncio.gather(*[especialista(browser, url, repeticiones, k) for k in range(usuarios)])
        total = time.perf_counter() - t0
        await browser.close()
    tiempos = sorted(t for r in res for t in r[0])
    errores = sum(r[1] for r in res)
    q = statistics.quantiles(tiempos, n=100) if len(tiempos) > 1 else [tiempos[0]] * 99
    out = {
        "usuarios": usuarios,
        "repeticiones": repeticiones,
        "solicitudes": len(tiempos),
        "errores": errores,
        "duracion_total_s": round(total, 1),
        "promedio_s": round(statistics.mean(tiempos), 3),
        "mediana_s": round(statistics.median(tiempos), 3),
        "p95_s": round(q[94], 3),
        "p99_s": round(q[98], 3),
        "maximo_s": round(max(tiempos), 3),
        "pct_bajo_3s": round(100 * sum(t <= 3 for t in tiempos) / len(tiempos), 1),
    }
    with open(salida, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(out)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]))
