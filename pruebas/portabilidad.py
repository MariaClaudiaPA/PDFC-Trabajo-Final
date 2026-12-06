"""Prueba de portabilidad (RNF05): la interfaz se abre en dos tamaños de pantalla (escritorio y móvil) y se verifica
que no aparezca desplazamiento horizontal y que los elementos principales sean visibles.

Uso:  python pruebas/portabilidad.py URL CARPETA_SALIDA
"""

import asyncio
import json
import sys
from pathlib import Path

from playwright.async_api import async_playwright

TAMANOS = {"escritorio 1366x768": (1366, 768), "móvil 390x844": (390, 844)}


async def revisar(browser, url, nombre, ancho, alto, salida):
    ctx = await browser.new_context(viewport={"width": ancho, "height": alto})
    pg = await ctx.new_page()
    resultado = {}
    await pg.goto(url)
    await pg.get_by_label("Usuario").fill("especialista")
    await pg.get_by_label("Contraseña").fill("bienestar2026")
    await pg.screenshot(path=str(salida / f"login_{ancho}.png"))
    await pg.get_by_role("button", name="Ingresar al sistema").click()
    await pg.get_by_role("button", name="Empezar atención").wait_for()
    for etapa in ("inicio", "consentimiento", "respuestas"):
        if etapa == "consentimiento":
            await pg.get_by_role("button", name="Empezar atención").click()
            await pg.get_by_text("Confirmo que el estudiante dio su consentimiento").wait_for()
        if etapa == "respuestas":
            await pg.get_by_text("Confirmo que el estudiante dio su consentimiento").click()
            await pg.get_by_role("button", name="Continuar a las respuestas").click()
            await pg.get_by_text("Puntajes totales").click()
            await pg.get_by_label("BSQ total").wait_for()
        await pg.wait_for_timeout(500)
        ancho_doc = await pg.evaluate("document.documentElement.scrollWidth")
        ancho_vis = await pg.evaluate("window.innerWidth")
        resultado[etapa] = {
            "scrollWidth": ancho_doc,
            "innerWidth": ancho_vis,
            "sin_scroll_horizontal": ancho_doc <= ancho_vis,
        }
        await pg.screenshot(path=str(salida / f"{etapa}_{ancho}.png"))
    await ctx.close()
    return nombre, resultado


async def main(url, carpeta):
    salida = Path(carpeta)
    salida.mkdir(parents=True, exist_ok=True)
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        res = dict([await revisar(browser, url, n, a, h, salida) for n, (a, h) in TAMANOS.items()])
        await browser.close()
    (salida / "portabilidad.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], sys.argv[2]))
