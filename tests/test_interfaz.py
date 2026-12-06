"""Pruebas de sistema: se maneja la interfaz real (Streamlit) con AppTest, como lo haría el especialista.

Cada prueba arranca la aplicación con una base de datos temporal y un secreto de prueba.
"""

import sqlite3
import time
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from aplicacion import base_datos, seguridad

RAIZ = Path(__file__).resolve().parent.parent
RUTA_APP = str(RAIZ / "app.py")


@pytest.fixture
def at(tmp_path, monkeypatch):
    st.cache_resource.clear()
    monkeypatch.setenv("TCA_BD", str(tmp_path / "ui.db"))
    monkeypatch.setenv("TCA_SECRETO", "secreto-de-prueba")
    app = AppTest.from_file(RUTA_APP, default_timeout=120)
    app.ruta_bd = tmp_path / "ui.db"
    return app.run()


def boton(app, etiqueta):
    return next(b for b in app.button if b.label == etiqueta)


def casilla(app, clave):
    return next(c for c in app.checkbox if c.key == clave)


def numero(app, etiqueta):
    return next(n for n in app.number_input if n.label.startswith(etiqueta))


def entrar(app, usuario="especialista", clave="bienestar2026"):
    app.text_input[0].set_value(usuario)
    app.text_input[1].set_value(clave)
    boton(app, "Ingresar al sistema").click()
    return app.run()


def a_nuevo_caso(app):
    boton(app, "Empezar atención").click().run()
    return app


def aceptar_c1(app):
    casilla(app, "c1").set_value(True).run()
    boton(app, "Continuar a las respuestas").click().run()
    return app


def llenar_totales(app, bsq=130, dass=(20, 16, 22), peso=60.0, talla=1.62):
    app.radio(key="bsq_modo").set_value("Puntajes totales").run()
    app.selectbox[0].select("Femenino")
    app.selectbox[1].select(2)
    numero(app, "Peso").set_value(peso)
    numero(app, "Talla").set_value(talla)
    numero(app, "BSQ total").set_value(bsq)
    for nombre, v in zip(("Depresión", "Ansiedad", "Estrés"), dass, strict=True):
        numero(app, f"DASS-21 {nombre}").set_value(v)
    boton(app, "Calcular riesgo").click().run()
    return app


def hasta_resultado(app, **kw):
    entrar(app)
    a_nuevo_caso(app)
    aceptar_c1(app)
    return llenar_totales(app, **kw)


def filas(app):
    con = sqlite3.connect(app.ruta_bd)
    try:
        return con.execute("SELECT codigo_hash, codigo_anonimo FROM caso").fetchall()
    finally:
        con.close()


@pytest.mark.cp("CP-01", "RF01", "Caja negra", "Sistema")
def test_sin_consentimiento_no_se_pasa_a_las_respuestas(at):
    """Sin marcar C1 el botón «Continuar a las respuestas» está deshabilitado y P3 no aparece."""
    entrar(at)
    a_nuevo_caso(at)
    assert boton(at, "Continuar a las respuestas").disabled
    assert not [n for n in at.number_input if n.label.startswith("BSQ total")]


@pytest.mark.cp("CP-02", "RF01", "Caja negra", "Sistema")
def test_con_consentimiento_se_habilita_el_ingreso(at):
    """Al marcar C1 el botón se habilita y se muestra el ingreso de respuestas."""
    entrar(at)
    a_nuevo_caso(at)
    aceptar_c1(at)
    assert at.subheader[0].value == "Ingreso de respuestas"
    assert not at.exception


@pytest.mark.cp("CP-03", "RF02", "Caja negra", "Sistema")
def test_ingreso_pregunta_por_pregunta_completo(at):
    """Respondiendo las 34 preguntas del BSQ y las 21 del DASS-21 el sistema calcula y muestra el resultado."""
    entrar(at)
    a_nuevo_caso(at)
    aceptar_c1(at)
    at.selectbox[0].select("Femenino")
    at.selectbox[1].select(3)
    for s in at.selectbox[2:]:
        s.select(s.options.index(s.options[2]) if False else 2)
    boton(at, "Calcular riesgo").click().run()
    assert not at.exception and at.subheader[0].value == "Resultado"


@pytest.mark.cp("CP-04", "RF03", "Caja negra", "Sistema")
def test_pregunta_sin_responder_se_avisa_y_no_clasifica(at):
    """Si falta una pregunta el sistema dice cuál falta y no pasa al resultado."""
    entrar(at)
    a_nuevo_caso(at)
    aceptar_c1(at)
    at.selectbox[0].select("Femenino")
    at.selectbox[1].select(2)
    for s in at.selectbox[2:-1]:
        s.select(2)
    boton(at, "Calcular riesgo").click().run()
    assert any("Faltan respuestas" in e.value for e in at.error) and at.subheader[0].value == "Ingreso de respuestas"


@pytest.mark.cp("CP-08", "RF03", "Caja negra", "Sistema")
def test_datos_invalidos_muestran_todos_los_errores(at):
    """Edad 15, sin sexo ni año: se muestran los tres errores juntos y no se clasifica."""
    entrar(at)
    a_nuevo_caso(at)
    aceptar_c1(at)
    at.radio(key="bsq_modo").set_value("Puntajes totales").run()
    numero(at, "Edad").set_value(15)
    boton(at, "Calcular riesgo").click().run()
    assert len(at.error) == 3


@pytest.mark.cp("CP-34", "RF06", "Caja negra", "Sistema")
def test_resultado_muestra_banda_y_tres_factores(at):
    """El resultado muestra la banda, el puntaje, tres factores con su aporte y el aviso de que no es diagnóstico."""
    hasta_resultado(at)
    textos = " ".join(m.value for m in at.markdown)
    assert at.subheader[0].value == "Resultado" and "Banda" in textos
    assert len(at.dataframe[0].value) == 3
    assert any("no es un diagnóstico" in c.value.lower() or "diagnóstico" in c.value.lower() for c in at.caption)


@pytest.mark.cp("CP-35", "RF07", "Caja negra", "Sistema")
def test_descartar_no_deja_ninguna_fila(at):
    """«Descartar sin guardar» vuelve al inicio del flujo y la base queda con 0 casos."""
    hasta_resultado(at)
    boton(at, "Descartar sin guardar").click().run()
    assert filas(at) == [] and at.subheader[0].value == "Consentimiento informado"


@pytest.mark.cp("CP-36", "RF07", "Caja negra", "Sistema")
def test_guardar_anonimo_desde_la_interfaz(at):
    """Guardar como anónimo crea un caso sin código de estudiante y muestra el código ANON-0001."""
    hasta_resultado(at)
    at.radio(key="modo_guardado").set_value("Anónimo (código anónimo del sistema)").run()
    boton(at, "Guardar caso").click().run()
    assert filas(at) == [(None, "ANON-0001")] and any("ANON-0001" in s.value for s in at.success)


@pytest.mark.cp("CP-37", "RF07", "Caja negra", "Sistema")
def test_guardar_con_codigo_exige_c2_y_codigo_numerico(at):
    """Sin C2, sin código o con código no numérico no se guarda; con C2 y número válido se guarda como HMAC."""
    hasta_resultado(at)
    boton(at, "Guardar caso").click().run()
    assert filas(at) == [] and any("C2" in e.value for e in at.error)
    casilla(at, "c2").set_value(True).run()
    boton(at, "Guardar caso").click().run()
    assert filas(at) == [] and any("Escriba el código" in e.value for e in at.error)
    next(t for t in at.text_input if t.key == "codigo").set_value("AB-12").run()
    boton(at, "Guardar caso").click().run()
    assert filas(at) == []
    next(t for t in at.text_input if t.key == "codigo").set_value("20260001").run()
    boton(at, "Guardar caso").click().run()
    ((hash_guardado, anonimo),) = filas(at)
    assert anonimo is None and hash_guardado == seguridad.hash_codigo("20260001", "secreto-de-prueba")


@pytest.mark.cp("CP-38", "RF09", "Caja negra", "Sistema")
def test_historial_del_estudiante_tras_dos_atenciones(at):
    """Dos atenciones con el mismo código quedan en un solo historial y el segundo guardado lo avisa."""
    hasta_resultado(at)
    casilla(at, "c2").set_value(True).run()
    next(t for t in at.text_input if t.key == "codigo").set_value("20260005").run()
    boton(at, "Guardar caso").click().run()
    aceptar_c1(at)
    llenar_totales(at, bsq=150)
    casilla(at, "c2").set_value(True).run()
    next(t for t in at.text_input if t.key == "codigo").set_value("20260005").run()
    assert any("ya tiene 1 atención" in i.value for i in at.info)
    boton(at, "Guardar caso").click().run()
    h = seguridad.hash_codigo("20260005", "secreto-de-prueba")
    assert base_datos.contar_por_codigo(at.ruta_bd, h) == 2


@pytest.mark.cp("CP-39", "RF08", "Caja negra", "Sistema")
def test_sin_sesion_no_se_ve_ningun_resultado(at):
    """Sin iniciar sesión solo existe la pantalla de ingreso: no hay ruta para ver casos ni resultados."""
    assert [t.label for t in at.text_input] == ["Usuario", "Contraseña"]
    assert not at.dataframe and not [b for b in at.button if b.label == "Guardar caso"]


@pytest.mark.cp("CP-40", "RNF03", "Caja negra", "Sistema")
def test_cinco_intentos_fallidos_bloquean_el_ingreso(at):
    """Tras 5 contraseñas incorrectas el sistema bloquea el ingreso, aunque luego se escriba la correcta."""
    for _ in range(5):
        entrar(at, clave="incorrecta")
    entrar(at)
    assert any("Demasiados intentos" in e.value for e in at.error) and "usuario" not in at.session_state


@pytest.mark.cp("CP-41", "RNF03", "Caja negra", "Sistema")
def test_la_sesion_se_cierra_a_los_15_minutos(at):
    """Con más de 15 minutos sin actividad la sesión se cierra y se pide ingresar de nuevo."""
    entrar(at)
    at.session_state["ultima_actividad"] = time.time() - 16 * 60
    at.run()
    assert "usuario" not in at.session_state and any("15 minutos" in w.value for w in at.warning)


@pytest.mark.cp("CP-42", "RNF02", "Caja negra", "Sistema")
def test_la_captura_no_tiene_limite_de_tiempo(at):
    """Pasar 14 minutos en el ingreso de respuestas no corta el caso: se puede seguir y calcular."""
    entrar(at)
    a_nuevo_caso(at)
    aceptar_c1(at)
    at.session_state["ultima_actividad"] = time.time() - 14 * 60
    llenar_totales(at)
    assert at.subheader[0].value == "Resultado"


def _guardar_casos(at, bsqs, dass=(2, 2, 4)):
    from aplicacion import flujo
    from modelo import registro

    modelo = registro.cargar(RAIZ / "modelo" / "artefactos")
    for bsq in bsqs:
        entrada = {
            "edad": 20,
            "sexo": "Femenino",
            "anio": 2,
            "peso": 60.0,
            "talla": 1.6,
            "bsq_total": bsq,
            "dass_sub": {"D": dass[0], "A": dass[1], "S": dass[2]},
        }
        d, r, _ = flujo.atender(entrada, modelo)
        base_datos.guardar_caso(at.ruta_bd, None, "especialista", d, r, r["version"])


@pytest.mark.cp("CP-43", "RF10", "Caja negra", "Sistema")
def test_panel_no_muestra_grupos_menores_de_5(at):
    """Con 3 casos el panel no muestra cifras; con 6 casos (1 en banda alta) la celda de banda alta dice «menos de 5»."""
    entrar(at)
    _guardar_casos(at, (40, 40, 40))
    at.session_state["pagina"] = "Panel para Bienestar"
    at.run()
    assert not at.exception and any("desde 5 casos" in i.value for i in at.info) and not at.metric
    _guardar_casos(at, (40, 40, 40))
    _guardar_casos(at, (200,), dass=(40, 36, 40))
    at.run()
    valores = {m.label: m.value for m in at.metric}
    assert not at.exception and valores["Banda alta"] == "— (menos de 5)"


@pytest.mark.cp("CP-44", "RF10", "Caja negra", "Sistema")
def test_panel_sin_casos_no_falla(at):
    """Con la base vacía el panel muestra un aviso y no lanza excepciones."""
    entrar(at)
    at.session_state["pagina"] = "Panel para Bienestar"
    at.run()
    assert not at.exception


# ------------------------------------------------------------------ DEFECTOS CORREGIDOS (DEF-03 a DEF-06)
@pytest.mark.cp("CP-45", "RNF03", "Caja negra", "Sistema")
def test_def03_el_rol_equipo_no_ve_casos(at):
    """Diseño P5: un usuario con rol «Equipo» no ve «Casos guardados» en el menú y, si la pide, recibe acceso denegado."""
    base_datos.inicializar(at.ruta_bd, [("soporte", "clave-de-soporte-12", "Equipo")])
    entrar(at, "soporte", "clave-de-soporte-12")
    assert "Casos guardados" not in at.radio(key="pagina").options
    # Sesión de un usuario Equipo que pide la pantalla prohibida directamente (el control es del servidor, no del menú).
    forzada = AppTest.from_file(RUTA_APP, default_timeout=120)
    forzada.session_state["usuario"], forzada.session_state["rol"] = "soporte", "Equipo"
    forzada.session_state["pagina"] = "Casos guardados"
    forzada.run()
    assert any("denegado" in e.value.lower() for e in forzada.error)
    assert not forzada.dataframe
    assert any(f["accion"] == "acceso_denegado" for f in base_datos.listar_auditoria(at.ruta_bd, "soporte"))


@pytest.mark.cp("CP-46", "RNF03", "Caja negra", "Sistema")
def test_def04_el_bloqueo_sigue_en_una_sesion_nueva(at, tmp_path, monkeypatch):
    """Diseño P6: el bloqueo de 15 min es por cuenta; una sesión nueva del navegador no lo reinicia."""
    for _ in range(5):
        entrar(at, clave="incorrecta")
    nueva = AppTest.from_file(RUTA_APP, default_timeout=120).run()
    entrar(nueva)
    assert "usuario" not in nueva.session_state
    assert any("Demasiados intentos" in e.value for e in nueva.error)


@pytest.mark.cp("CP-47", "UC10", "Caja negra", "Sistema")
def test_def05_el_cambio_de_contrasena_persiste(at):
    """Diseño P7: con la temporal que emite el equipo se define la contraseña nueva y la anterior deja de funcionar."""
    temporal = base_datos.emitir_temporal(at.ruta_bd, "especialista", "equipo")
    boton(at, "¿Olvidó su contraseña?").click().run()
    boton(at, "Ya tengo mi contraseña temporal").click().run()
    next(t for t in at.text_input if t.key == "p1b_usuario").set_value("especialista")
    next(t for t in at.text_input if t.key == "p1b_temp").set_value(temporal)
    next(t for t in at.text_input if t.key == "p1b_nueva").set_value("NuevaClaveSegura12")
    next(t for t in at.text_input if t.key == "p1b_conf").set_value("NuevaClaveSegura12").run()
    boton(at, "Guardar contraseña nueva y entrar").click().run()
    assert at.session_state["usuario"] == "especialista"
    assert base_datos.autenticar(at.ruta_bd, "especialista", "bienestar2026") is None
    assert base_datos.autenticar(at.ruta_bd, "especialista", "NuevaClaveSegura12") == "Especialista"
    # la temporal es de un solo uso
    assert base_datos.restablecer_con_temporal(at.ruta_bd, "especialista", temporal, "OtraClaveSegura34")[0] is False


@pytest.mark.cp("CP-48", "UC02", "Caja negra", "Sistema")
def test_def06_guardar_avance_y_retomar(at):
    """Diseño P7: en P3 existe «Guardar avance y continuar después» y en Inicio «Retomar atención en pausa»."""
    entrar(at)
    a_nuevo_caso(at)
    aceptar_c1(at)
    at.radio(key="bsq_modo").set_value("Puntajes totales").run()
    assert any(b.label == "Guardar avance y continuar después" for b in at.button)
    numero(at, "BSQ total").set_value(123)
    numero(at, "DASS-21 Ansiedad").set_value(18)
    boton(at, "Guardar avance y continuar después").click().run()
    assert not at.exception and base_datos.leer_avance(at.ruta_bd, "especialista") is not None
    at.session_state["pagina"] = "Inicio"
    at.run()
    boton(at, "Retomar atención en pausa").click().run()
    assert at.session_state["paso"] == "datos" and at.radio(key="bsq_modo").value == "Puntajes totales"
    assert numero(at, "BSQ total").value == 123 and numero(at, "DASS-21 Ansiedad").value == 18
    assert base_datos.leer_avance(at.ruta_bd, "especialista") is None


# ------------------------------------------------------------------ MI PERFIL y administración de cuentas
@pytest.mark.cp("CP-49", "UC10", "Caja negra", "Sistema")
def test_mi_perfil_muestra_la_cuenta_y_cambia_la_contrasena(at):
    """UAT-07: en «Mi perfil» se ven usuario y rol, se cambia la contraseña con la actual y se registra la actividad."""
    entrar(at)
    at.session_state["pagina"] = "Mi perfil"
    at.run()
    assert not at.exception
    assert {m.label for m in at.metric} >= {"Usuario", "Rol", "Casos que he guardado"}
    next(t for t in at.text_input if t.key.startswith("perfil_actual")).set_value("bienestar2026")
    next(t for t in at.text_input if t.key.startswith("perfil_nueva")).set_value("ClaveNuevaSegura56")
    next(t for t in at.text_input if t.key.startswith("perfil_conf")).set_value("ClaveNuevaSegura56").run()
    boton(at, "Guardar contraseña nueva").click().run()
    assert any("actualizada" in x.value.lower() for x in at.success)
    assert base_datos.autenticar(at.ruta_bd, "especialista", "bienestar2026") is None
    assert base_datos.autenticar(at.ruta_bd, "especialista", "ClaveNuevaSegura56") == "Especialista"
    assert any(f["accion"] == "cambio_contrasena" for f in base_datos.listar_auditoria(at.ruta_bd, "especialista"))


@pytest.mark.cp("CP-50", "UC10", "Caja negra", "Sistema")
def test_mi_perfil_rechaza_la_contrasena_actual_incorrecta(at):
    """Con la contraseña actual equivocada el cambio se rechaza y la contraseña no cambia."""
    entrar(at)
    at.session_state["pagina"] = "Mi perfil"
    at.run()
    next(t for t in at.text_input if t.key.startswith("perfil_actual")).set_value("equivocada-1234")
    next(t for t in at.text_input if t.key.startswith("perfil_nueva")).set_value("ClaveNuevaSegura56")
    next(t for t in at.text_input if t.key.startswith("perfil_conf")).set_value("ClaveNuevaSegura56").run()
    boton(at, "Guardar contraseña nueva").click().run()
    assert any("actual no es correcta" in e.value for e in at.error)
    assert base_datos.autenticar(at.ruta_bd, "especialista", "bienestar2026") == "Especialista"


@pytest.mark.cp("CP-51", "RNF03", "Caja negra", "Sistema")
def test_el_equipo_emite_temporal_y_desbloquea_desde_su_pantalla(at):
    """El rol Equipo ve «Administración de cuentas», emite una temporal y desbloquea una cuenta bloqueada."""
    base_datos.inicializar(at.ruta_bd, [("soporte", "clave-de-soporte-12", "Equipo")])
    for _ in range(5):
        base_datos.iniciar_sesion(at.ruta_bd, "especialista", "mal")
    assert base_datos.estado_bloqueo(at.ruta_bd, "especialista") > 0
    entrar(at, "soporte", "clave-de-soporte-12")
    at.session_state["pagina"] = "Administración de cuentas"
    at.run()
    assert not at.exception
    at.selectbox(key="admin_cuenta").select("especialista").run()
    boton(at, "Emitir contraseña temporal").click().run()
    assert any(len(c.value) == 12 for c in at.code)
    boton(at, "Desbloquear cuenta").click().run()
    assert base_datos.estado_bloqueo(at.ruta_bd, "especialista") == 0
