"""Prototipo funcional del sistema de apoyo a la detección temprana del riesgo de TCA (UCSM).

Ejecutar:  streamlit run app.py
Usuario de demostración: especialista   Contraseña: bienestar2026

Herramienta de apoyo para el especialista de Bienestar Universitario. No emite diagnóstico clínico
ni contacta al estudiante: el resultado se muestra solo a la sesión autenticada del especialista.
"""

import json
import os
import time
from pathlib import Path

import pandas as pd
import streamlit as st

from aplicacion import base_datos, flujo, puntajes, seguridad
from modelo import registro

RAIZ = Path(__file__).resolve().parent
RUTA_BD = Path(os.environ.get("TCA_BD", RAIZ / "casos.db"))
RUTA_SECRETO = RAIZ / ".secreto"
ARCHIVO_MODELO = os.environ.get("TCA_MODELO", "modelo_division_97.joblib")
INACTIVIDAD_SEG = 15 * 60  # la sesión se cierra tras 15 min sin actividad
ES_DEMO = "demo" in RUTA_BD.name.lower()
USUARIOS_DEMO = [("especialista", "bienestar2026", "Especialista"), ("equipo", "equipo-demo-2026", "Equipo")]
PAGINAS_POR_ROL = {
    "Especialista": ["Inicio", "Nuevo caso", "Casos guardados", "Panel para Bienestar", "Mi perfil"],
    "Equipo": ["Inicio", "Administración de cuentas", "Mi perfil"],
}
DESCRIPCION_ROL = {
    "Especialista": "Atiende estudiantes, consulta los casos guardados y abre el panel para Bienestar.",
    "Equipo": "Administra las cuentas (contraseñas temporales y desbloqueos). No puede ver casos de estudiantes.",
}

DASS_ITEMS = [  # DASS-21 (Lovibond y Lovibond, 1995), versión en español de uso abierto
    "Me costó mucho relajarme",
    "Me di cuenta de que tenía la boca seca",
    "No podía sentir ningún sentimiento positivo",
    "Se me hizo difícil respirar",
    "Se me hizo difícil tomar la iniciativa para hacer cosas",
    "Reaccioné exageradamente en ciertas situaciones",
    "Sentí que mis manos temblaban",
    "He sentido que estaba gastando una gran cantidad de energía",
    "Estaba preocupado por situaciones en las cuales podía tener pánico o hacer el ridículo",
    "He sentido que no había nada que me ilusionara",
    "Me he sentido inquieto",
    "Se me hizo difícil relajarme",
    "Me sentí triste y deprimido",
    "No toleré nada que no me permitiera continuar con lo que estaba haciendo",
    "Sentí que estaba al punto de entrar en pánico",
    "No me pude entusiasmar por nada",
    "Sentí que valía muy poco como persona",
    "He tendido a sentirme enfadado con facilidad",
    "Sentí los latidos de mi corazón a pesar de no haber hecho ningún esfuerzo físico",
    "Tuve miedo sin razón",
    "Sentí que la vida no tenía ningún sentido",
]
DASS_OPCIONES = {
    0: "0 · No me aplicó",
    1: "1 · Me aplicó un poco",
    2: "2 · Me aplicó bastante",
    3: "3 · Me aplicó mucho",
}
BSQ_OPCIONES = {
    1: "1 · Nunca",
    2: "2 · Raramente",
    3: "3 · Algunas veces",
    4: "4 · A menudo",
    5: "5 · Muy a menudo",
    6: "6 · Siempre",
}

TEXTO_C1 = (
    "**Consentimiento informado (C1).** Antes de ingresar las respuestas, el especialista confirma que "
    "explicó al estudiante que se aplicará un cuestionario sobre imagen corporal y estado emocional, que su "
    "participación es voluntaria, que el resultado es una orientación para el especialista y no un diagnóstico, "
    "y que sus datos se tratan de forma confidencial conforme a la Ley N.° 29733."
)
TEXTO_C2 = (
    "**Consentimiento para guardar con código de estudiante (C2).** C2 significa que el estudiante aceptó que su caso se "
    "guarde asociado a su código de estudiante, para poder consultar su historial. Si no acepta C2, el caso puede "
    "guardarse de forma **anónima**: sin código de estudiante y con un código anónimo que asigna el sistema. "
    "Si no desea guardar nada, use «Descartar sin guardar»."
)
AVISO = (
    "Herramienta de apoyo al especialista. La banda proviene de un modelo (SVM) construido con los 122 estudiantes "
    "reales de Ingeniería de Sistemas de la UCSM, divididos en 77 de entrenamiento, 20 de validación y 25 de "
    "prueba; no es un diagnóstico ni reemplaza la evaluación profesional. "
    "Si el estudiante refiere ideas de hacerse daño, siga el protocolo de Bienestar Universitario."
)

SIGUIENTE_PASO = {
    "alta": "el perfil se parece mucho al de estudiantes con riesgo. Revise el caso con atención y decida la derivación fuera del sistema, según el protocolo de Bienestar.",
    "intermedia": "el resultado no es concluyente. Apóyese en la entrevista y en su criterio profesional; considere repetir la atención más adelante.",
    "baja": "el perfil se parece poco al de estudiantes con riesgo. Es un resultado tranquilizador, pero no descarta nada: si la entrevista sugiere dificultades, actúe según su criterio.",
}

st.set_page_config(page_title="Detección temprana de TCA · UCSM", page_icon="🩺", layout="wide")

ESTILO = """
<style>
.block-container {padding-top: 2rem; max-width: 1180px;}
h1, h2, h3 {letter-spacing: -0.01em; color: #0F3D3A;}
h1 {font-weight: 700;}
[data-testid="stMetric"] {background: #FFFFFF; border: 1px solid #D5E2DF; border-radius: 14px; padding: 14px 18px;
  box-shadow: 0 1px 2px rgba(15,61,58,.06);}
[data-testid="stMetricLabel"] p {font-size: .85rem; color: #4B6360;}
[data-testid="stMetricValue"] {color: #0F3D3A;}
[data-testid="stVerticalBlockBorderWrapper"] {border-radius: 14px;}
.stButton > button, .stDownloadButton > button {border-radius: 10px; font-weight: 600;}
.stButton > button[kind="primary"] {background: #0F766E; border: 0;}
.stButton > button[kind="primary"]:hover {background: #115E59;}
[data-testid="stSidebar"] .stRadio label {font-size: 1rem;}
[data-testid="stDataFrame"] {border: 1px solid #D5E2DF; border-radius: 12px;}
.marca {display:flex; align-items:center; justify-content:center; gap:.7rem; margin-bottom:.4rem;}
.marca .logo {width:46px; height:46px; border-radius:14px; background:linear-gradient(135deg,#0F766E,#14B8A6);
  display:flex; align-items:center; justify-content:center; color:white; font-size:1.5rem; font-weight:700;}
.pasos {display:flex; gap:.6rem; margin: .2rem 0 1.2rem 0; flex-wrap:wrap;}
.paso {flex:1; min-width:150px; padding:.6rem .9rem; border-radius:12px; background:#E9F0EE; color:#4B6360; font-size:.92rem;}
.paso b {display:inline-block; width:1.5rem; height:1.5rem; line-height:1.5rem; text-align:center; border-radius:50%;
  background:#C7D8D4; color:#0F3D3A; margin-right:.5rem; font-size:.85rem;}
.paso.activo {background:#0F766E; color:#FFFFFF;}
.paso.activo b {background:#FFFFFF; color:#0F766E;}
.paso.hecho b {background:#0F766E; color:#FFFFFF;}
.banda {border-radius:16px; padding:1.1rem 1.4rem; margin: .4rem 0 1rem 0; border-left: 10px solid;}
.banda .t {font-size:.8rem; letter-spacing:.08em; text-transform:uppercase; opacity:.8;}
.banda .v {font-size:1.9rem; font-weight:700; line-height:1.2;}
.banda.alta {background:#FDECEC; border-color:#C62828; color:#7F1D1D;}
.banda.intermedia {background:#FFF6DD; border-color:#D69E00; color:#6B4E00;}
.banda.baja {background:#E6F6EE; border-color:#1B8A5A; color:#0F4D33;}
.pie {font-size:.82rem; color:#5C706D;}
/* Usabilidad: objetivos táctiles grandes, foco visible y enlaces reconocibles */
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {min-height: 2.75rem;}
.stButton > button:focus-visible, .stDownloadButton > button:focus-visible, .stFormSubmitButton > button:focus-visible,
input:focus-visible, [data-baseweb="select"]:focus-within {outline: 3px solid #F59E0B !important; outline-offset: 2px;}
.stButton > button[kind="tertiary"] {color: #0F766E; text-decoration: underline; min-height: 2.25rem;}
.stButton > button:disabled {background: #DCE5E3 !important; color: #3A4F4C !important; border: 1px solid #AEBDBA !important; opacity: 1; cursor: not-allowed;}
/* Contraste: los textos pequeños (captions) se muestran sin transparencia y con color oscuro (≥ 4,5:1) */
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * {color: #34504D !important; opacity: 1 !important;}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"], [data-testid="stSidebar"] [data-testid="stCaptionContainer"] * {color: #D5EAE6 !important;}
</style>
"""


def aplicar_estilo():
    st.markdown(ESTILO, unsafe_allow_html=True)


def pasos(actual):
    nombres = ["Consentimiento", "Respuestas", "Resultado"]
    html = "".join(
        f"<div class='paso {'activo' if i == actual else 'hecho' if i < actual else ''}'><b>{i + 1}</b>{n}</div>"
        for i, n in enumerate(nombres)
    )
    st.markdown(f"<div class='pasos'>{html}</div>", unsafe_allow_html=True)


def tarjeta_banda(banda, puntaje):
    titulo = {"alta": "Banda alta", "intermedia": "Zona de duda", "baja": "Banda baja"}[banda]
    st.markdown(
        f"<div class='banda {banda}'><div class='t'>Banda de lectura</div>"
        f"<div class='v'>{titulo} <span style='font-size:1rem;font-weight:500'>· puntaje {puntaje:.2f}</span></div></div>",
        unsafe_allow_html=True,
    )


@st.cache_resource
def cargar_modelo():
    return registro.cargar(RAIZ / "modelo" / "artefactos", ARCHIVO_MODELO)


@st.cache_resource
def iniciar_bd():
    base_datos.inicializar(RUTA_BD, USUARIOS_DEMO)
    return True


def secreto():
    return seguridad.obtener_secreto(RUTA_SECRETO)


def items_bsq():
    """Texto de los ítems del BSQ-34: se lee de datos/items_bsq.json si el equipo lo completó."""
    ruta = RAIZ / "datos" / "items_bsq.json"
    try:
        lista = json.loads(ruta.read_text(encoding="utf-8"))
        if len(lista) == 34:
            return [t.strip() if isinstance(t, str) and t.strip() else None for t in lista]
    except (OSError, ValueError):
        pass
    return [None] * 34


# ---------------------------------------------------------------- P1 · inicio de sesión
def _cabecera_login():
    st.markdown(
        "<div class='marca'><div class='logo'>♥</div></div>"
        "<h1 style='text-align:center;margin-bottom:0.2rem'>Sistema de detección temprana de riesgo de TCA</h1>",
        unsafe_allow_html=True,
    )


def pantalla_login():
    _cabecera_login()
    _, centro, _ = st.columns([1, 1.4, 1])
    vista = st.session_state.get("vista_login", "login")
    with centro:
        if vista == "olvido":
            pantalla_olvido()
        elif vista == "cambio":
            pantalla_cambio_clave()
        else:
            with st.container(border=True):
                st.markdown("#### Iniciar sesión")
                with st.form("login", border=False):
                    usuario = st.text_input("Usuario", max_chars=50)
                    contrasena = st.text_input("Contraseña", type="password")
                    entrar = st.form_submit_button("Ingresar al sistema", type="primary", width="stretch")
                if st.session_state.pop("expirada", False):
                    st.warning("La sesión se cerró por 15 minutos de inactividad. Vuelva a ingresar.")
                if entrar:
                    r = base_datos.iniciar_sesion(RUTA_BD, usuario, contrasena)
                    if r["estado"] == "bloqueado":
                        st.error(
                            f"Demasiados intentos fallidos. Espere {r['faltan_seg'] // 60 + 1} min para volver a intentar."
                        )
                    elif r["estado"] == "ok":
                        st.session_state.usuario, st.session_state.rol = usuario.strip(), r["rol"]
                        st.rerun()
                    else:
                        st.error("Usuario o contraseña incorrectos.")
                if st.button("¿Olvidó su contraseña?", type="tertiary"):
                    st.session_state.vista_login = "olvido"
                    st.rerun()
            if ES_DEMO:  # en una instalación real las credenciales iniciales no se muestran en pantalla
                st.info("Credenciales de demostración: usuario **especialista**, contraseña **bienestar2026**.")


def pantalla_olvido():
    """P1a · Olvidé mi contraseña: el restablecimiento lo hace el equipo, que emite una contraseña temporal."""
    with st.container(border=True):
        st.markdown("#### Olvidé mi contraseña")
        st.markdown(
            "El sistema no envía correos ni usa formularios de recuperación. El restablecimiento lo hace el equipo:\n\n"
            "**A.** Avise al equipo del sistema que olvidó su contraseña.\n\n"
            "**B.** El equipo verifica su identidad.\n\n"
            "**C.** Recibe una contraseña temporal, de un solo uso y con vigencia de 24 horas.\n\n"
            "**D.** Ingrese con la temporal; el sistema le pedirá definir una contraseña nueva."
        )
        a, b = st.columns(2)
        if a.button("Ya tengo mi contraseña temporal", type="primary", width="stretch"):
            st.session_state.vista_login = "cambio"
            st.rerun()
        if b.button("Volver al inicio de sesión", width="stretch"):
            st.session_state.vista_login = "login"
            st.rerun()


def _reglas_contrasena(nueva, anterior, confirma):
    reglas = [
        *seguridad.reglas_contrasena(nueva, anterior),
        ("La confirmación coincide", bool(nueva) and nueva == confirma),
    ]
    for texto, ok in reglas:
        st.markdown(f"{'✔' if ok else '✖'} {texto}")
    return all(ok for _, ok in reglas)


def pantalla_cambio_clave():
    """P1b · Cambio obligatorio de contraseña con la temporal emitida por el equipo."""
    with st.container(border=True):
        st.markdown("#### Defina su contraseña nueva")
        usuario = st.text_input("Usuario", key="p1b_usuario", max_chars=50)
        temporal = st.text_input("Contraseña temporal", type="password", key="p1b_temp")
        nueva = st.text_input("Contraseña nueva", type="password", key="p1b_nueva")
        confirma = st.text_input("Confirmar contraseña nueva", type="password", key="p1b_conf")
        todo_ok = _reglas_contrasena(nueva, temporal, confirma)
        a, b = st.columns(2)
        if a.button(
            "Guardar contraseña nueva y entrar",
            type="primary",
            width="stretch",
            disabled=not (usuario and temporal and todo_ok),
        ):
            ok, mensaje, rol = base_datos.restablecer_con_temporal(RUTA_BD, usuario, temporal, nueva)
            if ok:
                st.session_state.usuario, st.session_state.rol = usuario.strip(), rol
                st.session_state.pop("vista_login", None)
                st.rerun()
            else:
                st.error(mensaje)
        if b.button("Cancelar", width="stretch"):
            st.session_state.vista_login = "login"
            st.rerun()


def ir_a(pagina):
    st.session_state.pagina = pagina


def retomar_atencion():
    """Vuelve al formulario con lo que el especialista dejó escrito (callback del botón de Inicio)."""
    guardado = base_datos.leer_avance(RUTA_BD, st.session_state.usuario)
    if not guardado:
        return
    reiniciar_caso()
    avance = guardado[1]
    st.session_state.avance_datos = avance
    st.session_state.bsq_modo = avance.get("modo", MODO_ITEMS)
    st.session_state.c1 = True  # el consentimiento ya se confirmó antes de pausar
    st.session_state.paso = "datos"
    st.session_state.pagina = "Nuevo caso"
    base_datos.borrar_avance(RUTA_BD, st.session_state.usuario)


def pantalla_inicio():
    """P7 · Inicio: ¿qué necesita hacer?"""
    st.title("Inicio")
    st.markdown("### ¿Qué necesita hacer?")
    if st.session_state.rol == "Equipo":
        tarjetas = [
            (
                "Administrar cuentas",
                "Emitir contraseñas temporales, desbloquear cuentas y revisar la actividad del sistema.",
                "Administración de cuentas",
                "Abrir administración",
            ),
            (
                "Ver mi perfil",
                "Revisar mis datos, cambiar mi contraseña o cerrar la sesión.",
                "Mi perfil",
                "Abrir mi perfil",
            ),
        ]
    else:
        tarjetas = [
            (
                "Atender a un estudiante",
                "Registrar el consentimiento, ingresar las respuestas y ver el resultado del caso.",
                "Nuevo caso",
                "Empezar atención",
            ),
            (
                "Consultar casos guardados",
                "Revisar los casos guardados, filtrar por banda o buscar un caso por su código.",
                "Casos guardados",
                "Ver casos guardados",
            ),
            (
                "Abrir el panel",
                "Ver las estadísticas de los casos atendidos y las conclusiones para Bienestar.",
                "Panel para Bienestar",
                "Abrir el panel",
            ),
        ]
    for col, (titulo, texto, destino, etiqueta_boton) in zip(st.columns(len(tarjetas)), tarjetas, strict=True):
        with col.container(border=True):
            st.markdown(f"**{titulo}**")
            st.caption(texto)
            st.button(etiqueta_boton, key=f"tarjeta_{destino}", on_click=ir_a, args=(destino,), width="stretch")
    if st.session_state.rol == "Especialista":
        pausa = base_datos.leer_avance(RUTA_BD, st.session_state.usuario)
        if pausa:
            with st.container(border=True):
                st.markdown("**Atención en pausa**")
                st.caption(
                    f"Dejó una atención sin terminar el {pausa[0]}. Las escalas se guardaron sin código de estudiante."
                )
                st.button("Retomar atención en pausa", type="primary", on_click=retomar_atencion)
        st.caption(f"Casos guardados hasta ahora: {base_datos.contar_casos(RUTA_BD)}")


def reiniciar_caso():
    for k in ("paso", "datos", "resultado", "bsq_modo", "avance_datos"):
        st.session_state.pop(k, None)
    for k in [k for k in st.session_state if str(k).startswith(("bsq_i", "dass_i", "f_"))]:
        st.session_state.pop(k, None)


# ---------------------------------------------------------------- P2 · consentimiento C1
def paso_consentimiento():
    pasos(0)
    st.subheader("Consentimiento informado")
    st.markdown(TEXTO_C1)
    ok = st.checkbox("Confirmo que el estudiante dio su consentimiento informado (C1)", key="c1")
    if st.button("Continuar a las respuestas", disabled=not ok, type="primary"):
        st.session_state.paso = "datos"
        st.rerun()


# ---------------------------------------------------------------- P3 · ingreso de respuestas
MODO_ITEMS = "Respuestas pregunta por pregunta"


def _indice(opciones, valor):
    return opciones.index(valor) if valor in opciones else None


def _campos_generales(previo=None):
    """Edad, sexo, año, peso y talla (dentro del formulario). `previo` trae lo guardado al pausar una atención."""
    previo = previo or {}
    c1, c2, c3, c4, c5 = st.columns(5)
    edad = c1.number_input("Edad (años)", min_value=0, max_value=100, value=int(previo.get("edad", 20)), step=1)
    sexo = c2.selectbox(
        "Sexo",
        ["Femenino", "Masculino"],
        index=_indice(["Femenino", "Masculino"], previo.get("sexo")),
        placeholder="Seleccione",
    )
    anio = c3.selectbox(
        "Año académico", [1, 2, 3, 4, 5], index=_indice([1, 2, 3, 4, 5], previo.get("anio")), placeholder="Seleccione"
    )
    peso = c4.number_input(
        "Peso (kg) · 0 si no hay dato", min_value=0.0, max_value=300.0, value=float(previo.get("peso") or 0.0), step=0.5
    )
    talla = c5.number_input(
        "Talla (m) · 0 si no hay dato",
        min_value=0.0,
        max_value=2.5,
        value=float(previo.get("talla") or 0.0),
        step=0.01,
        format="%.2f",
    )
    return {"edad": int(edad), "sexo": sexo or None, "anio": anio or None, "peso": peso, "talla": talla}


def _campos_item_a_item(entrada, previo=None):
    """BSQ-34 y DASS-21 pregunta por pregunta."""
    previo = previo or {}
    textos = items_bsq()
    opc_bsq, opc_dass = [None, *BSQ_OPCIONES], [None, *DASS_OPCIONES]
    bsq_previo = previo.get("bsq") or [None] * 34
    dass_previo = previo.get("dass") or [None] * 21
    with st.expander("BSQ-34 · 34 preguntas (1 = Nunca … 6 = Siempre)", expanded=True):
        st.caption("Transcriba las respuestas del cuestionario BSQ-34 aplicado al estudiante.")
        bsq = [
            st.selectbox(
                textos[i] or f"Pregunta {i + 1} del BSQ",
                opc_bsq,
                index=opc_bsq.index(bsq_previo[i]) if bsq_previo[i] in opc_bsq else 0,
                key=f"bsq_i{i}",
                format_func=lambda v: "Seleccione" if v is None else BSQ_OPCIONES[v],
            )
            for i in range(34)
        ]
    with st.expander("DASS-21 · 21 afirmaciones (0 a 3, referidas a la última semana)", expanded=True):
        dass = [
            st.selectbox(
                texto,
                opc_dass,
                index=opc_dass.index(dass_previo[i]) if dass_previo[i] in opc_dass else 0,
                key=f"dass_i{i}",
                format_func=lambda v: "Seleccione" if v is None else DASS_OPCIONES[v],
            )
            for i, texto in enumerate(DASS_ITEMS)
        ]
    entrada["_bsq"], entrada["_dass"] = bsq, dass


def _campos_totales(entrada, previo=None):
    """Puntajes totales ya calculados."""
    previo = previo or {}
    sub = previo.get("dass_sub") or {}
    st.caption("Ingrese los puntajes ya calculados: BSQ de 34 a 204; subescalas del DASS-21 de 0 a 42 (suma × 2).")
    b1, b2, b3, b4 = st.columns(4)
    entrada["bsq_total"] = int(
        b1.number_input("BSQ total", min_value=0, max_value=300, value=int(previo.get("bsq_total", 80)), step=1)
    )
    entrada["dass_sub"] = {
        "D": int(b2.number_input("DASS-21 Depresión", min_value=0, max_value=60, value=int(sub.get("D", 10)), step=2)),
        "A": int(b3.number_input("DASS-21 Ansiedad", min_value=0, max_value=60, value=int(sub.get("A", 10)), step=2)),
        "S": int(b4.number_input("DASS-21 Estrés", min_value=0, max_value=60, value=int(sub.get("S", 10)), step=2)),
    }


def _mostrar_faltantes(entrada):
    """Avisa qué preguntas quedaron sin responder. Devuelve True si falta alguna."""
    tb = items_bsq()
    faltan_b = [(tb[i] or f"Pregunta {i + 1}")[:60] for i, v in enumerate(entrada["_bsq"]) if v is None]
    faltan_d = [DASS_ITEMS[i][:60] for i, v in enumerate(entrada["_dass"]) if v is None]
    if faltan_b:
        st.error("Faltan respuestas del BSQ en las preguntas: " + " · ".join(f"«{t}…»" for t in faltan_b))
    if faltan_d:
        st.error("Faltan respuestas del DASS-21 en las preguntas: " + " · ".join(f"«{t}…»" for t in faltan_d))
    return bool(faltan_b or faltan_d)


def _clasificar(entrada):
    """Valida, clasifica y pasa al resultado; si hay errores los muestra todos."""
    datos, resultado, errores = flujo.atender(entrada, cargar_modelo())
    for e in errores:
        st.error(e)
    if errores:
        return
    st.session_state.datos, st.session_state.resultado = datos, resultado
    st.session_state.paso = "resultado"
    st.rerun()


def _avance_de(modo, entrada):
    """Lo escrito hasta ahora, para guardarlo al pausar (nunca incluye el código del estudiante)."""
    avance = {
        "modo": modo,
        "general": {k: entrada.get(k) for k in ("edad", "sexo", "anio", "peso", "talla")},
    }
    if modo == MODO_ITEMS:
        avance["bsq"], avance["dass"] = entrada.get("_bsq"), entrada.get("_dass")
    else:
        avance["totales"] = {"bsq_total": entrada.get("bsq_total"), "dass_sub": entrada.get("dass_sub")}
    return avance


def _pausar_atencion(modo, entrada):
    base_datos.guardar_avance(RUTA_BD, st.session_state.usuario, _avance_de(modo, entrada))
    reiniciar_caso()
    st.session_state.pop("c1", None)
    st.session_state.pausada = True
    st.rerun()


def paso_datos():
    pasos(1)
    st.subheader("Ingreso de respuestas")
    modo = st.radio("¿Cómo ingresará las escalas?", [MODO_ITEMS, "Puntajes totales"], horizontal=True, key="bsq_modo")
    previo = st.session_state.get("avance_datos") or {}
    with st.form("form_datos"):
        entrada = _campos_generales(previo.get("general"))
        if modo == MODO_ITEMS:
            _campos_item_a_item(entrada, previo)
        else:
            _campos_totales(entrada, previo.get("totales"))
        a, b, _ = st.columns([1, 1.6, 2])
        enviado = a.form_submit_button("Calcular riesgo", type="primary")
        pausado = b.form_submit_button("Guardar avance y continuar después")
    if pausado:
        _pausar_atencion(modo, entrada)
        return
    if not enviado:
        return
    if modo == MODO_ITEMS:
        if _mostrar_faltantes(entrada):
            return
        entrada["bsq"], entrada["dass"] = entrada.pop("_bsq"), entrada.pop("_dass")
    _clasificar(entrada)


# ---------------------------------------------------------------- P4 · resultado y guardado
def _valor_factor(f):
    if f["valor"] is None:
        return "sin dato (se imputa)"
    if f["factor"].startswith("Sexo"):
        return "Femenino" if f["valor"] == 1 else "Masculino"
    return f"{f['valor']:g}"


def _mostrar_resultado(d, r):
    """Banda, puntaje, escala y los tres factores SHAP."""
    tarjeta_banda(r["banda"], r["probabilidad"])
    st.progress(
        min(max(r["probabilidad"], 0.0), 1.0),
        text=f"Escala de lectura: puntaje {r['probabilidad']:.2f} (0 = perfil muy distinto al de riesgo, 1 = muy parecido)",
    )
    st.markdown("**Qué hacer con este resultado:** " + SIGUIENTE_PASO[r["banda"]])
    m1, m2, m3 = st.columns(3)
    m1.metric(
        "Puntaje del modelo", f"{r['probabilidad']:.2f}", help="Ordena el riesgo; no es una probabilidad calibrada."
    )
    m2.metric("BSQ total", d["bsq_total"], puntajes.categoria_bsq(d["bsq_total"]))
    m3.metric("IMC", "sin dato" if d["imc"] is None else d["imc"])
    st.markdown("**Los tres datos que más influyeron en este resultado**")
    tabla = pd.DataFrame(
        [
            {
                "Factor": f["factor"].replace(" (1 = mujer)", ""),
                "Valor del estudiante": _valor_factor(f),
                "Efecto": f"{f['efecto']} el riesgo",
                "Aporte (puntos)": f"{f['aporte']:+.2f}",
            }
            for f in r["detalle"]
        ]
    )
    st.dataframe(tabla, hide_index=True, width="stretch")
    st.caption(
        "«Aporte» indica cuánto empujó ese dato el puntaje del modelo (SHAP): con signo positivo hacia más riesgo y "
        "con signo negativo hacia menos. Explica cómo razona el modelo, no es una causa clínica."
    )
    st.caption(f"Modelo versión {r['version']}. " + AVISO)


def _opciones_guardado():
    """Elige cómo guardar. Devuelve (con_codigo, c2, codigo, codigo_hash, atenciones_previas)."""
    st.markdown(TEXTO_C2)
    modo = st.radio(
        "¿Cómo se guarda este caso?",
        ["Con código de estudiante (requiere C2)", "Anónimo (código anónimo del sistema)"],
        key="modo_guardado",
    )
    if not modo.startswith("Con código"):
        st.info(
            "Se guardará sin código de estudiante. El sistema asignará un código anónimo (por ejemplo ANON-0001) "
            "para ubicar el caso; no permite vincularlo con otras atenciones."
        )
        return False, False, "", None, 0
    c2 = st.checkbox("El estudiante aceptó que su caso se guarde con su código de estudiante (C2)", key="c2")
    codigo = st.text_input(
        "Código del estudiante (solo números)",
        key="codigo",
        max_chars=12,
        help="Solo se guarda como huella irreversible (HMAC); no se puede leer después. Sirve para reunir todas las "
        "atenciones del mismo estudiante en un solo historial.",
    )
    ch, previas = None, 0
    if codigo.strip() and not seguridad.codigo_valido(codigo):
        st.error("El código del estudiante solo puede tener números.")
    elif codigo.strip():
        ch = seguridad.hash_codigo(codigo, secreto())
        previas = base_datos.contar_por_codigo(RUTA_BD, ch)
        if previas:
            st.info(f"Este código ya tiene {previas} atención(es) guardada(s). Este caso se agregará a su historial.")
        else:
            st.info("Es la primera atención guardada con este código: se creará su historial.")
    return True, c2, codigo, ch, previas


def _error_de_guardado(con_codigo, c2, codigo):
    """Mensaje si faltan requisitos para guardar con código; None si se puede guardar."""
    if not con_codigo:
        return None
    if not c2:
        return "Marque C2: el estudiante debe aceptar que su caso se guarde con su código."
    if not codigo.strip():
        return "Escriba el código del estudiante o elija guardar el caso como anónimo."
    if not seguridad.codigo_valido(codigo):
        return "El código del estudiante solo puede tener números."
    return None


def _guardar(d, r, ch, previas):
    anonimo = base_datos.guardar_caso(RUTA_BD, ch, st.session_state.usuario, d, r, r["version"])
    reiniciar_caso()
    for k in ("c1", "c2", "codigo", "modo_guardado"):
        st.session_state.pop(k, None)
    st.session_state.guardado = {"anonimo": anonimo, "n": previas + 1}
    st.rerun()


def paso_resultado():
    d, r = st.session_state.datos, st.session_state.resultado
    pasos(2)
    st.subheader("Resultado")
    _mostrar_resultado(d, r)
    st.divider()
    con_codigo, c2, codigo, ch, previas = _opciones_guardado()
    a, b, _ = st.columns([1.3, 1.5, 2.2])
    if a.button("Guardar caso", type="primary"):
        error = _error_de_guardado(con_codigo, c2, codigo)
        if error:
            st.error(error)
        else:
            _guardar(d, r, ch if con_codigo else None, previas)
    if b.button("Descartar sin guardar"):
        reiniciar_caso()
        st.session_state.pop("c1", None)
        st.rerun()


def pantalla_nuevo_caso():
    st.title("Nuevo caso")
    if st.session_state.pop("pausada", False):
        st.success(
            "Avance guardado. Cuando quiera continuar, vaya a «Inicio» y pulse «Retomar atención en pausa». "
            "El consentimiento (C1) ya quedó confirmado para esta atención."
        )
    guardado = st.session_state.pop("guardado", False)
    if guardado:
        if guardado["anonimo"]:
            st.success(
                f"Caso guardado con el código anónimo **{guardado['anonimo']}** (anótelo para ubicarlo). "
                "Puede registrar otro o consultarlo en «Casos guardados»."
            )
        else:
            st.success(
                f"Caso guardado en el historial del estudiante (atención n.º {guardado['n']}). "
                "Para verlo, vaya a «Casos guardados» → «Historial de un estudiante»."
            )
    paso = st.session_state.get("paso", "c1")
    if paso == "c1":
        paso_consentimiento()
    elif paso == "datos":
        paso_datos()
    else:
        paso_resultado()


# ---------------------------------------------------------------- P5 · casos guardados
BANDAS = ("baja", "intermedia", "alta")
NOMBRE_BANDA = {"baja": "Banda baja", "intermedia": "Zona de duda", "alta": "Banda alta"}


def pantalla_casos():
    st.title("Casos guardados")
    tab_todos, tab_hist = st.tabs(["Todos los casos", "Historial de un estudiante"])
    with tab_todos:
        casos_todos()
    with tab_hist:
        historial_estudiante()


def casos_todos():
    c1, c2 = st.columns([2, 2])
    bandas = c1.multiselect("Banda", list(BANDAS), default=list(BANDAS), format_func=lambda b: NOMBRE_BANDA[b])
    codigo = c2.text_input("Buscar un caso anónimo (ej. ANON-0001)")
    anon = codigo.strip() or None
    filas = base_datos.listar_casos(RUTA_BD, bandas, None, anon, usuario=st.session_state.usuario)
    if not filas:
        st.info("No hay casos guardados con ese filtro.")
        return
    df = pd.DataFrame(filas).rename(
        columns={
            "fecha": "Fecha",
            "anio": "Año",
            "sexo": "Sexo",
            "edad_rango": "Edad",
            "imc": "IMC",
            "bsq_total": "BSQ",
            "dass_d": "DASS-D",
            "dass_a": "DASS-A",
            "dass_s": "DASS-E",
            "codigo_anonimo": "Código anónimo",
            "probabilidad": "Puntaje",
            "banda": "Banda",
            "factor_1": "Factor 1",
            "factor_2": "Factor 2",
            "factor_3": "Factor 3",
            "version_modelo": "Modelo",
            "con_codigo": "Tipo",
        }
    )
    df["Tipo"] = df["Tipo"].map({1: "Con código de estudiante", 0: "Anónimo"})
    df["Banda"] = df["Banda"].map(NOMBRE_BANDA)
    st.caption(f"{len(df)} caso(s). Los códigos de estudiante no se muestran: solo sirven para buscar un historial.")
    st.dataframe(df.drop(columns=["id"]), hide_index=True, width="stretch")
    st.download_button(
        "Descargar CSV",
        df.drop(columns=["id"]).to_csv(index=False).encode("utf-8"),
        file_name="casos_guardados.csv",
        mime="text/csv",
    )


def historial_estudiante():
    st.markdown(
        "Escriba el código del estudiante (solo números) para ver **todas sus atenciones** reunidas en un solo "
        "historial. El código no se muestra ni se puede leer después: solo se usa para buscar."
    )
    with st.form("form_historial", border=False):
        codigo = st.text_input("Código del estudiante", max_chars=12, placeholder="Solo números")
        buscar = st.form_submit_button("Buscar historial", type="primary")
    if buscar:
        st.session_state.hist_codigo = codigo
    codigo = st.session_state.get("hist_codigo", "")
    if not codigo.strip():
        return
    if not seguridad.codigo_valido(codigo):
        st.error("El código del estudiante solo puede tener números.")
        return
    filas = base_datos.historial(RUTA_BD, seguridad.hash_codigo(codigo, secreto()), usuario=st.session_state.usuario)
    if not filas:
        st.info(
            "No hay atenciones guardadas con ese código. Revise que esté bien escrito; el historial solo existe si el "
            "caso se guardó con código de estudiante (C2)."
        )
        return
    n = len(filas)
    st.success(f"Este estudiante tiene **{n} atención(es)** guardada(s).")
    primero, ultimo = filas[0], filas[-1]
    m1, m2, m3 = st.columns(3)
    m1.metric("Primera atención", primero["fecha"][:10], NOMBRE_BANDA[primero["banda"]], delta_color="off")
    m2.metric("Última atención", ultimo["fecha"][:10], NOMBRE_BANDA[ultimo["banda"]], delta_color="off")
    if n > 1:
        cambio = ultimo["probabilidad"] - primero["probabilidad"]
        m3.metric(
            "Cambio del puntaje",
            f"{ultimo['probabilidad']:.2f}",
            f"{cambio:+.2f} desde la primera",
            delta_color="inverse",
            help="Si el puntaje sube, el perfil se parece más al de estudiantes con riesgo.",
        )
        serie = pd.DataFrame(
            {"Puntaje del modelo": [f["probabilidad"] for f in filas]},
            index=[f"{i + 1}.ª · {f['fecha'][:10]}" for i, f in enumerate(filas)],
        )
        st.markdown("**Cómo cambió el puntaje entre atenciones**")
        st.line_chart(serie, y_label="Puntaje (0 a 1)", x_label="Atención")
    else:
        m3.metric("Puntaje", f"{ultimo['probabilidad']:.2f}")
        st.caption(
            "Solo hay una atención. El historial crece cuando se guardan nuevas atenciones con este mismo código."
        )
    tabla = pd.DataFrame(
        [
            {
                "N.º": i + 1,
                "Fecha": f["fecha"],
                "Banda": NOMBRE_BANDA[f["banda"]],
                "Puntaje": round(f["probabilidad"], 2),
                "BSQ": f["bsq_total"],
                "Depresión": f["dass_d"],
                "Ansiedad": f["dass_a"],
                "Estrés": f["dass_s"],
                "IMC": f["imc"],
                "Factor principal": _factor_nombre(f["factor_1"] or ""),
            }
            for i, f in enumerate(filas)
        ]
    )
    st.markdown("**Atenciones del estudiante**")
    st.dataframe(tabla, hide_index=True, width="stretch")
    st.download_button(
        "Descargar historial (CSV)",
        tabla.to_csv(index=False).encode("utf-8-sig"),
        file_name="historial_estudiante.csv",
        mime="text/csv",
    )


# ---------------------------------------------------------------- P6 · panel para Bienestar
def oculta(n):
    """Privacidad: no se muestran grupos de menos de 5 casos."""
    return "— (menos de 5)" if n < 5 else str(n)


def _factor_nombre(texto):
    return str(texto).split(" (sube")[0].split(" (baja")[0]


def conclusiones(df):
    """Frases para Bienestar a partir de los casos guardados (solo agregados, n ≥ 5)."""
    n = len(df)
    c = []
    alta, dud = int((df["banda"] == "alta").sum()), int((df["banda"] == "intermedia").sum())
    if alta >= 5:
        c.append(
            f"De {n} casos atendidos, **{alta} ({100 * alta / n:.0f} %)** quedaron en banda alta: son los primeros a revisar."
        )
    else:
        c.append(f"De {n} casos atendidos, menos de 5 quedaron en banda alta (no se detalla por privacidad).")
    if dud >= 5:
        c.append(f"**{dud}** casos están en zona de duda: conviene apoyarse en la entrevista antes de decidir.")
    por_anio = df.groupby("anio").agg(n=("banda", "size"), alta=("banda", lambda x: (x == "alta").sum()))
    por_anio = por_anio[por_anio["n"] >= 5]
    if len(por_anio) >= 2:
        por_anio["p"] = por_anio["alta"] / por_anio["n"]
        top = por_anio["p"].idxmax()
        c.append(
            f"El **{int(top)}.º año** tiene la mayor proporción en banda alta ({100 * por_anio.loc[top, 'p']:.0f} % de sus casos): "
            "ahí convendría reforzar la orientación o la prevención."
        )
    por_sexo = df.groupby("sexo").agg(n=("banda", "size"), alta=("banda", lambda x: (x == "alta").sum()))
    por_sexo = por_sexo[por_sexo["n"] >= 5]
    if len(por_sexo) == 2:
        p = por_sexo["alta"] / por_sexo["n"]
        c.append(f"En banda alta por sexo: {', '.join(f'{k} {100 * v:.0f} %' for k, v in p.items())}.")
    top_f = df[df["banda"] == "alta"]["factor_1"].dropna().map(_factor_nombre).value_counts()
    if len(top_f) and top_f.iloc[0] >= 5:
        c.append(
            f"En banda alta, el dato que más influye en el resultado es **{top_f.index[0]}** ({int(top_f.iloc[0])} casos)."
        )
    c.append("Son lecturas del grupo atendido: no son un diagnóstico ni permiten identificar a ningún estudiante.")
    return c


def pantalla_panel():
    st.title("Panel para Bienestar Universitario")
    st.caption("Resumen de los casos atendidos en el sistema. No muestra nombres ni códigos de estudiantes.")
    df = pd.DataFrame(base_datos.listar_casos(RUTA_BD))
    if df.empty:
        st.info("Todavía no hay casos guardados. Cuando se guarden casos, aquí aparecerá su resumen.")
        return

    with st.expander("¿Qué significa cada banda?"):
        st.markdown(
            "- **Banda alta:** el perfil se parece mucho al de estudiantes con riesgo. Es el primero a revisar.\n"
            "- **Zona de duda:** el resultado no es claro. Conviene apoyarse en la entrevista.\n"
            "- **Banda baja:** el perfil se parece poco al de estudiantes con riesgo.\n\n"
            "La banda es una orientación para el especialista; no es un diagnóstico."
        )

    f1, f2 = st.columns(2)
    anio = f1.selectbox(
        "Ver el año", ["Todos", 1, 2, 3, 4, 5], format_func=lambda x: "Todos los años" if x == "Todos" else f"{x}.º año"
    )
    sexo = f2.selectbox(
        "Ver el sexo", ["Todos", "Femenino", "Masculino"], format_func=lambda x: "Ambos" if x == "Todos" else x
    )
    if anio != "Todos":
        df = df[df["anio"] == anio]
    if sexo != "Todos":
        df = df[df["sexo"] == sexo]
    n = len(df)
    if n < 5:
        st.info(f"Con este filtro hay {n} caso(s). Para cuidar la privacidad, el resumen se muestra desde 5 casos.")
        return
    st.caption(f"Último caso guardado: {df['fecha'].max()}")

    # 1. Lo principal, en cuatro cifras
    st.markdown("### Lo principal")
    c = st.columns(4)
    c[0].metric("Estudiantes atendidos", n)
    ayuda = {
        "alta": "Los primeros a revisar",
        "intermedia": "Resultado poco claro",
        "baja": "Perfil poco parecido al de riesgo",
    }
    for col, b in zip(c[1:], ("alta", "intermedia", "baja"), strict=True):
        k = int((df["banda"] == b).sum())
        col.metric(
            NOMBRE_BANDA[b],
            oculta(k),
            None if k < 5 else f"{100 * k / n:.0f} % del total",
            delta_color="off",
            help=ayuda[b],
        )

    # 2. Qué hacer
    st.markdown("### Qué conclusiones se sacan")
    for t in conclusiones(df):
        st.markdown(f"- {t}")

    # 3. Un solo gráfico claro
    st.markdown("### ¿En qué año hay más casos en banda alta?")
    por_anio = df.groupby("anio").agg(Casos=("banda", "size"), Alta=("banda", lambda x: int((x == "alta").sum())))
    por_anio = por_anio[por_anio["Casos"] >= 5]
    if len(por_anio):
        graf = pd.DataFrame({"% de casos en banda alta": (100 * por_anio["Alta"] / por_anio["Casos"]).round(0)})
        graf.index = [f"{int(i)}.º año" for i in graf.index]
        st.bar_chart(graf, y_label="% en banda alta", x_label="Año académico")
        st.caption(
            "Cada barra muestra qué porcentaje de los estudiantes de ese año quedó en banda alta. "
            "Los años con menos de 5 casos no se muestran."
        )
    else:
        st.info("Ningún año tiene todavía 5 casos con este filtro.")

    # 4. Detalles, plegados
    with st.expander("Ver los números por año"):
        tabla = pd.crosstab(df["anio"], df["banda"]).reindex(columns=BANDAS, fill_value=0)
        mostrar = tabla.map(oculta)
        mostrar.index = [f"{i}.º año" for i in mostrar.index]
        mostrar.columns = [NOMBRE_BANDA[b] for b in mostrar.columns]
        st.dataframe(mostrar, width="stretch")
        resumen_csv = mostrar.copy()
        resumen_csv.insert(0, "Casos del filtro", n)
        st.download_button(
            "Descargar esta tabla (CSV)",
            resumen_csv.to_csv().encode("utf-8-sig"),
            file_name="resumen_panel.csv",
            mime="text/csv",
        )

    with st.expander("Ver cómo se comparan los puntajes entre bandas"):
        medias = df.groupby("banda").agg(
            Casos=("banda", "size"),
            BSQ=("bsq_total", "mean"),
            Depresión=("dass_d", "mean"),
            Ansiedad=("dass_a", "mean"),
            Estrés=("dass_s", "mean"),
        )
        medias = medias[medias["Casos"] >= 5].reindex([b for b in BANDAS if b in medias.index])
        if len(medias):
            medias.index = [NOMBRE_BANDA[b] for b in medias.index]
            medias = medias.rename(columns={"BSQ": "Insatisfacción con el cuerpo (BSQ)"})
            st.dataframe(medias.round(1), width="stretch")
            st.caption(
                "Promedio de los puntajes de los estudiantes de cada banda. Un puntaje más alto significa más "
                "malestar. Solo se muestran las bandas con 5 casos o más."
            )
        else:
            st.info("Ninguna banda tiene todavía 5 casos.")

    with st.expander("Cómo se calculó cada cifra"):
        alta = int((df["banda"] == "alta").sum())
        ejemplo = (
            f"{alta} ÷ {n} × 100 = {100 * alta / n:.0f} %"
            if alta >= 5
            else "(se muestra cuando el grupo tiene 5 casos o más)"
        )
        st.markdown(
            "- **Estudiantes atendidos:** casos guardados que cumplen el año y el sexo elegidos.\n"
            f"- **Porcentajes:** casos de la banda ÷ casos atendidos × 100. Por ejemplo, banda alta: {ejemplo}.\n"
            "- **Bandas:** el sistema asigna una banda a cada caso cuando se atiende; aquí solo se cuentan, no se recalculan.\n"
            "- **Porcentaje por año:** casos en banda alta de ese año ÷ casos de ese año × 100.\n"
            "- **Promedios:** suma de los puntajes de la banda ÷ número de casos de esa banda.\n"
            "- **Privacidad:** los grupos de menos de 5 casos no se muestran, porque con tan pocos podría reconocerse a una "
            "persona. Tampoco aparecen nombres, documentos ni códigos de estudiante."
        )


# ---------------------------------------------------------------- principal
# ---------------------------------------------------------------- Mi perfil
ACCIONES = {
    "inicio_sesion": "Inicio de sesión",
    "intento_fallido": "Intento de ingreso fallido",
    "cambio_contrasena": "Cambio de contraseña",
    "restablecer_contrasena": "Restablecimiento de contraseña",
    "emitir_temporal": "Contraseña temporal emitida",
    "desbloquear_cuenta": "Cuenta desbloqueada",
    "guardar_caso": "Caso guardado",
    "consultar_casos": "Consulta de casos",
    "consultar_historial": "Consulta de historial",
    "pausar_atencion": "Atención en pausa",
    "abrir_pagina": "Pantalla abierta",
    "acceso_denegado": "Acceso denegado",
}


def _tabla_actividad(filas):
    return pd.DataFrame(
        [
            {"Fecha": f["fecha"], "Acción": ACCIONES.get(f["accion"], f["accion"]), "Detalle": f["detalle"] or ""}
            for f in filas
        ]
    )


def pantalla_perfil():
    """Mi perfil: datos de la cuenta, lo que permite el rol, cambio de contraseña, actividad reciente y cierre de sesión."""
    st.title("Mi perfil")
    datos = base_datos.perfil(RUTA_BD, st.session_state.usuario)
    if not datos:
        st.error("No se encontró la cuenta de esta sesión. Cierre la sesión y vuelva a ingresar.")
        return
    with st.container(border=True):
        st.markdown("#### Mi cuenta")
        columnas = st.columns(3 if datos["rol"] == "Especialista" else 2)
        columnas[0].metric("Usuario", datos["usuario"])
        columnas[1].metric("Rol", datos["rol"])
        if datos["rol"] == "Especialista":
            columnas[2].metric("Casos que he guardado", datos["casos_guardados"])
        st.caption(
            f"Cuenta creada el {datos['creado'] or 'sin fecha'} · último ingreso {datos['ultimo_acceso'] or 'sin registro'}. "
            "La sesión se cierra sola tras 15 minutos sin actividad."
        )
        st.markdown(f"**Qué puede hacer mi rol.** {DESCRIPCION_ROL.get(datos['rol'], '')}")
    with st.container(border=True):
        st.markdown("#### Cambiar mi contraseña")
        n = st.session_state.get("perfil_n", 0)
        actual = st.text_input("Contraseña actual", type="password", key=f"perfil_actual_{n}")
        nueva = st.text_input("Contraseña nueva", type="password", key=f"perfil_nueva_{n}")
        confirma = st.text_input("Confirmar contraseña nueva", type="password", key=f"perfil_conf_{n}")
        todo_ok = _reglas_contrasena(nueva, actual, confirma)
        if st.button("Guardar contraseña nueva", type="primary", disabled=not (actual and todo_ok)):
            ok, mensaje = base_datos.cambiar_contrasena(RUTA_BD, st.session_state.usuario, actual, nueva)
            if ok:
                st.session_state.perfil_n = n + 1
                st.session_state.perfil_ok = True
                st.rerun()
            else:
                st.error(mensaje)
        if st.session_state.pop("perfil_ok", False):
            st.success("Contraseña actualizada. Úsela la próxima vez que ingrese.")
    with st.container(border=True):
        st.markdown("#### Mi actividad reciente")
        if datos["actividad"]:
            st.dataframe(_tabla_actividad(datos["actividad"]), hide_index=True, width="stretch")
        else:
            st.caption("Todavía no hay actividad registrada.")
        st.caption("El registro anota qué se hizo y cuándo; nunca guarda códigos de estudiante ni datos clínicos.")
    if st.button("Cerrar sesión", key="cerrar_perfil"):
        st.session_state.clear()
        st.rerun()


# ---------------------------------------------------------------- Administración de cuentas (rol Equipo)
def pantalla_administracion():
    st.title("Administración de cuentas")
    usuarios = base_datos.listar_usuarios(RUTA_BD)
    tabla = pd.DataFrame(
        [
            {
                "Usuario": u["usuario"],
                "Rol": u["rol"],
                "Creada": u["creado"],
                "Último ingreso": u["ultimo_acceso"] or "",
                "Estado": "Bloqueada" if u["bloqueada"] else "Activa",
                "Temporal vigente": "Sí" if u["temporal_vigente"] else "No",
            }
            for u in usuarios
        ]
    )
    st.dataframe(tabla, hide_index=True, width="stretch")
    nombres = [u["usuario"] for u in usuarios]
    with st.container(border=True):
        st.markdown("#### Contraseña temporal y desbloqueo")
        elegido = st.selectbox("Cuenta", nombres, key="admin_cuenta")
        a, b = st.columns(2)
        if a.button("Emitir contraseña temporal", type="primary", width="stretch"):
            temporal = base_datos.emitir_temporal(RUTA_BD, elegido, st.session_state.usuario)
            st.warning(
                "Entregue esta contraseña en persona, después de verificar la identidad. Vale 24 horas, se usa una sola "
                "vez y no se vuelve a mostrar."
            )
            st.code(temporal, language=None)
        if b.button("Desbloquear cuenta", width="stretch"):
            base_datos.desbloquear(RUTA_BD, elegido, st.session_state.usuario)
            st.success(f"La cuenta «{elegido}» quedó desbloqueada.")
    with st.container(border=True):
        st.markdown("#### Actividad reciente del sistema")
        st.dataframe(
            _tabla_actividad(base_datos.listar_auditoria(RUTA_BD, limite=30)), hide_index=True, width="stretch"
        )


def main():
    aplicar_estilo()
    iniciar_bd()
    if "usuario" not in st.session_state:
        pantalla_login()
        return
    ahora = time.time()
    if ahora - st.session_state.get("ultima_actividad", ahora) > INACTIVIDAD_SEG:
        st.session_state.clear()
        st.session_state.expirada = True
        st.rerun()
    st.session_state.ultima_actividad = ahora
    if ES_DEMO:
        st.warning("BASE DE DEMOSTRACIÓN: los casos de esta base son simulados, no son estudiantes reales.")
    rol = st.session_state.rol
    paginas = PAGINAS_POR_ROL.get(rol, ["Inicio", "Mi perfil"])
    st.session_state.setdefault("pagina", "Inicio")
    if st.session_state.pagina not in paginas:  # control de acceso por rol (RBAC)
        base_datos.registrar_auditoria(RUTA_BD, st.session_state.usuario, "acceso_denegado", st.session_state.pagina)
        st.session_state.denegada = st.session_state.pagina
        st.session_state.pagina = "Inicio"
    with st.sidebar:
        st.markdown(f"**{st.session_state.usuario}** · {rol}")
        pagina = st.radio("Menú", paginas, key="pagina")
        if rol == "Especialista":
            st.caption(f"Casos guardados: {base_datos.contar_casos(RUTA_BD)}")
        if st.button("Cerrar sesión"):
            st.session_state.clear()
            st.rerun()
    denegada = st.session_state.pop("denegada", None)
    if denegada:
        st.error(f"Acceso denegado: el rol {rol} no puede abrir «{denegada}».")
    if pagina != st.session_state.get("ultima_pagina") and pagina in ("Casos guardados", "Panel para Bienestar"):
        base_datos.registrar_auditoria(RUTA_BD, st.session_state.usuario, "abrir_pagina", pagina)
    st.session_state.ultima_pagina = pagina
    {
        "Inicio": pantalla_inicio,
        "Nuevo caso": pantalla_nuevo_caso,
        "Casos guardados": pantalla_casos,
        "Panel para Bienestar": pantalla_panel,
        "Mi perfil": pantalla_perfil,
        "Administración de cuentas": pantalla_administracion,
    }[pagina]()


main()
