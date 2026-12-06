"""Persistencia local en SQLite (el diseño prevé PostgreSQL en Supabase como mejora posterior).
Todas las consultas son parametrizadas. No se guardan nombres ni documentos.

Un caso se guarda de dos maneras. Con código de estudiante (consentimiento C2): se guarda solo su HMAC en
codigo_hash y permite consultar el historial. Anónimo: no hay código de estudiante y el sistema asigna un código
anónimo propio (ANON-0001, ANON-0002, …) en codigo_anonimo. Son dos códigos distintos.
"""

import json
import sqlite3
import time
from contextlib import closing
from datetime import datetime

from . import seguridad
from .seguridad import hash_contrasena, verificar_contrasena

ROLES = ("Especialista", "Equipo")
MAX_INTENTOS, BLOQUEO_SEG = 5, 15 * 60  # 5 intentos fallidos bloquean la cuenta 15 minutos
VIGENCIA_TEMPORAL_H = 24  # la contraseña temporal vale 24 horas y es de un solo uso

TABLA_USUARIO = """
CREATE TABLE IF NOT EXISTS usuario (
    usuario TEXT PRIMARY KEY,
    contrasena TEXT NOT NULL,
    rol TEXT NOT NULL
);
"""

TABLAS_CUENTA = """
CREATE TABLE IF NOT EXISTS bloqueo (
    usuario TEXT PRIMARY KEY,
    fallos INTEGER NOT NULL DEFAULT 0,
    hasta REAL NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS auditoria (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    fecha TEXT NOT NULL,
    usuario TEXT NOT NULL,
    accion TEXT NOT NULL,
    detalle TEXT
);
CREATE TABLE IF NOT EXISTS avance (
    usuario TEXT PRIMARY KEY,
    fecha TEXT NOT NULL,
    datos TEXT NOT NULL
);
"""
COLUMNAS_USUARIO_NUEVAS = {
    "creado": "TEXT",
    "ultimo_acceso": "TEXT",
    "temporal": "TEXT",
    "temporal_vence": "REAL",
}

COLUMNAS_CASO = (
    "id",
    "codigo_hash",
    "codigo_anonimo",
    "fecha",
    "especialista",
    "anio",
    "sexo",
    "edad_rango",
    "imc",
    "bsq_total",
    "dass_d",
    "dass_a",
    "dass_s",
    "probabilidad",
    "banda",
    "factor_1",
    "factor_2",
    "factor_3",
    "version_modelo",
)
PREFIJO_ANONIMO = "ANON-"


def _crear_caso(nombre):
    return f"""
CREATE TABLE IF NOT EXISTS {nombre} (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    codigo_hash TEXT,
    codigo_anonimo TEXT,
    fecha TEXT NOT NULL,
    especialista TEXT NOT NULL,
    anio INTEGER NOT NULL,
    sexo TEXT NOT NULL,
    edad_rango TEXT NOT NULL,
    imc REAL,
    bsq_total INTEGER NOT NULL,
    dass_d INTEGER NOT NULL,
    dass_a INTEGER NOT NULL,
    dass_s INTEGER NOT NULL,
    probabilidad REAL NOT NULL,
    banda TEXT NOT NULL,
    factor_1 TEXT, factor_2 TEXT, factor_3 TEXT,
    version_modelo TEXT NOT NULL
);
"""


INDICE = (
    "CREATE INDEX IF NOT EXISTS ix_caso_codigo ON caso(codigo_hash);"
    "CREATE INDEX IF NOT EXISTS ix_caso_anonimo ON caso(codigo_anonimo);"
)


def conectar(ruta):
    con = sqlite3.connect(str(ruta))
    con.row_factory = sqlite3.Row
    return con


def _siguiente_anonimo(con):
    n = con.execute("SELECT COUNT(*) FROM caso WHERE codigo_anonimo IS NOT NULL").fetchone()[0]
    return f"{PREFIJO_ANONIMO}{n + 1:04d}"


def _migrar(con):
    """Actualiza una base de una versión anterior sin perder casos: codigo_hash pasa a ser opcional, se agrega
    codigo_anonimo (los casos sin código de estudiante reciben uno) y se quita el EAT-26."""
    info = {f["name"]: f for f in con.execute("PRAGMA table_info(caso)").fetchall()}
    if not info:
        return
    if set(info) == set(COLUMNAS_CASO) and not info["codigo_hash"]["notnull"]:
        return
    comunes = ", ".join(c for c in COLUMNAS_CASO if c in info)
    con.executescript(_crear_caso("caso_nuevo"))
    # Las columnas salen de la constante COLUMNAS_CASO (no de datos del usuario): no hay entrada externa en la consulta.
    con.execute(f"INSERT INTO caso_nuevo ({comunes}) SELECT {comunes} FROM caso")  # noqa: S608  # nosec B608
    con.execute("DROP TABLE caso")
    con.execute("ALTER TABLE caso_nuevo RENAME TO caso")
    sin_codigo = con.execute(
        "SELECT id FROM caso WHERE codigo_hash IS NULL AND codigo_anonimo IS NULL ORDER BY id"
    ).fetchall()
    for fila in sin_codigo:
        con.execute("UPDATE caso SET codigo_anonimo = ? WHERE id = ?", (_siguiente_anonimo(con), fila["id"]))


def _migrar_usuario(con):
    """Agrega a la tabla usuario las columnas de perfil y de contraseña temporal si la base es anterior."""
    existentes = {f["name"] for f in con.execute("PRAGMA table_info(usuario)")}
    for nombre, tipo in COLUMNAS_USUARIO_NUEVAS.items():
        if nombre not in existentes:
            con.execute(f"ALTER TABLE usuario ADD COLUMN {nombre} {tipo}")  # noqa: S608  # nosec B608


def _ahora_texto():
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def inicializar(ruta, usuarios_demo=()):
    """Crea las tablas y los usuarios de demostración [(usuario, contraseña, rol), …] si no existen."""
    with closing(conectar(ruta)) as con:
        con.executescript(TABLA_USUARIO)
        _migrar_usuario(con)
        con.executescript(TABLAS_CUENTA)
        con.executescript(_crear_caso("caso"))
        _migrar(con)
        con.executescript(INDICE)
        for usuario, contrasena, rol in usuarios_demo:
            existe = con.execute("SELECT 1 FROM usuario WHERE usuario = ?", (usuario,)).fetchone()
            if not existe:
                con.execute(
                    "INSERT INTO usuario (usuario, contrasena, rol, creado) VALUES (?, ?, ?, ?)",
                    (usuario, hash_contrasena(contrasena), rol, _ahora_texto()),
                )
        con.execute("UPDATE usuario SET creado = ? WHERE creado IS NULL", (_ahora_texto(),))
        con.commit()


def autenticar(ruta, usuario, contrasena):
    """Devuelve el rol si las credenciales son válidas; None si no."""
    with closing(conectar(ruta)) as con:
        fila = con.execute("SELECT contrasena, rol FROM usuario WHERE usuario = ?", (usuario.strip(),)).fetchone()
    if fila and verificar_contrasena(contrasena, fila["contrasena"]):
        return fila["rol"]
    return None


def guardar_caso(ruta, codigo_hash, especialista, d, r, version_modelo, fecha=None):
    """d: datos del caso; r: resultado. Con codigo_hash (HMAC del código de estudiante) el caso queda asociado a
    ese código; con None es anónimo y recibe un código anónimo. Devuelve el código anónimo (o None)."""
    f = (r["factores"] + ["", "", ""])[:3]
    with closing(conectar(ruta)) as con:
        anonimo = None if codigo_hash else _siguiente_anonimo(con)
        con.execute(
            "INSERT INTO caso (codigo_hash, codigo_anonimo, fecha, especialista, anio, sexo, edad_rango, imc, "
            "bsq_total, dass_d, dass_a, dass_s, probabilidad, banda, factor_1, factor_2, factor_3, version_modelo) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                codigo_hash or None,
                anonimo,
                fecha or datetime.now().strftime("%Y-%m-%d %H:%M"),
                especialista,
                d["anio"],
                d["sexo"],
                d["edad_rango"],
                d["imc"],
                d["bsq_total"],
                d["dass"]["D"],
                d["dass"]["A"],
                d["dass"]["S"],
                round(r["probabilidad"], 3),
                r["banda"],
                f[0],
                f[1],
                f[2],
                version_modelo,
            ),
        )
        _auditar(con, especialista, "guardar_caso", "anónimo" if codigo_hash is None else "con código de estudiante")
        con.commit()
    return anonimo


def listar_casos(ruta, bandas=None, codigo_hash=None, codigo_anonimo=None, usuario=None):
    """Casos guardados con filtros. Si se indica el usuario que consulta, la consulta queda en la auditoría."""
    sql = (
        "SELECT id, fecha, anio, sexo, edad_rango, imc, bsq_total, dass_d, dass_a, dass_s, "
        "probabilidad, banda, factor_1, factor_2, factor_3, version_modelo, codigo_anonimo, "
        "(codigo_hash IS NOT NULL) AS con_codigo FROM caso"
    )
    cond, par = [], []
    if bandas:
        cond.append(f"banda IN ({','.join('?' * len(bandas))})")
        par += list(bandas)
    if codigo_hash:
        cond.append("codigo_hash = ?")
        par.append(codigo_hash)
    if codigo_anonimo:
        cond.append("codigo_anonimo = ?")
        par.append(codigo_anonimo.strip().upper())
    if cond:
        sql += " WHERE " + " AND ".join(cond)
    sql += " ORDER BY id DESC"
    with closing(conectar(ruta)) as con:
        filas = [dict(x) for x in con.execute(sql, par).fetchall()]
        if usuario:
            filtro = (
                "por código de estudiante" if codigo_hash else "por código anónimo" if codigo_anonimo else "general"
            )
            _auditar(con, usuario, "consultar_casos", f"{filtro}; {len(filas)} resultado(s)")
            con.commit()
    return filas


def contar_casos(ruta):
    with closing(conectar(ruta)) as con:
        return con.execute("SELECT COUNT(*) AS n FROM caso").fetchone()["n"]


def contar_por_codigo(ruta, codigo_hash):
    """Cuántas atenciones hay guardadas con ese código de estudiante (0 si no hay)."""
    if not codigo_hash:
        return 0
    with closing(conectar(ruta)) as con:
        return con.execute("SELECT COUNT(*) AS n FROM caso WHERE codigo_hash = ?", (codigo_hash,)).fetchone()["n"]


def historial(ruta, codigo_hash, usuario=None):
    """Todas las atenciones de un mismo código de estudiante, de la más antigua a la más reciente.
    Si se indica el usuario que consulta, la consulta queda en la auditoría (sin guardar el código)."""
    if not codigo_hash:
        return []
    filas = list(reversed(listar_casos(ruta, codigo_hash=codigo_hash)))
    if usuario:
        registrar_auditoria(ruta, usuario, "consultar_historial", f"{len(filas)} atención(es)")
    return filas


# ---------------------------------------------------------------- auditoría (DEF-02)
def _auditar(con, usuario, accion, detalle=""):
    con.execute(
        "INSERT INTO auditoria (fecha, usuario, accion, detalle) VALUES (?,?,?,?)",
        (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), usuario, accion, detalle),
    )


def registrar_auditoria(ruta, usuario, accion, detalle=""):
    """Anota una acción del usuario. Nunca se guardan códigos de estudiante ni datos clínicos en el detalle."""
    with closing(conectar(ruta)) as con:
        _auditar(con, usuario, accion, detalle)
        con.commit()


def listar_auditoria(ruta, usuario=None, limite=50):
    sql, par = "SELECT fecha, usuario, accion, detalle FROM auditoria", []
    if usuario:
        sql += " WHERE usuario = ?"
        par.append(usuario)
    sql += " ORDER BY id DESC LIMIT ?"
    par.append(limite)
    with closing(conectar(ruta)) as con:
        return [dict(x) for x in con.execute(sql, par).fetchall()]


# ----------------------------------------------------- sesión, bloqueo por cuenta y contraseñas (DEF-04, DEF-05)
def _clave_bloqueo(usuario):
    return (usuario or "").strip().lower()


def estado_bloqueo(ruta, usuario, ahora=None):
    """Segundos que faltan para que la cuenta se desbloquee (0 si no está bloqueada)."""
    ahora = time.time() if ahora is None else ahora
    with closing(conectar(ruta)) as con:
        f = con.execute("SELECT hasta FROM bloqueo WHERE usuario = ?", (_clave_bloqueo(usuario),)).fetchone()
    return max(0, int(f["hasta"] - ahora)) if f else 0


def iniciar_sesion(ruta, usuario, contrasena, ahora=None):
    """Valida el ingreso y aplica el bloqueo por cuenta (5 fallos → 15 min), que persiste entre sesiones del navegador.

    Devuelve {"estado": "ok" | "incorrecto" | "bloqueado", "rol": ..., "faltan_seg": ...}. El bloqueo también se aplica
    a usuarios que no existen, para no revelar qué cuentas son válidas.
    """
    ahora = time.time() if ahora is None else ahora
    clave = _clave_bloqueo(usuario)
    with closing(conectar(ruta)) as con:
        b = con.execute("SELECT fallos, hasta FROM bloqueo WHERE usuario = ?", (clave,)).fetchone()
        if b and b["hasta"] > ahora:
            return {"estado": "bloqueado", "rol": None, "faltan_seg": int(b["hasta"] - ahora)}
        fila = con.execute(
            "SELECT contrasena, rol FROM usuario WHERE usuario = ?", ((usuario or "").strip(),)
        ).fetchone()
        if fila and verificar_contrasena(contrasena, fila["contrasena"]):
            if seguridad.es_hash_legado(fila["contrasena"]):
                con.execute(
                    "UPDATE usuario SET contrasena = ? WHERE usuario = ?",
                    (hash_contrasena(contrasena), usuario.strip()),
                )
            con.execute("UPDATE usuario SET ultimo_acceso = ? WHERE usuario = ?", (_ahora_texto(), usuario.strip()))
            con.execute("DELETE FROM bloqueo WHERE usuario = ?", (clave,))
            _auditar(con, usuario.strip(), "inicio_sesion", "correcto")
            con.commit()
            return {"estado": "ok", "rol": fila["rol"], "faltan_seg": 0}
        fallos = (b["fallos"] if b else 0) + 1
        hasta = ahora + BLOQUEO_SEG if fallos >= MAX_INTENTOS else 0
        con.execute(
            "INSERT INTO bloqueo (usuario, fallos, hasta) VALUES (?,?,?) "
            "ON CONFLICT(usuario) DO UPDATE SET fallos = excluded.fallos, hasta = excluded.hasta",
            (clave, 0 if hasta else fallos, hasta),
        )
        _auditar(con, clave or "(vacío)", "intento_fallido", "bloqueo de 15 min" if hasta else f"fallo {fallos}")
        con.commit()
    return {"estado": "incorrecto", "rol": None, "faltan_seg": 0}


def desbloquear(ruta, usuario, quien):
    with closing(conectar(ruta)) as con:
        con.execute("DELETE FROM bloqueo WHERE usuario = ?", (_clave_bloqueo(usuario),))
        _auditar(con, quien, "desbloquear_cuenta", usuario)
        con.commit()


def cambiar_contrasena(ruta, usuario, actual, nueva):
    """Cambio desde «Mi perfil»: exige la contraseña actual y cumplir la política. Devuelve (ok, mensaje)."""
    with closing(conectar(ruta)) as con:
        fila = con.execute("SELECT contrasena FROM usuario WHERE usuario = ?", (usuario,)).fetchone()
        if not fila or not verificar_contrasena(actual, fila["contrasena"]):
            _auditar(con, usuario, "cambio_contrasena", "rechazado: contraseña actual incorrecta")
            con.commit()
            return False, "La contraseña actual no es correcta."
        if not seguridad.contrasena_valida(nueva, actual):
            return False, "La contraseña nueva no cumple las reglas."
        con.execute(
            "UPDATE usuario SET contrasena = ?, temporal = NULL, temporal_vence = NULL WHERE usuario = ?",
            (hash_contrasena(nueva), usuario),
        )
        _auditar(con, usuario, "cambio_contrasena", "correcto")
        con.commit()
    return True, "Contraseña actualizada."


def emitir_temporal(ruta, usuario, quien, ahora=None):
    """El equipo emite una contraseña temporal de un solo uso con vigencia de 24 h. Devuelve la contraseña en claro
    (solo se muestra una vez; en la base queda su hash) o None si el usuario no existe."""
    ahora = time.time() if ahora is None else ahora
    with closing(conectar(ruta)) as con:
        if not con.execute("SELECT 1 FROM usuario WHERE usuario = ?", (usuario,)).fetchone():
            return None
        temporal = seguridad.generar_temporal()
        con.execute(
            "UPDATE usuario SET temporal = ?, temporal_vence = ? WHERE usuario = ?",
            (hash_contrasena(temporal), ahora + VIGENCIA_TEMPORAL_H * 3600, usuario),
        )
        _auditar(con, quien, "emitir_temporal", usuario)
        con.commit()
    return temporal


def restablecer_con_temporal(ruta, usuario, temporal, nueva, ahora=None):
    """Pantalla «Olvidé mi contraseña»: con la temporal vigente se define la contraseña nueva y la temporal se
    invalida. Devuelve (ok, mensaje, rol)."""
    ahora = time.time() if ahora is None else ahora
    usuario = (usuario or "").strip()
    with closing(conectar(ruta)) as con:
        fila = con.execute("SELECT temporal, temporal_vence, rol FROM usuario WHERE usuario = ?", (usuario,)).fetchone()
        valida = bool(
            fila
            and fila["temporal"]
            and fila["temporal_vence"] > ahora
            and verificar_contrasena(temporal, fila["temporal"])
        )
        if not valida:
            _auditar(con, usuario or "(vacío)", "restablecer_contrasena", "rechazado")
            con.commit()
            return False, "Usuario o contraseña temporal incorrectos, o la temporal ya venció.", None
        if not seguridad.contrasena_valida(nueva, temporal):
            return False, "La contraseña nueva no cumple las reglas.", None
        con.execute(
            "UPDATE usuario SET contrasena = ?, temporal = NULL, temporal_vence = NULL WHERE usuario = ?",
            (hash_contrasena(nueva), usuario),
        )
        con.execute("DELETE FROM bloqueo WHERE usuario = ?", (_clave_bloqueo(usuario),))
        _auditar(con, usuario, "restablecer_contrasena", "correcto")
        con.commit()
    return True, "Contraseña actualizada.", fila["rol"]


def perfil(ruta, usuario):
    """Datos de la sección «Mi perfil» (None si el usuario no existe)."""
    with closing(conectar(ruta)) as con:
        u = con.execute(
            "SELECT usuario, rol, creado, ultimo_acceso FROM usuario WHERE usuario = ?", (usuario,)
        ).fetchone()
        if not u:
            return None
        n = con.execute("SELECT COUNT(*) AS n FROM caso WHERE especialista = ?", (usuario,)).fetchone()["n"]
    datos = dict(u)
    datos["casos_guardados"] = n
    datos["actividad"] = listar_auditoria(ruta, usuario, 8)
    return datos


def listar_usuarios(ruta, ahora=None):
    """Cuentas para la pantalla del equipo. No incluye hashes."""
    ahora = time.time() if ahora is None else ahora
    with closing(conectar(ruta)) as con:
        filas = con.execute(
            "SELECT u.usuario, u.rol, u.creado, u.ultimo_acceso, u.temporal_vence, b.hasta "
            "FROM usuario u LEFT JOIN bloqueo b ON b.usuario = lower(u.usuario) ORDER BY u.usuario"
        ).fetchall()
    return [
        {
            "usuario": f["usuario"],
            "rol": f["rol"],
            "creado": f["creado"],
            "ultimo_acceso": f["ultimo_acceso"],
            "bloqueada": bool(f["hasta"] and f["hasta"] > ahora),
            "temporal_vigente": bool(f["temporal_vence"] and f["temporal_vence"] > ahora),
        }
        for f in filas
    ]


# ---------------------------------------------------------------- avance de una atención en pausa (DEF-06)
def guardar_avance(ruta, usuario, avance):
    """Guarda lo que el especialista ya escribió para retomarlo después (solo escalas, sin código de estudiante)."""
    with closing(conectar(ruta)) as con:
        con.execute(
            "INSERT INTO avance (usuario, fecha, datos) VALUES (?,?,?) "
            "ON CONFLICT(usuario) DO UPDATE SET fecha = excluded.fecha, datos = excluded.datos",
            (usuario, _ahora_texto(), json.dumps(avance, ensure_ascii=False)),
        )
        _auditar(con, usuario, "pausar_atencion", "")
        con.commit()


def leer_avance(ruta, usuario):
    """Devuelve (fecha, avance) o None si no hay una atención en pausa."""
    with closing(conectar(ruta)) as con:
        f = con.execute("SELECT fecha, datos FROM avance WHERE usuario = ?", (usuario,)).fetchone()
    return (f["fecha"], json.loads(f["datos"])) if f else None


def borrar_avance(ruta, usuario):
    with closing(conectar(ruta)) as con:
        con.execute("DELETE FROM avance WHERE usuario = ?", (usuario,))
        con.commit()
