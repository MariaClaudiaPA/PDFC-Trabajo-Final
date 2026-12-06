# -*- coding: utf-8 -*-
"""Persistencia local en SQLite (el diseño prevé PostgreSQL en Supabase como mejora posterior).
Todas las consultas son parametrizadas. No se guardan nombres ni documentos.

Un caso se guarda de dos maneras. Con código de estudiante (consentimiento C2): se guarda solo su HMAC en
codigo_hash y permite consultar el historial. Anónimo: no hay código de estudiante y el sistema asigna un código
anónimo propio (ANON-0001, ANON-0002, …) en codigo_anonimo. Son dos códigos distintos.
"""
import sqlite3
from contextlib import closing
from datetime import datetime

from .seguridad import hash_contrasena, verificar_contrasena

TABLA_USUARIO = """
CREATE TABLE IF NOT EXISTS usuario (
    usuario TEXT PRIMARY KEY,
    contrasena TEXT NOT NULL,
    rol TEXT NOT NULL
);
"""

COLUMNAS_CASO = ("id", "codigo_hash", "codigo_anonimo", "fecha", "especialista", "anio", "sexo", "edad_rango", "imc",
                 "bsq_total", "dass_d", "dass_a", "dass_s", "probabilidad", "banda", "factor_1", "factor_2",
                 "factor_3", "version_modelo")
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


INDICE = ("CREATE INDEX IF NOT EXISTS ix_caso_codigo ON caso(codigo_hash);"
          "CREATE INDEX IF NOT EXISTS ix_caso_anonimo ON caso(codigo_anonimo);")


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
    con.execute(f"INSERT INTO caso_nuevo ({comunes}) SELECT {comunes} FROM caso")
    con.execute("DROP TABLE caso")
    con.execute("ALTER TABLE caso_nuevo RENAME TO caso")
    sin_codigo = con.execute("SELECT id FROM caso WHERE codigo_hash IS NULL AND codigo_anonimo IS NULL ORDER BY id").fetchall()
    for fila in sin_codigo:
        con.execute("UPDATE caso SET codigo_anonimo = ? WHERE id = ?", (_siguiente_anonimo(con), fila["id"]))


def inicializar(ruta, usuarios_demo=()):
    """Crea las tablas y los usuarios de demostración [(usuario, contraseña, rol), …] si no existen."""
    with closing(conectar(ruta)) as con:
        con.executescript(TABLA_USUARIO)
        con.executescript(_crear_caso("caso"))
        _migrar(con)
        con.executescript(INDICE)
        for usuario, contrasena, rol in usuarios_demo:
            existe = con.execute("SELECT 1 FROM usuario WHERE usuario = ?", (usuario,)).fetchone()
            if not existe:
                con.execute("INSERT INTO usuario (usuario, contrasena, rol) VALUES (?, ?, ?)",
                            (usuario, hash_contrasena(contrasena), rol))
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
            (codigo_hash or None, anonimo, fecha or datetime.now().strftime("%Y-%m-%d %H:%M"), especialista, d["anio"],
             d["sexo"], d["edad_rango"], d["imc"], d["bsq_total"], d["dass"]["D"], d["dass"]["A"], d["dass"]["S"],
             round(r["probabilidad"], 3), r["banda"], f[0], f[1], f[2], version_modelo))
        con.commit()
    return anonimo


def listar_casos(ruta, bandas=None, codigo_hash=None, codigo_anonimo=None):
    sql = ("SELECT id, fecha, anio, sexo, edad_rango, imc, bsq_total, dass_d, dass_a, dass_s, "
           "probabilidad, banda, factor_1, factor_2, factor_3, version_modelo, codigo_anonimo, "
           "(codigo_hash IS NOT NULL) AS con_codigo FROM caso")
    cond, par = [], []
    if bandas:
        cond.append("banda IN (%s)" % ",".join("?" * len(bandas)))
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
        return [dict(x) for x in con.execute(sql, par).fetchall()]


def contar_casos(ruta):
    with closing(conectar(ruta)) as con:
        return con.execute("SELECT COUNT(*) AS n FROM caso").fetchone()["n"]


def contar_por_codigo(ruta, codigo_hash):
    """Cuántas atenciones hay guardadas con ese código de estudiante (0 si no hay)."""
    if not codigo_hash:
        return 0
    with closing(conectar(ruta)) as con:
        return con.execute("SELECT COUNT(*) AS n FROM caso WHERE codigo_hash = ?", (codigo_hash,)).fetchone()["n"]


def historial(ruta, codigo_hash):
    """Todas las atenciones de un mismo código de estudiante, de la más antigua a la más reciente."""
    return list(reversed(listar_casos(ruta, codigo_hash=codigo_hash))) if codigo_hash else []
