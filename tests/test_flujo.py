"""Pruebas del núcleo: puntajes, validación, modelo, banda, base de datos y seguridad.
Ejecutar desde la carpeta del proyecto:  python -m pytest -q"""

import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

import pytest  # noqa: E402

from aplicacion import base_datos, flujo, puntajes, seguridad  # noqa: E402
from modelo import registro  # noqa: E402


@pytest.fixture(scope="module")
def modelo():
    return registro.cargar(RAIZ / "modelo" / "artefactos")


def entrada(bsq_total=80, dass=(10, 10, 10), **kw):
    e = {
        "edad": 20,
        "sexo": "Femenino",
        "anio": 2,
        "peso": 60.0,
        "talla": 1.62,
        "bsq_total": bsq_total,
        "dass_sub": {"D": dass[0], "A": dass[1], "S": dass[2]},
    }
    e.update(kw)
    return e


def test_puntajes():
    assert puntajes.bsq_total([3] * 34) == 102
    assert puntajes.dass_subescalas([1] * 21) == {"D": 14, "A": 14, "S": 14}
    assert puntajes.imc(60, 1.60) == 23.4
    assert puntajes.imc(None, 1.6) is None


def test_validacion_lista_todos_los_errores():
    _, _, errores = flujo.atender(entrada(edad=15, bsq_total=10), None)
    assert len(errores) >= 2


def test_modelo_probabilidad_y_banda(modelo):
    _, bajo, _ = flujo.atender(entrada(bsq_total=40, dass=(2, 2, 4)), modelo)
    _, alto, _ = flujo.atender(entrada(bsq_total=150, dass=(30, 24, 28)), modelo)
    assert 0 <= bajo["probabilidad"] < alto["probabilidad"] <= 1
    assert bajo["banda"] == "baja" and alto["banda"] == "alta"
    assert len(alto["factores"]) == 3


def test_bsq_no_baja_la_probabilidad(modelo):
    ps = [flujo.atender(entrada(bsq_total=b), modelo)[1]["probabilidad"] for b in range(40, 200, 20)]
    assert all(b >= a - 1e-9 for a, b in zip(ps, ps[1:], strict=False))


def test_dato_faltante_no_detiene(modelo):
    _, r, errores = flujo.atender(entrada(peso=None, talla=None), modelo)
    assert not errores and 0 <= r["probabilidad"] <= 1


def test_determinista(modelo):
    a = flujo.atender(entrada(), modelo)[1]["probabilidad"]
    b = flujo.atender(entrada(), modelo)[1]["probabilidad"]
    assert a == b


def test_modelo_alterado_no_carga(tmp_path):
    import shutil

    carpeta = tmp_path / "art"
    shutil.copytree(RAIZ / "modelo" / "artefactos", carpeta)
    with open(carpeta / "modelo_division_97.joblib", "ab") as f:
        f.write(b"x")
    with pytest.raises(RuntimeError):
        registro.cargar(carpeta)


def test_base_datos_y_codigo(tmp_path, modelo):
    ruta = tmp_path / "t.db"
    base_datos.inicializar(ruta, [("especialista", "bienestar2026", "Especialista")])
    assert base_datos.autenticar(ruta, "especialista", "bienestar2026") == "Especialista"
    assert base_datos.autenticar(ruta, "especialista", "mal") is None
    datos, r, _ = flujo.atender(entrada(bsq_total=130), modelo)
    h = seguridad.hash_codigo("a-123", "secreto")
    assert h == seguridad.hash_codigo(" A-123 ", "secreto")
    base_datos.guardar_caso(ruta, h, "especialista", datos, r, r["version"])
    assert base_datos.contar_casos(ruta) == 1
    assert len(base_datos.listar_casos(ruta, codigo_hash=h)) == 1
    assert base_datos.listar_casos(ruta, bandas=["baja"], codigo_hash="otro") == []


def test_guardar_anonimo_y_con_codigo(tmp_path, modelo):
    ruta = tmp_path / "a.db"
    base_datos.inicializar(ruta, [("especialista", "bienestar2026", "Especialista")])
    datos, r, _ = flujo.atender(entrada(bsq_total=100), modelo)
    a1 = base_datos.guardar_caso(ruta, None, "especialista", datos, r, r["version"])
    a2 = base_datos.guardar_caso(ruta, None, "especialista", datos, r, r["version"])
    h = seguridad.hash_codigo("x1", "s")
    a3 = base_datos.guardar_caso(ruta, h, "especialista", datos, r, r["version"])
    assert (a1, a2, a3) == ("ANON-0001", "ANON-0002", None)
    filas = base_datos.listar_casos(ruta)
    assert len(filas) == 3 and sorted(f["con_codigo"] for f in filas) == [0, 0, 1]
    assert len(base_datos.listar_casos(ruta, codigo_anonimo="anon-0002")) == 1
    assert len(base_datos.listar_casos(ruta, codigo_hash=h)) == 1


def _crear_vieja(ruta, con_eat):
    import sqlite3

    con = sqlite3.connect(ruta)
    eat = "eat26_total INTEGER," if con_eat else ""
    cols_eat = ", eat26_total" if con_eat else ""
    val_eat = ", 30" if con_eat else ""
    con.executescript(f"""
    CREATE TABLE usuario (usuario TEXT PRIMARY KEY, contrasena TEXT NOT NULL, rol TEXT NOT NULL);
    CREATE TABLE caso (id INTEGER PRIMARY KEY AUTOINCREMENT, codigo_hash TEXT{"" if con_eat else " NOT NULL"}, fecha TEXT NOT NULL,
      especialista TEXT NOT NULL, anio INTEGER NOT NULL, sexo TEXT NOT NULL, edad_rango TEXT NOT NULL, imc REAL,
      bsq_total INTEGER NOT NULL, dass_d INTEGER NOT NULL, dass_a INTEGER NOT NULL, dass_s INTEGER NOT NULL, {eat}
      probabilidad REAL NOT NULL, banda TEXT NOT NULL, factor_1 TEXT, factor_2 TEXT, factor_3 TEXT,
      version_modelo TEXT NOT NULL);
    INSERT INTO caso (codigo_hash, fecha, especialista, anio, sexo, edad_rango, imc, bsq_total, dass_d, dass_a,
      dass_s, probabilidad, banda, factor_1, factor_2, factor_3, version_modelo{cols_eat})
      VALUES ('abc', '2026-11-10 23:00', 'especialista', 2, 'Femenino', '21-23', 22.0, 120, 20, 14, 18, 0.55, 'alta', 'a', 'b', 'c', '1.0.0'{val_eat});
    INSERT INTO caso (codigo_hash, fecha, especialista, anio, sexo, edad_rango, imc, bsq_total, dass_d, dass_a,
      dass_s, probabilidad, banda, factor_1, factor_2, factor_3, version_modelo{cols_eat})
      VALUES ({"NULL" if con_eat else "'def'"}, '2026-11-10 23:05', 'especialista', 3, 'Masculino', '21-23', 24.0, 60, 4, 4, 4, 0.2, 'baja', 'a', 'b', 'c', '1.0.0'{val_eat});
    """)
    con.commit()
    con.close()


@pytest.mark.parametrize("con_eat", [False, True])
def test_migracion_de_bases_anteriores(tmp_path, modelo, con_eat):
    """Las bases de versiones anteriores conservan sus casos y quedan con el esquema nuevo."""
    ruta = tmp_path / "vieja.db"
    _crear_vieja(ruta, con_eat)
    base_datos.inicializar(ruta, [("especialista", "bienestar2026", "Especialista")])
    filas = base_datos.listar_casos(ruta)
    assert len(filas) == 2 and all("eat26_total" not in f for f in filas)
    sin = [f for f in filas if not f["con_codigo"]]
    assert all(f["codigo_anonimo"] for f in sin)
    datos, r, _ = flujo.atender(entrada(), modelo)
    base_datos.guardar_caso(ruta, None, "especialista", datos, r, r["version"])
    assert base_datos.contar_casos(ruta) == 3


def test_codigo_de_estudiante_solo_numeros():
    assert seguridad.codigo_valido("20260001")
    assert seguridad.codigo_valido(" 123 ")
    for malo in ("", "   ", "A-123", "2026 0001", "12.5", "２０２６", "1" * 13, "20260001x"):
        assert not seguridad.codigo_valido(malo)


def test_historial_reune_atenciones_del_mismo_codigo(tmp_path, modelo):
    ruta = tmp_path / "h.db"
    base_datos.inicializar(ruta)
    h, otro = seguridad.hash_codigo("20260001", "s"), seguridad.hash_codigo("20260002", "s")
    for i in range(3):
        d, r, _ = flujo.atender(
            {
                "edad": 20,
                "sexo": "Femenino",
                "anio": 2,
                "peso": 55,
                "talla": 1.6,
                "bsq_total": 70 + 30 * i,
                "dass_sub": {"D": 4, "A": 4, "S": 4},
            },
            modelo,
        )
        base_datos.guardar_caso(ruta, h, "e", d, r, r["version"], f"2026-0{i + 1}-01 10:00")
    base_datos.guardar_caso(ruta, otro, "e", d, r, r["version"])
    assert base_datos.contar_por_codigo(ruta, h) == 3
    hist = base_datos.historial(ruta, h)
    assert [f["fecha"][:7] for f in hist] == ["2026-01", "2026-02", "2026-03"]
    assert base_datos.contar_por_codigo(ruta, "nadie") == 0 and base_datos.historial(ruta, "nadie") == []
