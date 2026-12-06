"""Casos de prueba del Plan de Pruebas (Práctica 9), diseñados desde los requerimientos RF/RNF de las Prácticas 3 y 5.

Niveles: unitaria (función aislada) e integración (varios componentes juntos). Las pruebas del flujo completo desde la
interfaz están en test_interfaz.py. Ejecutar:  python -m pytest -q
"""

import hashlib
import shutil
import sqlite3
import statistics
import time
from pathlib import Path

import pytest

from aplicacion import base_datos, flujo, puntajes, seguridad, validacion
from modelo import deteccion, explicacion, registro

RAIZ = Path(__file__).resolve().parent.parent
USUARIO = [("especialista", "bienestar2026", "Especialista")]


@pytest.fixture(scope="module")
def modelo():
    return registro.cargar(RAIZ / "modelo" / "artefactos")


@pytest.fixture
def bd(tmp_path):
    ruta = tmp_path / "t.db"
    base_datos.inicializar(ruta, USUARIO)
    return ruta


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


# ------------------------------------------------------------------ RF03 · validación
@pytest.mark.cp("CP-05", "RF03", "Caja negra", "Unitaria")
def test_validacion_devuelve_todos_los_errores_a_la_vez():
    """Con edad, año, BSQ y DASS inválidos el sistema lista todos los errores en una sola respuesta."""
    d = {
        "edad": 15,
        "sexo": None,
        "anio": 9,
        "peso": None,
        "talla": None,
        "bsq_total": 10,
        "dass": {"D": 99, "A": 1, "S": 1},
    }
    assert len(validacion.validar(d)) == 5


@pytest.mark.cp("CP-06", "RF03", "Caja negra", "Unitaria")
@pytest.mark.parametrize(("edad", "valida"), [(17, False), (18, True), (60, True), (61, False)])
def test_validacion_valores_limite_de_edad(edad, valida):
    """La edad se acepta de 18 a 60 años; 17 y 61 se rechazan (valores límite)."""
    _, _, errores = flujo.atender(entrada(edad=edad), None) if not valida else (None, None, [])
    if valida:
        d, errs = flujo.preparar(entrada(edad=edad))
        assert errs == [] and d["edad"] == edad
    else:
        assert any("edad" in e.lower() for e in errores)


@pytest.mark.cp("CP-07", "RF03", "Caja negra", "Unitaria")
def test_peso_y_talla_deben_ir_juntos():
    """Peso sin talla (o talla sin peso) es un error; ambos vacíos es válido."""
    _, e1 = flujo.preparar(entrada(peso=60.0, talla=None))
    _, e2 = flujo.preparar(entrada(peso=None, talla=1.6))
    _, e3 = flujo.preparar(entrada(peso=None, talla=None))
    assert e1 and e2 and not e3


# ------------------------------------------------------------------ RF04 · preprocesamiento
@pytest.mark.cp("CP-09", "RF04", "Caja negra", "Integración")
def test_dato_faltante_no_detiene_la_clasificacion(modelo):
    """Sin peso ni talla el IMC queda vacío, se imputa y el sistema igual clasifica."""
    datos, r, errores = flujo.atender(entrada(peso=None, talla=None), modelo)
    assert not errores and datos["imc"] is None and 0 <= r["probabilidad"] <= 1


@pytest.mark.cp("CP-10", "RF04", "Caja blanca", "Unitaria")
@pytest.mark.parametrize(
    ("edad", "rango"), [(18, "18-20"), (20, "18-20"), (21, "21-23"), (23, "21-23"), (24, "24-26"), (27, "27 o más")]
)
def test_rango_de_edad_cubre_todas_las_ramas(edad, rango):
    """Se guarda el rango y no la edad exacta; se recorren las cuatro ramas de la función."""
    assert puntajes.rango_edad(edad) == rango


# ------------------------------------------------------------------ RF05 · puntajes
@pytest.mark.cp("CP-11", "RF05", "Caja blanca", "Unitaria")
def test_puntajes_bsq_dass_e_imc():
    """BSQ suma 34 ítems; DASS-21 suma 7 ítems por subescala y multiplica por 2; IMC = peso / talla²."""
    assert puntajes.bsq_total([3] * 34) == 102
    assert puntajes.dass_subescalas([1] * 21) == {"D": 14, "A": 14, "S": 14}
    assert puntajes.imc(60, 1.60) == 23.4 and puntajes.imc(None, 1.6) is None
    with pytest.raises(ValueError):
        puntajes.bsq_total([1] * 33)
    with pytest.raises(ValueError):
        puntajes.dass_subescalas([1] * 20)


@pytest.mark.cp("CP-12", "RF05", "Caja negra", "Integración")
def test_puntajes_contra_calculo_manual_de_10_casos():
    """Contraste con un cálculo independiente (suma por posición) de 10 estudiantes simulados."""
    import random

    azar = random.Random(7)  # noqa: S311
    grupos = {"D": (3, 5, 10, 13, 16, 17, 21), "A": (2, 4, 7, 9, 15, 19, 20), "S": (1, 6, 8, 11, 12, 14, 18)}
    for _ in range(10):
        bsq = [azar.randint(1, 6) for _ in range(34)]
        dass = [azar.randint(0, 3) for _ in range(21)]
        esperado = {k: 2 * sum(dass[i - 1] for i in v) for k, v in grupos.items()}
        d, errores = flujo.preparar(entrada() | {"bsq": bsq, "dass": dass, "bsq_total": None, "dass_sub": None})
        assert not errores and d["bsq_total"] == sum(bsq) and d["dass"] == esperado


# ------------------------------------------------------------------ RF06 · clasificación
@pytest.mark.cp("CP-13", "RF06", "Caja negra", "Integración")
def test_resultado_trae_puntaje_banda_y_version(modelo):
    """El resultado incluye puntaje entre 0 y 1, banda, tres factores y la versión del modelo."""
    _, r, _ = flujo.atender(entrada(bsq_total=150, dass=(30, 24, 28)), modelo)
    assert 0 <= r["probabilidad"] <= 1 and r["banda"] in ("baja", "intermedia", "alta")
    assert len(r["factores"]) == 3 and r["version"] == "1.0.0"


@pytest.mark.cp("CP-14", "RF06", "Caja negra", "Integración")
def test_mayor_bsq_no_baja_el_puntaje(modelo):
    """Al subir solo el BSQ el puntaje no disminuye (coherencia clínica básica)."""
    ps = [flujo.atender(entrada(bsq_total=b), modelo)[1]["probabilidad"] for b in range(40, 200, 20)]
    assert all(b >= a - 1e-9 for a, b in zip(ps, ps[1:], strict=False))


@pytest.mark.cp("CP-15", "RF06", "Caja blanca", "Unitaria")
def test_banda_en_los_tres_caminos_y_en_los_cortes(modelo):
    """La banda es alta desde el corte alto, baja por debajo del corte bajo e intermedia en medio (valores límite)."""
    lo, hi = modelo["umbral_bajo"], modelo["umbral_alto"]
    assert deteccion.banda(modelo, hi) == "alta" and deteccion.banda(modelo, hi - 1e-6) == "intermedia"
    assert deteccion.banda(modelo, lo) == "intermedia" and deteccion.banda(modelo, lo - 1e-6) == "baja"
    assert deteccion.banda(modelo, 0.0) == "baja" and deteccion.banda(modelo, 1.0) == "alta"


@pytest.mark.cp("CP-16", "RF06", "Caja blanca", "Unitaria")
def test_modelo_alterado_no_se_carga(tmp_path):
    """Si el archivo del modelo cambia un solo byte, el SHA-256 no coincide y el sistema se niega a cargarlo."""
    carpeta = tmp_path / "art"
    shutil.copytree(RAIZ / "modelo" / "artefactos", carpeta)
    with open(carpeta / "modelo_division_97.joblib", "ab") as f:
        f.write(b"x")
    with pytest.raises(RuntimeError):
        registro.cargar(carpeta)


@pytest.mark.cp("CP-17", "RF06", "Caja blanca", "Unitaria")
def test_zona_de_duda_se_abre_cuando_hay_un_solo_corte(modelo):
    """El modelo vigente tiene un solo corte (0.419); el registro abre una zona de duda de ±0.04 alrededor."""
    assert modelo["umbral_alto"] - modelo["umbral_bajo"] == pytest.approx(2 * registro.ZONA_DUDA)


# ------------------------------------------------------------------ RF07 · guardado
@pytest.mark.cp("CP-18", "RF07", "Caja negra", "Integración")
def test_guardado_anonimo_asigna_codigos_correlativos(bd, modelo):
    """Dos casos anónimos reciben ANON-0001 y ANON-0002; un caso con código de estudiante no recibe código anónimo."""
    datos, r, _ = flujo.atender(entrada(bsq_total=100), modelo)
    a1 = base_datos.guardar_caso(bd, None, "especialista", datos, r, r["version"])
    a2 = base_datos.guardar_caso(bd, None, "especialista", datos, r, r["version"])
    a3 = base_datos.guardar_caso(bd, seguridad.hash_codigo("20260001", "s"), "especialista", datos, r, r["version"])
    assert (a1, a2, a3) == ("ANON-0001", "ANON-0002", None)


@pytest.mark.cp("CP-19", "RF07", "Caja negra", "Integración")
def test_el_codigo_del_estudiante_no_queda_en_la_base(bd, modelo):
    """Tras guardar con código 20260001, el archivo de la base no contiene ese número ni el hash simple del número."""
    datos, r, _ = flujo.atender(entrada(bsq_total=100), modelo)
    base_datos.guardar_caso(bd, seguridad.hash_codigo("20260001", "secreto"), "especialista", datos, r, r["version"])
    crudo = Path(bd).read_bytes()
    assert b"20260001" not in crudo
    assert hashlib.sha256(b"20260001").hexdigest().encode() not in crudo


@pytest.mark.cp("CP-20", "RF07", "Caja blanca", "Unitaria")
def test_hmac_normaliza_y_depende_del_secreto():
    """El mismo código con espacios o minúsculas da el mismo HMAC; otro secreto da otro HMAC; solo se admiten dígitos."""
    assert seguridad.hash_codigo(" 20260001 ", "s1") == seguridad.hash_codigo("20260001", "s1")
    assert seguridad.hash_codigo("20260001", "s1") != seguridad.hash_codigo("20260001", "s2")
    assert seguridad.codigo_valido("20260001") and not seguridad.codigo_valido("A-123")
    assert not seguridad.codigo_valido("") and not seguridad.codigo_valido("1" * 13)


# ------------------------------------------------------------------ RF09 · consulta
@pytest.mark.cp("CP-21", "RF09", "Caja negra", "Integración")
def test_historial_por_codigo_ordenado_de_antiguo_a_reciente(bd, modelo):
    """Tres atenciones del mismo código aparecen juntas, de la más antigua a la más reciente."""
    h = seguridad.hash_codigo("20260002", "s")
    for i, b in enumerate((90, 120, 150)):
        datos, r, _ = flujo.atender(entrada(bsq_total=b), modelo)
        base_datos.guardar_caso(bd, h, "especialista", datos, r, r["version"], fecha=f"2026-11-1{i} 10:00")
    hist = base_datos.historial(bd, h)
    assert [x["bsq_total"] for x in hist] == [90, 120, 150] and base_datos.contar_por_codigo(bd, h) == 3


@pytest.mark.cp("CP-22", "RF09", "Caja negra", "Integración")
def test_filtro_por_banda(bd, modelo):
    """El filtro por banda devuelve solo los casos de esa banda."""
    for b, dass in ((40, (2, 2, 4)), (170, (36, 30, 34))):
        datos, r, _ = flujo.atender(entrada(bsq_total=b, dass=dass), modelo)
        base_datos.guardar_caso(bd, None, "especialista", datos, r, r["version"])
    assert {x["banda"] for x in base_datos.listar_casos(bd, bandas=["alta"])} == {"alta"}
    assert {x["banda"] for x in base_datos.listar_casos(bd, bandas=["baja"])} == {"baja"}


@pytest.mark.cp("CP-23", "RNF03", "Caja negra", "Integración")
@pytest.mark.parametrize("carga", ["' OR '1'='1", "ANON-0001'; DROP TABLE caso;--", '" OR 1=1 --'])
def test_inyeccion_sql_no_altera_las_consultas(bd, modelo, carga):
    """Cargas típicas de inyección SQL en el buscador y en el usuario no devuelven casos ni borran tablas."""
    datos, r, _ = flujo.atender(entrada(bsq_total=100), modelo)
    base_datos.guardar_caso(bd, None, "especialista", datos, r, r["version"])
    assert base_datos.listar_casos(bd, codigo_anonimo=carga) == []
    assert base_datos.autenticar(bd, carga, carga) is None
    assert base_datos.contar_casos(bd) == 1


# ------------------------------------------------------------------ RNF03 · seguridad
@pytest.mark.cp("CP-24", "RNF03", "Caja blanca", "Unitaria")
def test_contrasena_con_sal_y_comparacion_en_tiempo_constante():
    """La misma contraseña genera hashes distintos (sal aleatoria) y ambos verifican; una contraseña distinta no."""
    h1, h2 = seguridad.hash_contrasena("bienestar2026"), seguridad.hash_contrasena("bienestar2026")
    assert h1 != h2 and "bienestar2026" not in h1
    assert seguridad.verificar_contrasena("bienestar2026", h1) and seguridad.verificar_contrasena("bienestar2026", h2)
    assert not seguridad.verificar_contrasena("otra", h1) and not seguridad.verificar_contrasena("x", "sin-formato")


@pytest.mark.cp("CP-25", "RNF03", "Caja negra", "Integración")
def test_autenticacion_correcta_e_incorrecta(bd):
    """Credenciales válidas devuelven el rol; usuario inexistente o contraseña errónea devuelven nada."""
    assert base_datos.autenticar(bd, "especialista", "bienestar2026") == "Especialista"
    assert base_datos.autenticar(bd, "especialista", "mal") is None
    assert base_datos.autenticar(bd, "nadie", "bienestar2026") is None


@pytest.mark.cp("CP-26", "RNF03", "Caja blanca", "Unitaria")
def test_secreto_hmac_se_toma_de_variable_o_archivo(tmp_path, monkeypatch):
    """El secreto sale de TCA_SECRETO; sin ella se crea un archivo local con 64 caracteres hexadecimales."""
    monkeypatch.setenv("TCA_SECRETO", "del-entorno")
    assert seguridad.obtener_secreto(tmp_path / "s") == "del-entorno"
    monkeypatch.delenv("TCA_SECRETO")
    s = seguridad.obtener_secreto(tmp_path / "s")
    assert len(s) == 64 and (tmp_path / "s").exists() and seguridad.obtener_secreto(tmp_path / "s") == s


# ------------------------------------------------------------------ RNF04 · rendimiento y RNF06 · determinismo
@pytest.mark.cp("CP-27", "RNF04", "Caja negra", "Sistema")
def test_clasificar_tarda_menos_de_3_segundos_en_el_percentil_95(modelo):
    """100 clasificaciones completas (validar, puntajes, modelo y SHAP): el percentil 95 es ≤ 3 s."""
    tiempos = []
    for i in range(100):
        t0 = time.perf_counter()
        flujo.atender(entrada(bsq_total=40 + (i % 150), dass=(2 + i % 30, 2 + i % 20, 4 + i % 30)), modelo)
        tiempos.append(time.perf_counter() - t0)
    assert statistics.quantiles(tiempos, n=20)[18] <= 3.0


@pytest.mark.cp("CP-28", "RNF06", "Caja negra", "Integración")
def test_misma_entrada_misma_salida_en_100_repeticiones(modelo):
    """100 repeticiones de la misma entrada dan el mismo puntaje, la misma banda y los mismos factores."""
    base = flujo.atender(entrada(bsq_total=130, dass=(20, 16, 22)), modelo)[1]
    for _ in range(99):
        r = flujo.atender(entrada(bsq_total=130, dass=(20, 16, 22)), modelo)[1]
        assert (r["probabilidad"], r["banda"], r["factores"]) == (base["probabilidad"], base["banda"], base["factores"])


# ------------------------------------------------------------------ RNF08 · explicabilidad
@pytest.mark.cp("CP-29", "RNF08", "Caja blanca", "Unitaria")
@pytest.mark.parametrize("bsq", [34, 100, 204])
def test_siempre_hay_tres_factores_ordenados_por_peso(modelo, bsq):
    """La explicación entrega 3 factores ordenados por peso absoluto, con el efecto sube o baja el riesgo."""
    _, r, _ = flujo.atender(entrada(bsq_total=bsq), modelo)
    aportes = [abs(f["aporte"]) for f in r["detalle"]]
    assert len(aportes) == 3 and aportes == sorted(aportes, reverse=True)
    assert {f["efecto"] for f in r["detalle"]} <= {"sube", "baja"}
    assert explicacion.texto_factor(r["detalle"][0]).endswith("el riesgo)")


# ------------------------------------------------------------------ RNF07 · mantenibilidad
@pytest.mark.cp("CP-30", "RNF07", "Caja blanca", "Unitaria")
def test_todos_los_modulos_tienen_documentacion():
    """Cada módulo de aplicacion/ y modelo/ tiene su docstring, y el README describe cómo ejecutar el sistema."""
    import ast

    for carpeta in ("aplicacion", "modelo"):
        for py in (RAIZ / carpeta).glob("*.py"):
            if py.name != "__init__.py":
                assert ast.get_docstring(ast.parse(py.read_text(encoding="utf-8"))), py.name
    assert "streamlit run app.py" in (RAIZ / "README.md").read_text(encoding="utf-8")


# ------------------------------------------------------------------ persistencia
@pytest.mark.cp("CP-31", "RF07", "Caja blanca", "Integración")
@pytest.mark.parametrize("con_eat", [False, True])
def test_migracion_de_una_base_anterior_conserva_los_casos(tmp_path, con_eat):
    """Una base de la versión anterior (con o sin EAT-26) se actualiza al iniciar y no pierde ningún caso."""
    ruta = tmp_path / "vieja.db"
    con = sqlite3.connect(ruta)
    eat = "eat26_total INTEGER," if con_eat else ""
    con.executescript(
        "CREATE TABLE usuario (usuario TEXT PRIMARY KEY, contrasena TEXT NOT NULL, rol TEXT NOT NULL);"
        f"CREATE TABLE caso (id INTEGER PRIMARY KEY AUTOINCREMENT, codigo_hash TEXT, fecha TEXT NOT NULL,"
        " especialista TEXT NOT NULL, anio INTEGER NOT NULL, sexo TEXT NOT NULL, edad_rango TEXT NOT NULL, imc REAL,"
        f" bsq_total INTEGER NOT NULL, dass_d INTEGER NOT NULL, dass_a INTEGER NOT NULL, dass_s INTEGER NOT NULL, {eat}"
        " probabilidad REAL NOT NULL, banda TEXT NOT NULL, factor_1 TEXT, factor_2 TEXT, factor_3 TEXT,"
        " version_modelo TEXT NOT NULL);"
        "INSERT INTO caso (codigo_hash, fecha, especialista, anio, sexo, edad_rango, imc, bsq_total, dass_d, dass_a,"
        " dass_s, probabilidad, banda, version_modelo) VALUES (NULL, '2026-11-10', 'e', 2, 'Femenino', '21-23', 22.0,"
        " 120, 20, 14, 18, 0.55, 'alta', '1.0.0');"
    )
    con.commit()
    con.close()
    base_datos.inicializar(ruta, USUARIO)
    filas = base_datos.listar_casos(ruta)
    assert len(filas) == 1 and filas[0]["codigo_anonimo"] == "ANON-0001"


# ------------------------------------------------------------------ DEFECTOS CORREGIDOS (DEF-01 y DEF-02)
# Cada prueba afirma lo que el DISEÑO exigía (Prácticas 5 a 7). Antes se marcaban xfail(strict=True) porque el prototipo
# no lo cumplía; al corregirlos pytest avisó (XPASS) y se retiró la marca.
@pytest.mark.cp("CP-32", "RNF03", "Caja blanca", "Unitaria")
def test_def01_contrasena_con_bcrypt():
    """Diseño P5: el hash de contraseña es bcrypt (prefijo $2b$) y las cuentas con el hash anterior se actualizan."""
    assert seguridad.hash_contrasena("bienestar2026").startswith("$2b$")
    sal = "0123456789abcdef"
    legado = f"{sal}${seguridad._hash_legado('bienestar2026', sal)}"
    assert seguridad.es_hash_legado(legado) and seguridad.verificar_contrasena("bienestar2026", legado)


@pytest.mark.cp("CP-33", "RF09", "Caja negra", "Integración")
def test_def02_la_base_tiene_auditoria(bd):
    """Diseño P5/P6: existe la tabla de auditoría y cada consulta de casos deja un registro sin datos clínicos."""
    con = sqlite3.connect(bd)
    tablas = {f[0] for f in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    con.close()
    assert "auditoria" in tablas
    h = seguridad.hash_codigo("20260001", "s")
    assert base_datos.historial(bd, h, usuario="especialista") == []
    base_datos.listar_casos(bd, usuario="especialista")
    acciones = [f["accion"] for f in base_datos.listar_auditoria(bd, "especialista")]
    assert "consultar_historial" in acciones and "consultar_casos" in acciones
    assert all("20260001" not in (f["detalle"] or "") for f in base_datos.listar_auditoria(bd))


# ------------------------------------------------------------------ cuenta: bloqueo, temporal, política y avance
@pytest.mark.cp("CP-52", "RNF03", "Caja negra", "Integración")
def test_bloqueo_por_cuenta_expira_a_los_15_minutos(bd):
    """5 fallos bloquean la cuenta 15 min (aunque se use la contraseña correcta); no afecta a otras cuentas y vence."""
    base_datos.inicializar(bd, [("otra", "clave-de-otra-cuenta", "Especialista")])
    t0 = 1_000_000.0
    for i in range(5):
        base_datos.iniciar_sesion(bd, "especialista", "mal", ahora=t0 + i)
    bloqueada = base_datos.iniciar_sesion(bd, "especialista", "bienestar2026", ahora=t0 + 60)
    assert bloqueada["estado"] == "bloqueado" and 0 < bloqueada["faltan_seg"] <= 900
    assert base_datos.iniciar_sesion(bd, "otra", "clave-de-otra-cuenta", ahora=t0 + 60)["estado"] == "ok"
    assert base_datos.iniciar_sesion(bd, "especialista", "bienestar2026", ahora=t0 + 4 + 901)["estado"] == "ok"


@pytest.mark.cp("CP-53", "UC10", "Caja negra", "Integración")
def test_temporal_vence_a_las_24_horas_y_es_de_un_solo_uso(bd):
    """La temporal vale 24 h: a las 25 h se rechaza; una temporal usada a tiempo no sirve por segunda vez."""
    t0 = 2_000_000.0
    vencida = base_datos.emitir_temporal(bd, "especialista", "equipo", ahora=t0)
    assert (
        base_datos.restablecer_con_temporal(bd, "especialista", vencida, "ClaveNuevaSegura12", ahora=t0 + 25 * 3600)[0]
        is False
    )
    vigente = base_datos.emitir_temporal(bd, "especialista", "equipo", ahora=t0)
    ok, _, rol = base_datos.restablecer_con_temporal(bd, "especialista", vigente, "ClaveNuevaSegura12", ahora=t0 + 3600)
    assert ok and rol == "Especialista"
    assert (
        base_datos.restablecer_con_temporal(bd, "especialista", vigente, "OtraClaveSegura34", ahora=t0 + 3700)[0]
        is False
    )
    assert base_datos.emitir_temporal(bd, "no-existe", "equipo") is None


@pytest.mark.cp("CP-54", "RNF03", "Caja negra", "Integración")
def test_cuenta_con_hash_anterior_se_actualiza_a_bcrypt_al_ingresar(bd):
    """Una cuenta guardada con el formato anterior (SHA-256 con sal) ingresa y su hash pasa a bcrypt."""
    sal = "00112233445566778899aabbccddeeff"
    con = sqlite3.connect(bd)
    con.execute(
        "UPDATE usuario SET contrasena = ? WHERE usuario = 'especialista'",
        (f"{sal}${seguridad._hash_legado('bienestar2026', sal)}",),
    )
    con.commit()
    con.close()
    assert base_datos.iniciar_sesion(bd, "especialista", "bienestar2026")["estado"] == "ok"
    con = sqlite3.connect(bd)
    guardado = con.execute("SELECT contrasena FROM usuario WHERE usuario = 'especialista'").fetchone()[0]
    con.close()
    assert guardado.startswith("$2b$") and seguridad.verificar_contrasena("bienestar2026", guardado)


@pytest.mark.cp("CP-55", "RNF03", "Caja blanca", "Unitaria")
@pytest.mark.parametrize(
    ("nueva", "anterior", "valida"),
    [
        ("a" * 11, "x", False),
        ("a" * 12, "x", True),
        ("a" * 64, "x", True),
        ("a" * 65, "x", False),
        ("a" * 12, "a" * 12, False),
        ("", "x", False),
    ],
)
def test_politica_de_contrasena_en_sus_limites(nueva, anterior, valida):
    """La contraseña nueva tiene de 12 a 64 caracteres y es distinta de la anterior (valores límite)."""
    assert seguridad.contrasena_valida(nueva, anterior) is valida


@pytest.mark.cp("CP-56", "UC02", "Caja negra", "Integración")
def test_avance_se_guarda_se_lee_y_se_borra(bd):
    """El avance de una atención en pausa se guarda por usuario, se recupera igual y se elimina al retomarlo."""
    avance = {"modo": "Puntajes totales", "general": {"edad": 21, "sexo": "Femenino"}, "totales": {"bsq_total": 99}}
    assert base_datos.leer_avance(bd, "especialista") is None
    base_datos.guardar_avance(bd, "especialista", avance)
    base_datos.guardar_avance(bd, "especialista", avance | {"modo": "Respuestas pregunta por pregunta"})
    fecha, leido = base_datos.leer_avance(bd, "especialista")
    assert leido["modo"] == "Respuestas pregunta por pregunta" and leido["general"]["edad"] == 21 and fecha
    base_datos.borrar_avance(bd, "especialista")
    assert base_datos.leer_avance(bd, "especialista") is None
