# Sistema de apoyo a la detección temprana del riesgo de TCA (prototipo funcional)

Proyecto de Fin de Carrera · Escuela Profesional de Ingeniería de Sistemas · Universidad Católica de Santa María.

El prototipo lo opera el especialista de Bienestar Universitario. Registra el consentimiento, ingresa las respuestas del estudiante (BSQ-34 y DASS-21, más edad, sexo, año, peso y talla), obtiene el puntaje del modelo, la banda de lectura (baja, intermedia o alta) y los tres factores que más pesan en el caso con SHAP, y decide si lo guarda con código de estudiante (requiere el consentimiento C2), lo guarda de forma anónima (el sistema asigna un código anónimo ANON-0001, ANON-0002…) o lo descarta sin guardar nada. No emite diagnóstico clínico ni contacta al estudiante.

El modelo que incluye es una SVM entrenada con los **122 estudiantes reales** depurados (29 con EAT-26 ≥ 20) y 7 predictores: BSQ, depresión, ansiedad y estrés del DASS-21, IMC, sexo y año académico. No usa ningún ítem del EAT-26.

## Cómo ejecutarlo

Necesita Python 3.11 o superior (probado con 3.13).

```bash
cd tca-sistema
python -m venv .venv
# Windows:  .venv\Scripts\activate        Linux/Mac:  source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

En Windows también sirve hacer doble clic en `ejecutar.bat` (crea el entorno e instala lo necesario la primera vez). En Linux o Mac, `bash ejecutar.sh`.

Se abre en `http://localhost:8501`. Usuarios de demostración: **especialista** / **bienestar2026** (atiende casos) y **equipo** / **equipo-demo-2026** (administra cuentas). Cámbielas antes de cualquier uso real.

## Qué hace cada pantalla

| Pantalla | Qué hace |
|---|---|
| Inicio de sesión | Autentica por cuenta (contraseña con bcrypt; las cuentas con hash anterior se migran al primer ingreso correcto). Cinco intentos fallidos bloquean esa cuenta 15 minutos. |
| Mi perfil | Datos de la cuenta (usuario, rol, último ingreso), cambio real de contraseña con las reglas de seguridad y cierre de sesión. |
| Administración de cuentas (rol Equipo) | Lista de cuentas, emisión de contraseña temporal (vale 24 h y un solo uso), desbloqueo y consulta de la bitácora de auditoría. |
| Nuevo caso (pausa) | «Guardar avance y continuar después» conserva el borrador de la atención y lo retoma al volver a entrar. |
| Nuevo caso, paso 1 | Consentimiento informado C1; habilita el ingreso de datos. |
| Nuevo caso, paso 2 | Ingreso ítem por ítem (BSQ-34 y DASS-21) o de puntajes totales; valida todo a la vez y calcula IMC y puntajes con las reglas de `01_limpieza.py`. |
| Nuevo caso, paso 3 | Resultado con banda, tres factores SHAP y versión del modelo; guardar con código de estudiante (C2) o de forma anónima con código anónimo, o descartar. |
| Casos guardados | Dos pestañas: «Todos los casos» (filtro por banda, búsqueda de casos anónimos y descarga en CSV) e «Historial de un estudiante» (se escribe el código numérico y aparecen todas sus atenciones, con gráfico del cambio del puntaje; el código no se muestra). |
| Panel para Bienestar | Cuatro cifras principales, conclusiones en lenguaje sencillo, un gráfico del porcentaje en banda alta por año y detalles plegados (celdas con menos de 5 casos ocultas). |

## Qué se guarda y qué no

Los casos se guardan en `casos.db` (SQLite local, se crea solo). Se guardan año, sexo, rango de edad, IMC, puntajes, banda, factores y versión del modelo. No se guardan nombres, documentos ni el código en claro: el código se almacena solo como HMAC con un secreto local (`.secreto`, se crea la primera vez, o la variable `TCA_SECRETO`). Hay dos códigos distintos. El **código de estudiante** exige el consentimiento C2 (que el estudiante acepte guardar su caso asociado a su código) y solo se guarda como HMAC; permite reunir todas sus atenciones en un solo historial (el código solo admite números). El **código anónimo** (ANON-0001…) lo asigna el sistema a los casos sin código de estudiante y sirve para ubicarlos. Si ya tenía un `casos.db` de una versión anterior, se actualiza solo al iniciar y conserva los casos; reinicie Streamlit (Ctrl+C y `streamlit run app.py`). Borrar `casos.db` reinicia el prototipo.

## Estructura

```
app.py                       Interfaz Streamlit (pantallas del flujo del especialista)
aplicacion/                  validacion, puntajes, flujo, seguridad, base_datos
modelo/registro.py           Carga el modelo solo si su SHA-256 coincide con metadata.json
modelo/deteccion.py          Puntaje y banda
modelo/explicacion.py        Tres factores con Kernel SHAP
modelo/artefactos/           modelo_division_97.joblib (modelo vigente), modelo_final.joblib (alternativo, ajustado con los 122), metadata.json
datos/                       panel_modelo.json, shap_importancia_global.csv, items_bsq.json
tests/test_flujo.py          Pruebas del núcleo (python -m pytest -q)
entrenamiento/               Scripts del pipeline (limpieza, estadística, modelo, pruebas, división)
utils_modelo.py              Clase SVCSigmoide, necesaria para cargar el modelo guardado
```

## Detalles que conviene revisar antes de presentar

1. **Texto de los ítems del BSQ-34.** El archivo `datos/items_bsq.json` trae 34 cadenas vacías; si las completa con el texto del cuestionario aplicado, la app lo muestra junto a cada ítem. Sin eso, muestra «Ítem 1» a «Ítem 34» y se transcriben las respuestas del cuestionario. Los ítems del DASS-21 ya están en `app.py`.
2. **Textos de consentimiento C1 y C2.** Son textos de ejemplo en `app.py`; reemplácelos por los aprobados.
3. **Modelo.** Por defecto se usa `modelo_division_97.joblib`: la SVM de la división 77 entrenamiento / 20 validación / 25 prueba de los 122 casos reales (ajustada con los 97 de desarrollo; los 25 de prueba no se usaron). Tiene un solo punto de corte (0.419); el prototipo abre una zona de duda de ±0.04 a su alrededor (propuesta por confirmar con el asesor). Para usar el ajustado con los 122, ejecute con `TCA_MODELO=modelo_final.joblib streamlit run app.py`.
4. **Alcance del prototipo.** Persistencia en SQLite local; la migración a PostgreSQL (Supabase), el cifrado Fernet del campo de identidad y el despliegue en la nube quedan como mejora posterior. Ya están implementados bcrypt, las pantallas P1a y P1b reales, el control de acceso por rol, la bitácora de auditoría y el guardado de avance.
5. **Sexo en la tabla de casos.** El modelo usa sexo, y esta versión lo guarda en la tabla `caso` (opción A del cambio CAM-06, pendiente de decidir con el asesor).

## Pruebas

```bash
python -m pytest -q
```

Cubre puntajes, validación, banda, monotonía del BSQ, dato faltante, determinismo, verificación del SHA-256 del modelo, guardado en base de datos (con y sin código), migración de una base anterior, códigos anónimos y búsqueda por código.

## Reentrenar

Los scripts de `entrenamiento/` reproducen el pipeline (semilla 42). Necesitan la base limpia (`Anexo_A_base_limpia.csv`), que no se incluye en este paquete por privacidad. `03_modelo.py` genera un `modelo_final.joblib` nuevo; para usarlo en la app copie el archivo a `modelo/artefactos/` y actualice su SHA-256 en `metadata.json`.


## Pantallas

Inicio de sesión (centrado), «¿Olvidó su contraseña?» y cambio obligatorio de contraseña con la temporal emitida por el equipo, Mi perfil, Administración de cuentas, Inicio (tarjetas Atender, Consultar, Panel), Nuevo caso, Casos guardados y Panel para Bienestar (solo estadísticas de los casos guardados, con filtros por año y sexo, conclusiones y una sección «Cómo se calculó cada cifra»; no muestra nada del modelo ni de su entrenamiento).

Las 34 preguntas del BSQ están en `datos/items_bsq.json` (versión en español de uso común); verifique que coincidan con el cuestionario aplicado a los estudiantes y corrija el archivo si difieren.

## Seguridad de la sesión y demostración

La sesión se cierra a los 15 minutos sin actividad, y 5 intentos fallidos bloquean esa cuenta 15 minutos (el bloqueo se guarda en la base de datos, no en el navegador). El rol Especialista no ve Administración; si intenta abrirla, se deniega y queda registrado en la bitácora. Para mostrar el panel sin casos reales: `python crear_demo.py` crea `casos_demo.db` con 40 casos **simulados** y `bash ejecutar_demo.sh` abre la app con esa base, con un aviso visible de «BASE DE DEMOSTRACIÓN». La base real (`casos.db`) no se toca.


## Demostración con 40 casos

`bash ejecutar_demo.sh` crea `casos_demo.db` (40 casos simulados) la primera vez. Para probar el historial use los códigos 20260001 (4 atenciones), 20260002 (3) y 20260003 (2). Si ya tenía un `casos_demo.db` anterior, bórrelo para que se genere de nuevo con estos códigos.


## Calidad, pruebas e integración continua (Prácticas 8 y 9)

```bash
pip install -r requirements.txt -r requirements-dev.txt
ruff check . && ruff format --check .          # estilo, errores, complejidad y seguridad (reglas en pyproject.toml)
bandit -r aplicacion modelo app.py utils_modelo.py crear_demo.py -q
python -m pytest --cov --cov-report=term-missing   # casos de prueba por requerimiento (CP-01 a CP-56)
TCA_REPORTE=docs/pruebas/resultados_pruebas.json python -m pytest -q   # guarda el resultado de cada caso
```

- `tests/test_requisitos.py` (unitarias e integración) y `tests/test_interfaz.py` (sistema, con la interfaz real) llevan
  la marca `@pytest.mark.cp("CP-xx", "RFxx", técnica, nivel)` que los une con el requerimiento que verifican.
- Las pruebas marcadas `xfail(strict=True)` son defectos abiertos frente al diseño (DEF-01 a DEF-06): fallan hoy y el CI
  sigue en verde; cuando se corrijan, pytest avisa para quitar la marca.
- `pruebas/carga_e2e.py` (navegadores reales, RNF04), `pruebas/carga_servicio.py` (solo el modelo) y
  `pruebas/portabilidad.py` (RNF05) necesitan Playwright con Chromium y la aplicación en marcha.
- `.github/workflows/ci.yml` ejecuta ruff, bandit, pytest con cobertura mínima de 80 % y pip-audit en cada push.
- Convenciones de código: `docs/CONVENCIONES.md`.
