"""Validación de los datos ingresados (servicio S3, RF03). Devuelve TODOS los errores a la vez."""

EDAD_MIN, EDAD_MAX = 18, 60
PESO_MIN, PESO_MAX = 35.0, 150.0
TALLA_MIN, TALLA_MAX = 1.30, 2.10
BSQ_MIN, BSQ_MAX = 34, 204
DASS_MAX = 42


def _errores_basicos(d):
    """Edad, sexo y año académico."""
    errores = []
    edad = d.get("edad")
    if edad is None or not (EDAD_MIN <= edad <= EDAD_MAX):
        errores.append(
            f"La edad debe estar entre {EDAD_MIN} y {EDAD_MAX} años (el prototipo solo atiende a mayores de edad)."
        )
    if d.get("sexo") not in ("Femenino", "Masculino"):
        errores.append("Seleccione el sexo.")
    if d.get("anio") not in (1, 2, 3, 4, 5):
        errores.append("Seleccione el año académico (1 a 5).")
    return errores


def _errores_antropometria(d):
    """Peso y talla son opcionales, pero deben ingresarse juntos para calcular el IMC."""
    errores = []
    peso, talla = d.get("peso"), d.get("talla")
    if peso and not (PESO_MIN <= peso <= PESO_MAX):
        errores.append(f"El peso debe estar entre {PESO_MIN:.0f} y {PESO_MAX:.0f} kg.")
    if talla and not (TALLA_MIN <= talla <= TALLA_MAX):
        errores.append(f"La talla debe estar entre {TALLA_MIN:.2f} y {TALLA_MAX:.2f} m.")
    if bool(peso) != bool(talla):
        errores.append("Para calcular el IMC ingrese peso y talla juntos, o deje ambos vacíos.")
    return errores


def _errores_puntajes(d):
    """BSQ-34 total y subescalas del DASS-21."""
    errores = []
    b = d.get("bsq_total")
    if b is None or not (BSQ_MIN <= b <= BSQ_MAX):
        errores.append(f"El puntaje del BSQ debe estar entre {BSQ_MIN} y {BSQ_MAX}.")
    for k, nombre in (("D", "depresión"), ("A", "ansiedad"), ("S", "estrés")):
        v = (d.get("dass") or {}).get(k)
        if v is None or not (0 <= v <= DASS_MAX):
            errores.append(f"El puntaje de {nombre} del DASS-21 debe estar entre 0 y {DASS_MAX}.")
    return errores


def validar(d):
    """d: dict con edad, sexo, anio, peso, talla, bsq_total, dass (dict D/A/S). Devuelve TODOS los errores."""
    return _errores_basicos(d) + _errores_antropometria(d) + _errores_puntajes(d)
