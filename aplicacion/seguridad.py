"""Seguridad del prototipo (RNF03): contraseñas con bcrypt y código del estudiante guardado solo como HMAC (no se
almacena el código en claro).

Las contraseñas se guardan con bcrypt (prefijo $2b$), como exige el diseño de la Práctica 5. Las cuentas creadas con
la versión anterior (SHA-256 con sal, formato «sal$hash») siguen verificándose y se actualizan a bcrypt en el
primer ingreso correcto.
"""

import hashlib
import hmac
import os
import re
import secrets
from pathlib import Path

import bcrypt

MIN_CONTRASENA, MAX_CONTRASENA = 12, 64
MAX_BYTES_BCRYPT = 72  # bcrypt ignora lo que pase de 72 bytes; la política limita la contraseña a 64 caracteres


def _rondas():
    """Costo de bcrypt: 12 por defecto (≈ 0,25 s por contraseña). Las pruebas lo bajan con TCA_BCRYPT_RONDAS."""
    try:
        return min(15, max(4, int(os.environ.get("TCA_BCRYPT_RONDAS", "12"))))
    except ValueError:
        return 12


def hash_contrasena(contrasena):
    """Hash bcrypt con sal aleatoria propia (el resultado empieza por $2b$)."""
    return bcrypt.hashpw(contrasena.encode("utf-8")[:MAX_BYTES_BCRYPT], bcrypt.gensalt(rounds=_rondas())).decode(
        "ascii"
    )


def _hash_legado(contrasena, sal):
    return hashlib.sha256((sal + contrasena).encode("utf-8")).hexdigest()


def verificar_contrasena(contrasena, almacenado):
    """True si la contraseña coincide con el hash guardado (bcrypt o el formato anterior «sal$hash»)."""
    if not isinstance(almacenado, str) or not contrasena:
        return False
    if almacenado.startswith("$2"):
        try:
            return bcrypt.checkpw(contrasena.encode("utf-8")[:MAX_BYTES_BCRYPT], almacenado.encode("ascii"))
        except ValueError:
            return False
    try:
        sal, h = almacenado.split("$", 1)
    except ValueError:
        return False
    return hmac.compare_digest(_hash_legado(contrasena, sal), h)


def es_hash_legado(almacenado):
    """True si el hash guardado no es bcrypt y conviene actualizarlo."""
    return isinstance(almacenado, str) and not almacenado.startswith("$2")


def reglas_contrasena(nueva, anterior=None):
    """Lista de (regla, cumple) de la política de contraseñas, para mostrarla al usuario y para validar."""
    nueva = nueva or ""
    return [
        (f"Entre {MIN_CONTRASENA} y {MAX_CONTRASENA} caracteres", MIN_CONTRASENA <= len(nueva) <= MAX_CONTRASENA),
        ("Distinta de la contraseña anterior", bool(nueva) and nueva != (anterior or "")),
    ]


def contrasena_valida(nueva, anterior=None):
    return all(ok for _, ok in reglas_contrasena(nueva, anterior))


def generar_temporal():
    """Contraseña temporal de un solo uso (12 caracteres aleatorios, sin símbolos que se confundan al dictarla)."""
    alfabeto = "ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnpqrstuvwxyz23456789"
    return "".join(secrets.choice(alfabeto) for _ in range(12))


def obtener_secreto(ruta):
    """Secreto para el HMAC del código: variable TCA_SECRETO o archivo local que se crea la primera vez."""
    env = os.environ.get("TCA_SECRETO")
    if env:
        return env
    ruta = Path(ruta)
    if not ruta.exists():
        ruta.write_text(secrets.token_hex(32), encoding="utf-8")
    return ruta.read_text(encoding="utf-8").strip()


def hash_codigo(codigo, secreto):
    norm = codigo.strip().upper()
    return hmac.new(secreto.encode("utf-8"), norm.encode("utf-8"), hashlib.sha256).hexdigest()


def codigo_valido(codigo):
    """El código de estudiante solo puede tener números (se admite hasta 12 dígitos)."""
    c = (codigo or "").strip()
    return bool(re.fullmatch(r"[0-9]{1,12}", c))
