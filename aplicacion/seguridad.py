# -*- coding: utf-8 -*-
"""Seguridad del prototipo (RNF03): contraseñas con hash SHA-256 y sal, y código del estudiante
guardado solo como HMAC (no se almacena el código en claro).

Nota: SHA-256 con sal es suficiente para una demostración. El diseño del informe prevé bcrypt y
cifrado Fernet del campo de identidad para la versión desplegada.
"""
import hashlib
import hmac
import os
import re
import secrets
from pathlib import Path


def hash_contrasena(contrasena, sal=None):
    sal = sal or secrets.token_hex(16)
    h = hashlib.sha256((sal + contrasena).encode("utf-8")).hexdigest()
    return f"{sal}${h}"


def verificar_contrasena(contrasena, almacenado):
    try:
        sal, h = almacenado.split("$", 1)
    except ValueError:
        return False
    calc = hashlib.sha256((sal + contrasena).encode("utf-8")).hexdigest()
    return hmac.compare_digest(calc, h)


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
