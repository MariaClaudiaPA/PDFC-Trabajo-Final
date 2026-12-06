# Convenciones de codificación

Adoptadas al iniciar la implementación y verificadas automáticamente con `ruff` (reglas E, W, F, I, N, B, S, C90, UP, SIM,
línea de 120 caracteres, complejidad máxima 10) y con `bandit`.

| Tema | Regla |
|---|---|
| Idioma | Nombres de dominio en español sin tilde (`bsq_total`, `codigo_hash`); términos técnicos de Python en inglés. |
| Módulos y funciones | `snake_case`; una responsabilidad por función; las funciones de interfaz solo orquestan y delegan en funciones auxiliares con prefijo `_`. |
| Constantes | `MAYUSCULAS` (`EDAD_MIN`, `ZONA_DUDA`). |
| Capas | `app.py` (interfaz) → `aplicacion/` (servicios) → `modelo/` (detección y explicación). Una capa no importa de la superior. |
| Documentación | Cada módulo y función pública lleva docstring en español que dice qué hace, no cómo. |
| Seguridad | Consultas SQL siempre parametrizadas; ningún secreto ni código de estudiante en claro en el repositorio ni en la base. |
| Matrices `X` | `X`, `Xs`, `C` se mantienen en mayúscula por convención de scikit-learn (se ignoran N803 y N806). |
| Commits | Mensaje en español, en imperativo y con alcance: `validacion: separar la validación en tres funciones`. Un cambio lógico por commit. |
