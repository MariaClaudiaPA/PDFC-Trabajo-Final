#!/usr/bin/env bash
# Abre la app con la base de DEMOSTRACIÓN (casos simulados). La base real no se toca.
# La demo usa su propio secreto fijo, así sus códigos de ejemplo se pueden buscar siempre
# y no se mezcla con el secreto (.secreto) de la base real.
cd "$(dirname "$0")"
source .venv/bin/activate
export TCA_SECRETO="demo-feria-ucsm"
[ -s casos_demo.db ] || python crear_demo.py
TCA_BD=casos_demo.db streamlit run app.py
