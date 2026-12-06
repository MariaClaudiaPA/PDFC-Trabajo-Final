#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
utils_modelo.py - Clase compartida por 03_modelo.py y 04_prototipo.py.

Debe estar en la misma carpeta que ambos scripts: el modelo guardado (modelo_final.joblib)
hace referencia a esta clase por su nombre.
"""
import numpy as np
from sklearn.svm import SVC


class SVCSigmoide(SVC):
    """SVM con kernel RBF cuyo predict_proba = sigmoide(función de decisión).

    Sustituye a SVC(probability=True): el escalado de Platt interno de scikit-learn está
    obsoleto desde la versión 1.9 y, con pocos casos positivos, puede producir predicciones
    constantes que impiden optimizar el umbral. El orden de las personas (y por tanto el
    AUC) es idéntico; las probabilidades NO están calibradas, solo ordenan el riesgo.
    """

    def predict_proba(self, X):
        from scipy.special import expit
        p = expit(self.decision_function(X))
        return np.column_stack([1 - p, p])
