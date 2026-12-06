"""Explicación (S10, RNF08): los 3 factores que más pesan en el caso, con Kernel SHAP sobre la SVM."""

import numpy as np
import pandas as pd


def _contribuciones(obj, X):
    final, feats = obj["modelo"], obj["features"]
    Xi = pd.DataFrame(final.named_steps["imp"].transform(X), columns=feats)
    clf = final.named_steps["clf"]
    if "sc" in final.named_steps:
        Xs = final.named_steps["sc"].transform(Xi.values)
        if hasattr(clf, "coef_"):
            return clf.coef_[0] * Xs
        import shap

        explicador = shap.KernelExplainer(lambda z: clf.predict_proba(z)[:, 1], obj["fondo_shap"])
        return np.asarray(explicador.shap_values(Xs, nsamples=300))
    import shap

    sv = shap.TreeExplainer(clf).shap_values(Xi)
    if isinstance(sv, list):
        sv = sv[1]
    elif np.ndim(sv) == 3:
        sv = sv[:, :, 1]
    return np.asarray(sv)


def factores(obj, X, k=3):
    """Lista de dicts {factor, valor, efecto, aporte} ordenada por peso absoluto."""
    C = _contribuciones(obj, X)[0]
    etq, feats = obj["etiquetas"], obj["features"]
    orden = np.argsort(-np.abs(C))[:k]
    salida = []
    for j in orden:
        v = X.iloc[0, j]
        salida.append(
            {
                "factor": etq[feats[j]],
                "valor": None if pd.isna(v) else float(v),
                "efecto": "sube" if C[j] > 0 else "baja",
                "aporte": float(C[j]),
            }
        )
    return salida


def texto_factor(f):
    return f"{f['factor']} ({f['efecto']} el riesgo)"
