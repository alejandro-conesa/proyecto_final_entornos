'''
Este script compara la estimación del pulso de rppg.py con el correcto
y calcula el MAE y el pct dentro de 5 bpm
'''
import numpy as np
import pandas as pd


def unir_con_referencia(pred, ref, tol_s=0.5):
    '''
    Empareja cada fila de A con la fila de la referencia más cercana en el tiempo
    '''
    p = pred.assign(tiempo=pred["tiempo"].astype(float)).sort_values("tiempo")
    r = (ref[["tiempo", "fc_ref"]]
         .assign(tiempo=ref["tiempo"].astype(float)).sort_values("tiempo"))
    m = pd.merge_asof(p, r, on="tiempo", direction="nearest", tolerance=tol_s)
    return m.dropna(subset=["fc_ref"]).reset_index(drop=True)


def metricas(m, mascara=None, umbral_bpm=5.0):
    '''
    Métricas sobre una tabla unida.

    - Las filas con fc_bpm vacío (NaN) = el sistema se ha abstenido: no cuentan
      para el error, pero sí bajan la cobertura.
    - `mascara` (opcional): booleano por fila; sirve en la semana 2 para
      evaluar solo las ventanas aceptadas por un umbral de SNR.
    '''
    if mascara is not None:
        m = m[np.asarray(mascara)]
    total = len(m)
    con_fc = m.dropna(subset=["fc_bpm"])
    if len(con_fc) == 0:
        return {"n_ventanas": total, "n_con_fc": 0, "cobertura_%": 0.0,
                "MAE_bpm": np.nan, "pct_dentro_5bpm": np.nan}
    err = (con_fc["fc_bpm"] - con_fc["fc_ref"]).abs()
    return {
        "n_ventanas": total,
        "n_con_fc": len(con_fc),
        "cobertura_%": 100.0 * len(con_fc) / total,
        "MAE_bpm": float(err.mean()),
        "pct_dentro_5bpm": float(100.0 * (err <= umbral_bpm).mean()),
    }


def evaluar(pred, ref, **kw):
    '''
    Une y calcula métricas
    '''
    return metricas(unir_con_referencia(pred, ref), **kw)