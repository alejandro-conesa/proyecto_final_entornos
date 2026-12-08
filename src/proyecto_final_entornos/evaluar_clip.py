'''
Este script une todo y evalua a un sujeto
'''
import argparse
from pathlib import Path
from proyecto_final_entornos.degradacion import crear_degradador
from proyecto_final_entornos.evaluacion import metricas, unir_con_referencia
from proyecto_final_entornos.referencia import fc_referencia_ventanas, leer_referencia
from proyecto_final_entornos.rppg import estimar_fc


def _n_fotogramas(video):
    import cv2
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


def evaluar_sujeto(carpeta, factor=None, factor_final=None):
    '''
    Devuelve (tabla_unida, dict_de_métricas) para un sujeto
    '''
    
    carpeta = Path(carpeta)
    video = carpeta / "vid.avi"
    degradar = None
    if factor is not None:
        degradar = crear_degradador(_n_fotogramas(video), factor, factor_final)

    pred = estimar_fc(str(video), degradar=degradar)
    ref = fc_referencia_ventanas(leer_referencia(carpeta))
    unida = unir_con_referencia(pred, ref)
    return unida, metricas(unida)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("carpeta")
    ap.add_argument("--factor", type=float, default=None)
    ap.add_argument("--factor-final", type=float, default=None)
    a = ap.parse_args()
    _, m = evaluar_sujeto(a.carpeta, a.factor, a.factor_final)
    for k, v in m.items():
        print(f"{k:>16}: {v:.2f}" if isinstance(v, float) else f"{k:>16}: {v}")