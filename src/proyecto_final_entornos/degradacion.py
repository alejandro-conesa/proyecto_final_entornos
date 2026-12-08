'''
Este script se encarga de oscurecer el vídeo y de añadirle ruido
'''
import numpy as np

SIGMA_RUIDO = 4.0   


def oscurecer_frame(frame, factor, sigma=SIGMA_RUIDO, rng=None):
    '''
    frame: array uint8 (alto, ancho, 3). factor: p. ej. 0.6 o 0.3
    '''
    rng = rng if rng is not None else np.random.default_rng()
    f = frame.astype(np.float32) * factor
    f += rng.normal(0.0, sigma, size=f.shape).astype(np.float32)
    return np.clip(np.rint(f), 0, 255).astype(np.uint8)


def degradar_frame_en_clip(frame, indice, n_total, factor, factor_final=None, sigma=SIGMA_RUIDO, rng=None):
    '''
    Igual que oscurecer_frame, pero con cambio brusco opcional.
    '''
    usar = factor_final if (factor_final is not None and indice >= n_total // 2) else factor
    return oscurecer_frame(frame, usar, sigma=sigma, rng=rng)


def crear_degradador(n_total, factor, factor_final=None, sigma=SIGMA_RUIDO, semilla=0):
    '''
    Devuelve una función fotograma
    Crea un degradador nuevo  por cada clip 
    n_total  es el número de fotogramas del clip 
    '''
    rng = np.random.default_rng(semilla)
    contador = {"i": 0}

    def degradar(frame):
        i = contador["i"]
        contador["i"] += 1
        return degradar_frame_en_clip(frame, i, n_total, factor, factor_final,
                                      sigma=sigma, rng=rng)
    return degradar