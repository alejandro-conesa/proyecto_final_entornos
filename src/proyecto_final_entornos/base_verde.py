'''
Método base para comparar con CHROM: canal verde (Verkruysse et al., 2008).

Mismo pipeline que rppg.py (mismas ROIs, ventanas de 10 s, paso de 1 s, Welch y búsqueda
en 45-240 bpm); lo único que cambia es la señal de pulso: en lugar de CHROM se usa el canal
G normalizado por su media y filtrado en 0,75-4 Hz. Así la comparación aísla el efecto de CHROM.

Para cada clip ya evaluado en results/ventanas/ (mismas condiciones de luz) calcula a la vez
CHROM y verde sobre las mismas trazas y guarda results/base/<clip>.csv con:
    tiempo, fc_chrom, fc_verde, fc_ref

Uso (desde src/):
  uv run python -m proyecto_final_entornos.base_verde
'''
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from proyecto_final_entornos.degradacion import crear_degradador
from proyecto_final_entornos.evaluacion import unir_con_referencia
from proyecto_final_entornos.experimento import CONDICIONES
from proyecto_final_entornos.evaluar_clip import _n_fotogramas
from proyecto_final_entornos.referencia import fc_referencia_ventanas, leer_referencia
from proyecto_final_entornos.rppg import (VENTANA_S, PASO_S, _paso_banda, chrom, extraer_trazas,
                                          fc_y_snr, fps_de_video, iterar_fotogramas)


def verde(rgb, fps):
    '''Señal de pulso del método base: canal G normalizado y filtrado.'''
    g = rgb[:, 1] / rgb[:, 1].mean()
    return _paso_banda(g, fps)


def comparar_clip(carpeta, factor=None, factor_final=None):
    video = Path(carpeta) / 'vid.avi'
    fps = fps_de_video(str(video))
    degradar = crear_degradador(_n_fotogramas(video), factor, factor_final) if factor is not None else None
    rgb, *_ = extraer_trazas(iterar_fotogramas(str(video)), degradar)
    n_v, n_p = int(round(VENTANA_S * fps)), int(round(PASO_S * fps))
    filas = []
    for ini in range(0, len(rgb) - n_v + 1, n_p):
        w = rgb[ini:ini + n_v]
        filas.append({'tiempo': (ini + n_v) / fps,
                      'fc_chrom': fc_y_snr(chrom(w, fps), fps)[0],
                      'fc_bpm': fc_y_snr(verde(w, fps), fps)[0]})
    pred = pd.DataFrame(filas)
    unida = unir_con_referencia(pred, fc_referencia_ventanas(leer_referencia(carpeta)))
    return unida.rename(columns={'fc_bpm': 'fc_verde'})[['tiempo', 'fc_chrom', 'fc_verde', 'fc_ref']]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='../data')
    ap.add_argument('--ventanas', default='../results/ventanas')
    ap.add_argument('--salida', default='../results/base')
    a = ap.parse_args()
    salida = Path(a.salida)
    salida.mkdir(parents=True, exist_ok=True)
    for f in sorted(Path(a.ventanas).glob('*.csv')):
        ds, sujeto, cond = f.stem.split('__')
        destino = salida / f.name
        if destino.exists():
            continue
        factor, factor_final = CONDICIONES[cond]
        df = comparar_clip(Path(a.data) / ds / sujeto, factor, factor_final)
        df.insert(0, 'condicion', cond)
        df.insert(0, 'sujeto', sujeto)
        df.insert(0, 'dataset', ds)
        df.to_csv(destino, index=False)
        e_c, e_v = (df.fc_chrom - df.fc_ref).abs(), (df.fc_verde - df.fc_ref).abs()
        print(f'{f.stem:40s} MAE chrom {e_c.mean():5.2f}  verde {e_v.mean():5.2f}', flush=True)


if __name__ == '__main__':
    main()
