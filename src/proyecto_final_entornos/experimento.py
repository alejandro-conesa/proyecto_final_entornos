'''
Este scrip ejecuta el pipeline de 1A sobre varios sujetos y condiciones de luz y guarda,
para cada clip, una tabla con una fila por ventana de 10 s:
    dataset, sujeto, condicion, tiempo, fc_bpm, snr, movimiento, brillo, fc_ref

Uso (desde src/):
  # Experimento de MOVIMIENTO: DATASET_2, vídeos tal cual (8 sujetos)
  python experimento.py movimiento --dataset ../data/DATASET_2 --n 8

  # Experimento de ILUMINACIÓN: clips quietos (DATASET_1), 4 condiciones (4 sujetos)
  python experimento.py iluminacion --dataset ../data/DATASET_1 --n 4
'''

import argparse
import time
import traceback
from pathlib import Path
import pandas as pd


CONDICIONES = {
    'original':         (None, None),
    'oscuro_0.6':       (0.6, None),
    'oscuro_0.3':       (0.3, None),
    'brusco_1.0_a_0.3': (1.0, 0.3),   
}
CONDICIONES_POR_EXPERIMENTO = {
    'movimiento':  ['original'],
    'iluminacion': ['original', 'oscuro_0.6', 'oscuro_0.3', 'brusco_1.0_a_0.3'],
}


def listar_sujetos(carpeta_dataset):
    '''
    Subcarpetas del dataset que contienen un vid.avi 
    '''
    return sorted(p for p in Path(carpeta_dataset).iterdir()
                  if p.is_dir() and (p / 'vid.avi').exists())


def ejecutar(dataset, sujetos, condiciones, salida, evaluar_fn):
    '''
    Recorre sujetos x condiciones y debe devolver (tabla_unida, metricas)
    '''
    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    nombre_ds = Path(dataset).name
    hechos, saltados, fallidos = 0, 0, []
    total = len(sujetos) * len(condiciones)
    t0 = time.time()

    for s in sujetos:
        for cond in condiciones:
            destino = salida / f'{nombre_ds}__{s.name}__{cond}.csv'
            contador = hechos + saltados + len(fallidos) + 1
            if destino.exists():
                saltados += 1
                continue
            factor, factor_final = CONDICIONES[cond]
            try:
                unida, m = evaluar_fn(s, factor, factor_final)
                unida = unida.copy()
                unida.insert(0, 'condicion', cond)
                unida.insert(0, 'sujeto', s.name)
                unida.insert(0, 'dataset', nombre_ds)
                unida.to_csv(destino, index=False)
                hechos += 1
            except Exception:
                fallidos.append(destino.name)

    minutos = (time.time() - t0) / 60
    return hechos, saltados, fallidos


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('experimento', choices=list(CONDICIONES_POR_EXPERIMENTO))
    ap.add_argument('--dataset', required=True, help='carpeta del dataset, p. ej. ../data/DATASET_2')
    ap.add_argument('--n', type=int, default=None, help='usar solo los primeros n sujetos')
    ap.add_argument('--sujetos', nargs="*", default=None, help='nombres de carpeta de sujetos concretos')
    ap.add_argument('--salida', default='../results/ventanas')
    ap.add_argument('--rehacer', action='store_true', help='borra los CSV existentes de estos clips y repite')
    a = ap.parse_args()

    from proyecto_final_entornos.evaluar_clip import evaluar_sujeto   

    todos = listar_sujetos(a.dataset)
    if a.sujetos:
        todos = [s for s in todos if s.name in a.sujetos]
    if a.n:
        todos = todos[:a.n]
    if not todos:
        raise SystemExit(f'No  se encuentran  sujetos con vid.avi en {a.dataset}')

    conds = CONDICIONES_POR_EXPERIMENTO[a.experimento]
    if a.rehacer:
        for s in todos:
            for c in conds:
                (Path(a.salida) / f'{Path(a.dataset).name}__{s.name}__{c}.csv').unlink(missing_ok=True)
    ejecutar(a.dataset, todos, conds, a.salida, evaluar_sujeto)