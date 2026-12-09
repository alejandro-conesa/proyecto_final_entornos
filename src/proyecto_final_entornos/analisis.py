'''
Este scrip lee los CSV que deja experimentos.py y produce:
  1. tabla_movimiento.csv     MAE y % a ±5 bpm según cuánto se mueve la cabeza (terciles)
  2. tabla_iluminacion.csv    MAE y % a ±5 bpm por condición de luz
  3. tabla_brillo.csv         MAE y % a ±5 bpm por tramos de brillo (¿desde qué brillo falla?)
  4. curva_cobertura_error.csv / .png    al exigir más SNR: menos resultados, menos error
  5. umbrales_para_A.json     los tres umbrales propuestos (SNR, movimiento, brillo)

Uso (desde src/):
  python analisis.py
  python analisis.py --mov-dataset DATASET_2 --ilu-dataset DATASET_1 --mae-objetivo 3 --cobertura-min 50
'''
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')        
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

UMBRAL_ACIERTO = 5.0   
ORDEN_CONDICIONES = ['original', 'oscuro_0.6', 'oscuro_0.3', 'brusco_1.0_a_0.3']


def cargar(carpeta):
    ficheros = sorted(Path(carpeta).glob("*.csv"))
    if not ficheros:
        raise SystemExit(f'No hay CSV en {carpeta}. Hay que ejecutar antes experimentos.py')
    df = pd.concat([pd.read_csv(f) for f in ficheros], ignore_index=True)
    df['error'] = (df['fc_bpm'] - df['fc_ref']).abs()    
    return df


def resumir(g):
    '''
    MAE y % a ±5 bpm de un grupo de ventanas (ignora las que no tienen FC)
    '''
    v = g.dropna(subset=['error'])
    return {
        'n_ventanas': len(g),
        'MAE_bpm': float(v["error"].mean()) if len(v) else np.nan,
        'pct_dentro_5bpm': float(100 * (v['error'] <= UMBRAL_ACIERTO).mean()) if len(v) else np.nan,
    }


# experimento de movimiento
def tabla_movimiento(df):
    '''
    Divide las ventanas en terciles de movimiento (poco / medio / mucho)
    '''
    d = df.dropna(subset=['movimiento', 'error']).copy()
    d['tercil'], bordes = pd.qcut(d['movimiento'], 3, labels=False, retbins=True, duplicates='drop')
    nombres = ['poco movimiento', 'movimiento medio', 'mucho movimiento']
    filas = []
    for k in sorted(d['tercil'].unique()):
        g = d[d['tercil'] == k]
        filas.append({'grupo': nombres[int(k)],
                      'mov_desde': g['movimiento'].min(), 'mov_hasta': g['movimiento'].max(),
                      **resumir(g)})
    return pd.DataFrame(filas), bordes


# experimento de iluminación
def tabla_iluminacion(df):
    filas = []
    for cond in [c for c in ORDEN_CONDICIONES if c in set(df['condicion'])]:
        g = df[df['condicion'] == cond]
        filas.append({'condicion': cond, 'brillo_medio': float(g['brillo'].mean()), **resumir(g)})
    return pd.DataFrame(filas)


def tabla_brillo(df, paso=20, min_ventanas=10):
    '''
    Error por tramos de brillo (gris medio en las ROIs, escala 0-255)
    '''
    d = df.dropna(subset=['brillo']).copy()
    tope = int(np.ceil(d['brillo'].max() / paso) * paso) + paso
    bordes = np.arange(0, tope + 1, paso)
    d['tramo'] = pd.cut(d['brillo'], bordes, right=False)
    filas = []
    for tramo, g in d.groupby('tramo', observed=True):
        filas.append({'brillo_desde': int(tramo.left), 'brillo_hasta': int(tramo.right),
                      **resumir(g),
                      'aviso': 'pocas ventanas, no te fíes' if len(g) < min_ventanas else ''})
    return pd.DataFrame(filas)


# curva cobertura-error
def _aceptadas(df, umbral_snr):
    return df[(df["snr"] >= umbral_snr) & df['fc_bpm'].notna()]


def curva_cobertura_error(df, cuantiles=(0.0, 0.2, 0.4, 0.6, 0.8)):
    '''
    Para varios umbrales de SNR: % de ventanas aceptadas y MAE solo en ellas.
    '''
    total = len(df)
    filas = []
    for q in cuantiles:
        thr = float(df['snr'].quantile(q))
        acept = _aceptadas(df, thr)
        filas.append({'umbral_snr': thr, 'cobertura_%': 100 * len(acept) / total, **resumir(acept)})
    return pd.DataFrame(filas).drop(columns='n_ventanas').assign(n_aceptadas=lambda t: (t['cobertura_%'] * total / 100).round().astype(int))


def dibujar_curva(curva, ruta_png):
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.plot(curva['cobertura_%'], curva['MAE_bpm'], 'o-')
    for _, f in curva.iterrows():
        ax.annotate(f'SNR ≥ {f['umbral_snr']:.1f} dB', (f['cobertura_%'], f['MAE_bpm']),
                    textcoords='offset points', xytext=(6, 6), fontsize=8)
    ax.set_xlabel('Cobertura (% de ventanas aceptadas)')
    ax.set_ylabel('MAE en las ventanas aceptadas (bpm)')
    ax.set_title('Cobertura frente a error')
    ax.invert_xaxis()      
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ruta_png, dpi=150)
    plt.close(fig)


# umbrales para A
def sugerir_snr(df, mae_objetivo, cobertura_min, mejora=0.5):
    '''
    Umbral de SNR más bajo (= más cobertura) que consigue MAE <= objetivo
    sin bajar de la cobertura mínima. Si no existe, el de menor MAE con esa cobertura.

    El objetivo efectivo es el menor entre `mae_objetivo` y `mejora` x el MAE sin
    puerta: si sin filtrar ya se cumple el objetivo absoluto, el umbral saldría igual
    al SNR mínimo de los datos y la puerta no rechazaría nada.
    '''
    total = len(df)
    mae_objetivo = min(mae_objetivo, mejora * resumir(df)['MAE_bpm'])
    umbrales = np.unique(df["snr"].quantile(np.linspace(0, 0.95, 40)).to_numpy())
    cand = []
    for thr in umbrales:
        acept = _aceptadas(df, thr)
        if len(acept) == 0:
            continue
        cand.append((thr, 100 * len(acept) / total, float(acept['error'].mean())))
    ok_cob = [c for c in cand if c[1] >= cobertura_min]
    cumplen = [c for c in ok_cob if c[2] <= mae_objetivo]
    if cumplen:
        thr, cob, mae = min(cumplen, key=lambda c: c[0])
        return thr, cob, mae, True
    pool = ok_cob or cand
    thr, cob, mae = min(pool, key=lambda c: c[2])
    return thr, cob, mae, False


def sugerir_movimiento(tabla_mov, bordes):
    '''
    Si el movimiento empeora el error (tercil alto >= 1,25 x tercil bajo), el umbral
    es el borde entre el tercil medio y el alto. Si no lo empeora, rechazar el tercil
    alto tiraría un tercio de ventanas buenas sin motivo: se usa el movimiento máximo
    observado (hasta ahí los datos no muestran degradación).
    '''
    poco, mucho = tabla_mov['MAE_bpm'].iloc[0], tabla_mov['MAE_bpm'].iloc[-1]
    ratio = float(mucho / poco) if poco and poco > 0 else np.nan
    influye = bool(ratio >= 1.25)
    if influye and len(bordes) >= 3:
        valor = float(bordes[-2])
    else:
        valor = float(tabla_mov['mov_hasta'].max())
    return valor, ratio, influye


def sugerir_brillo(df):
    '''
    Brillo mínimo: el borde superior del tramo con error excesivo más claro de entre
    los que están por debajo del brillo normal (mediana de los vídeos sin degradar).
    Error excesivo = > 1,5 x el error de los vídeos sin degradar (o +1 bpm si eso es más).

    Solo se miran los tramos oscuros: un tramo muy claro con error alto (p. ej. por
    sobreexposición) no debe subir el umbral de «Poca luz».
    '''
    orig = df[df['condicion'] == 'original']
    base = resumir(orig)['MAE_bpm']
    if not np.isfinite(base):
        orig, base = df, resumir(df)['MAE_bpm']
    limite = max(1.5 * base, base + 1.0)
    brillo_normal = float(orig['brillo'].median())
    t = tabla_brillo(df)
    t = t[(t['aviso'] == '') & (t['brillo_hasta'] <= brillo_normal)]
    malos = t[t['MAE_bpm'] > limite]
    if malos.empty:
        return 0.0, base, limite
    return float(malos['brillo_hasta'].max()), base, limite


def evaluar_puertas(df, snr_min, mov_max, brillo_min):
    '''
    Aplica las tres puertas juntas
    '''
    total = len(df)
    ok = (df['snr'] >= snr_min) & (df['movimiento'] <= mov_max) & (df['brillo'] >= brillo_min) & df['fc_bpm'].notna()
    filas = [{'caso': 'sin puertas (todo se acepta)', 'cobertura_%': 100 * df['fc_bpm'].notna().mean(), **resumir(df)}]
    filas.append({'caso': 'con las tres puertas', 'cobertura_%': 100 * ok.sum() / total, **resumir(df[ok])})
    return pd.DataFrame(filas)

def mostrar(titulo, tabla):
    print(f"\n=== {titulo} ===")
    print(tabla.round(2).to_string(index=False))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ventanas', default='../results/ventanas')
    ap.add_argument('--salida', default='../results')
    ap.add_argument('--mov-dataset', default='DATASET_2')
    ap.add_argument('--ilu-dataset', default='DATASET_1')
    ap.add_argument('--mae-objetivo', type=float, default=3.0, help='MAE que quieres conseguir con la puerta de SNR (bpm)')
    ap.add_argument('--cobertura-min', type=float, default=50.0, help='cobertura mínima aceptable (%%)')
    a = ap.parse_args()

    salida = Path(a.salida)
    salida.mkdir(parents=True, exist_ok=True)
    df = cargar(a.ventanas)
    print(f'Cargadas {len(df)} ventanas de {df[['dataset', 'sujeto', 'condicion']].drop_duplicates().shape[0]} clips')

    # 1. Movimiento
    mov = df[(df['dataset'] == a.mov_dataset) & (df['condicion'] == 'original')]
    tm = bordes = None
    if len(mov) >= 3:
        tm, bordes = tabla_movimiento(mov)
        mostrar(f'1. MOVIMIENTO ({a.mov_dataset}, vídeos originales)', tm)
        tm.to_csv(salida / 'tabla_movimiento.csv', index=False)
    else:
        print(f"\n(No hay datos de movimiento de {a.mov_dataset}: ejecuta 'experimentos.py movimiento')")

    # 2. Iluminación
    ilu = df[df['dataset'] == a.ilu_dataset]
    if len(ilu):
        ti = tabla_iluminacion(ilu)
        mostrar(f'2a. ILUMINACIÓN por condición ({a.ilu_dataset})', ti)
        ti.to_csv(salida / 'tabla_iluminacion.csv', index=False)
    else:
        print(f"\n(No hay datos de iluminación de {a.ilu_dataset}: ejecuta 'experimentos.py iluminacion')")
    tb = tabla_brillo(df)
    mostrar('2b. ERROR POR TRAMOS DE BRILLO (todos los clips)', tb)
    tb.to_csv(salida / 'tabla_brillo.csv', index=False)

    # 3. Curva cobertura-error
    curva = curva_cobertura_error(df)
    mostrar('3. CURVA COBERTURA-ERROR (todas las ventanas de los dos experimentos)', curva)
    curva.to_csv(salida / 'curva_cobertura_error.csv', index=False)
    dibujar_curva(curva, salida / 'curva_cobertura_error.png')

    # 4. Umbrales
    snr_min, cob, mae, cumple = sugerir_snr(df, a.mae_objetivo, a.cobertura_min)

    if tm is not None:
        mov_max, ratio, influye = sugerir_movimiento(tm, bordes)
    else:
        mov_max = float("inf")

    brillo_min, base, limite = sugerir_brillo(df)

    print(f'\nSNR: umbral {snr_min:.2f} dB -> cobertura {cob:.1f} %, MAE {mae:.2f} bpm' + ('' if cumple else ' (no alcanza el objetivo)'))
    if tm is not None:
        print(f'Movimiento: umbral {mov_max:.4f} (MAE tercil alto / bajo = {ratio:.2f}; ' +
              ('el movimiento empeora el error)' if influye else 'no empeora el error: se usa el máximo observado)'))
    print(f'Brillo: umbral {brillo_min:.0f} (error excesivo si MAE > {limite:.2f} bpm)')

    val = evaluar_puertas(df, snr_min, mov_max, brillo_min)
    mostrar('Comprobación: las tres puertas juntas', val)

    umbrales = {'snr_min': round(snr_min, 2),
                'movimiento_max': None if not np.isfinite(mov_max) else round(mov_max, 4),
                'brillo_min': round(brillo_min, 1),
                'nota': 'Calibrados con experimentos.py + analisis.py. Fiable si snr>=snr_min, movimiento<=movimiento_max y brillo>=brillo_min'}
    (salida / 'umbrales_para_A.json').write_text(json.dumps(umbrales, indent=2, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()