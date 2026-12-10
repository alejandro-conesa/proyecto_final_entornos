'''
Figuras y tablas finales para la memoria (semana 3, Persona B).

Lee las ventanas de results/ventanas (las que deja experimento.py) y los umbrales de
fiabilidad.py, y escribe en results/figuras/:
  fig_movimiento.png       error de cada ventana frente al movimiento, con el umbral
  fig_iluminacion.png      MAE por condición de luz y por tramo de brillo, con el umbral
  fig_cobertura_error.png  curva cobertura-error de la puerta de SNR y de las tres puertas
  tabla_sujetos.csv        MAE, % a ±5 bpm y RMSE por sujeto y condición
  tabla_puertas.csv        por condición: cobertura, error sin/con puertas y motivos de rechazo

Uso (desde src/):
  uv run python -m proyecto_final_entornos.figuras
'''
import argparse
from pathlib import Path

import matplotlib
import matplotlib.ticker
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from proyecto_final_entornos.analisis import cargar, curva_cobertura_error, tabla_brillo, ORDEN_CONDICIONES
from proyecto_final_entornos.fiabilidad import UMBRALES, clasificar

AZUL, NARANJA = '#257de0', '#f47230'           # series 1 y 2 de la paleta de referencia
TINTA, TINTA2, REJILLA, EJE = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
NOMBRES_COND = {'original': 'Original', 'oscuro_0.6': 'Brillo\nx0,6',
                'oscuro_0.3': 'Brillo\nx0,3', 'brusco_1.0_a_0.3': 'Cambio brusco\nx1 a x0,3'}

plt.rcParams.update({
    'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9,
    'axes.edgecolor': EJE, 'axes.labelcolor': TINTA2, 'axes.titlecolor': TINTA,
    'xtick.color': TINTA2, 'ytick.color': TINTA2, 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.grid': True, 'grid.color': REJILLA,
    'grid.linewidth': 0.6, 'axes.axisbelow': True, 'legend.frameon': False,
    'savefig.dpi': 300, 'savefig.bbox': 'tight', 'axes.formatter.use_locale': False,
})
EJE_COMA = matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}'.replace('.', ','))


def ejes_con_coma(ax):
    ax.xaxis.set_major_formatter(EJE_COMA)
    ax.yaxis.set_major_formatter(EJE_COMA)


def coma(x, dec=1):
    '''Número con coma decimal, para los textos de las figuras.'''
    return f'{x:.{dec}f}'.replace('.', ',')


def anotar_umbrales(df):
    m = [clasificar(s, mv, b) for s, mv, b in zip(df['snr'], df['movimiento'], df['brillo'])]
    df = df.copy()
    df['fiable'] = [e == 'fiable' for e, _ in m]
    df['motivo'] = [mo or 'fiable' for _, mo in m]
    return df


def resumen(g):
    e = g['error'].dropna()
    return {'n_ventanas': len(g), 'MAE_bpm': e.mean(), 'pct_dentro_5bpm': 100 * (e <= 5).mean(),
            'RMSE_bpm': np.sqrt((e ** 2).mean())}


# ------------------------------------------------------------------ tablas
def tabla_sujetos(df):
    filas = [{'dataset': ds, 'sujeto': s, 'condicion': c, **resumen(g)}
             for (ds, s, c), g in df.groupby(['dataset', 'sujeto', 'condicion'])]
    return pd.DataFrame(filas)


def tabla_puertas(df):
    filas = []
    grupos = [('Movimiento (DATASET_2)', df[df['dataset'] == 'DATASET_2'])]
    ilu = df[df['dataset'] == 'DATASET_1']
    grupos += [(f'Iluminación: {NOMBRES_COND[c].replace(chr(10), " ")}', ilu[ilu['condicion'] == c])
               for c in ORDEN_CONDICIONES if c in set(ilu['condicion'])]
    grupos.append(('Todas las ventanas', df))
    for nombre, g in grupos:
        a = g[g['fiable']]
        sin, con = resumen(g), resumen(a)
        filas.append({
            'grupo': nombre, 'n_ventanas': len(g),
            'MAE_sin_puertas': sin['MAE_bpm'], 'pct5_sin_puertas': sin['pct_dentro_5bpm'],
            'cobertura_%': 100 * len(a) / len(g),
            'MAE_con_puertas': con['MAE_bpm'], 'pct5_con_puertas': con['pct_dentro_5bpm'],
            'rech_poca_luz': int((g['motivo'] == 'Poca luz').sum()),
            'rech_movimiento': int((g['motivo'] == 'Mucho movimiento').sum()),
            'rech_senal_debil': int((g['motivo'] == 'Señal débil').sum()),
        })
    return pd.DataFrame(filas)


# ----------------------------------------------------------------- figuras
def fig_movimiento(df, ruta):
    d = df[df['condicion'] == 'original'].dropna(subset=['error', 'movimiento'])
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for ds, color, marca, nombre in [('DATASET_1', AZUL, 'o', 'DATASET_1'),
                                     ('DATASET_2', NARANJA, '^', 'DATASET_2')]:
        g = d[d['dataset'] == ds]
        ax.scatter(g['movimiento'], g['error'], s=12, marker=marca, color=color, alpha=0.65,
                   linewidths=0, label=f'{nombre}, {len(g)} ventanas')
    umbral = UMBRALES['movimiento_max']
    ax.axvline(umbral, color=TINTA, lw=1, ls='--')
    ax.axhline(5, color=TINTA2, lw=0.8, ls=':')
    ax.text(umbral, ax.get_ylim()[1] * 0.6, f' umbral\n {coma(umbral, 3)}', va='center', color=TINTA, fontsize=8)
    ax.text(d['movimiento'].max(), 5, '±5 bpm ', ha='right', va='bottom', color=TINTA2, fontsize=8)
    ax.set_xlabel('Movimiento en la ventana (desv. típica de la nariz / ancho de la cara)')
    ax.set_ylabel('Error absoluto (bpm)')
    ax.set_title('Error de cada ventana de 10 s frente al movimiento de la cabeza (vídeos originales)', loc='left')
    ax.legend(loc='upper left', fontsize=8, markerscale=1.5)
    ejes_con_coma(ax)
    fig.savefig(ruta)
    plt.close(fig)


def fig_iluminacion(df, ruta):
    ilu = df[df['dataset'] == 'DATASET_1']
    conds = [c for c in ORDEN_CONDICIONES if c in set(ilu['condicion'])]
    r = [resumen(ilu[ilu['condicion'] == c]) for c in conds]
    tb = tabla_brillo(df)
    tb = tb[tb['aviso'] == '']

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw={'width_ratios': [1, 1.4]})
    x = np.arange(len(conds))
    a1.bar(x, [v['MAE_bpm'] for v in r], width=0.6, color=AZUL)
    for xi, v in zip(x, r):
        a1.text(xi, v['MAE_bpm'], f"{coma(v['MAE_bpm'], 2)}\n({coma(v['pct_dentro_5bpm'])} %)",
                ha='center', va='bottom', fontsize=7.5, color=TINTA)
    a1.set_xticks(x, [NOMBRES_COND[c] for c in conds], fontsize=7.5)
    a1.set_ylabel('MAE (bpm)')
    a1.set_ylim(0, max(v['MAE_bpm'] for v in r) * 1.35)
    a1.set_title('a) Por condición de luz (DATASET_1)', loc='left')
    a1.grid(axis='x', visible=False)

    centros = (tb['brillo_desde'] + tb['brillo_hasta']) / 2
    a2.bar(centros, tb['MAE_bpm'], width=17, color=AZUL)
    umbral = UMBRALES['brillo_min']
    a2.axvline(umbral, color=TINTA, lw=1, ls='--')
    a2.text(umbral, a2.get_ylim()[1] * 0.97, f'  umbral {umbral:.0f}', va='top', color=TINTA, fontsize=8)
    a2.set_xlabel('Brillo medio en las ROIs (nivel de gris, 0-255)')
    a2.set_ylabel('MAE (bpm)')
    a2.set_title('b) Por tramo de brillo (todas las ventanas)', loc='left')
    a1.yaxis.set_major_formatter(EJE_COMA); ejes_con_coma(a2)
    a2.grid(axis='x', visible=False)
    fig.text(0.01, -0.03, 'Entre paréntesis: % de ventanas con error ≤ 5 bpm. Oscurecimiento sintético con '
             'ruido gaussiano (σ = 4) y cuantización a 8 bits.', fontsize=7, color=TINTA2)
    fig.tight_layout()
    fig.savefig(ruta)
    plt.close(fig)


def fig_cobertura_error(df, ruta):
    curva = curva_cobertura_error(df)
    snr = UMBRALES['snr_min']
    a_snr = df[(df['snr'] >= snr) & df['fc_bpm'].notna()]
    a_tres = df[df['fiable']]
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.plot(curva['cobertura_%'], curva['MAE_bpm'], '-o', color=AZUL, lw=2, ms=6,
            label='Solo puerta de SNR (umbrales por cuantiles)')
    for _, f in curva.iterrows():
        ax.annotate(f"SNR ≥ {coma(f['umbral_snr']).replace('-', '−')} dB", (f['cobertura_%'], f['MAE_bpm']),
                    textcoords='offset points', xytext=(4, 7), fontsize=7, color=TINTA2)
    ax.plot(100 * len(a_snr) / len(df), a_snr['error'].mean(), 'D', color=AZUL, ms=8,
            markeredgecolor='white', markeredgewidth=1.5, label=f"Umbral elegido: SNR ≥ {coma(snr, 2).replace('-', '−')} dB")
    ax.plot(100 * len(a_tres) / len(df), a_tres['error'].mean(), 's', color=NARANJA, ms=8,
            markeredgecolor='white', markeredgewidth=1.5, label='Las tres puertas (SNR, movimiento, brillo)')
    ax.invert_xaxis()
    ax.set_ylim(0, curva['MAE_bpm'].max() * 1.2)
    ax.set_xlabel('Cobertura (% de ventanas en las que se da una FC)')
    ax.set_ylabel('MAE en las ventanas aceptadas (bpm)')
    ax.set_title(f'Cobertura frente a error ({len(df)} ventanas de los dos experimentos)', loc='left')
    ax.legend(loc='upper right', fontsize=7.5)
    ejes_con_coma(ax)
    fig.savefig(ruta)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ventanas', default='../results/ventanas')
    ap.add_argument('--salida', default='../results/figuras')
    a = ap.parse_args()
    salida = Path(a.salida)
    salida.mkdir(parents=True, exist_ok=True)

    df = anotar_umbrales(cargar(a.ventanas))
    ts, tp = tabla_sujetos(df), tabla_puertas(df)
    ts.to_csv(salida / 'tabla_sujetos.csv', index=False)
    tp.to_csv(salida / 'tabla_puertas.csv', index=False)
    print(ts.round(2).to_string(index=False), '\n')
    print(tp.round(2).to_string(index=False))

    fig_movimiento(df, salida / 'fig_movimiento.png')
    fig_iluminacion(df, salida / 'fig_iluminacion.png')
    fig_cobertura_error(df, salida / 'fig_cobertura_error.png')
    print(f'\nFiguras y tablas en {salida}')


if __name__ == '__main__':
    main()
