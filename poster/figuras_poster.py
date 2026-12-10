'''
Figuras del póster, dibujadas al tamaño físico de una columna de A3 (86 mm) para que el texto
tenga su tamaño real (7-8 pt). Mismos datos y umbrales que src/proyecto_final_entornos/figuras.py.

Uso (desde la raíz del proyecto; lo llama poster.py):
  uv run python poster/figuras_poster.py
'''
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from proyecto_final_entornos import figuras as F
from proyecto_final_entornos.analisis import cargar, curva_cobertura_error, tabla_brillo, ORDEN_CONDICIONES
from proyecto_final_entornos.fiabilidad import UMBRALES

RAIZ = Path(__file__).resolve().parent.parent
SALIDA = RAIZ / 'poster'
ANCHO = 86 / 25.4          # pulgadas: una columna del póster A3

plt.rcParams.update({'font.size': 7.5, 'axes.titlesize': 8, 'axes.labelsize': 7.5,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 6.8,
                     'savefig.dpi': 600, 'font.family': 'Arial'})
NOMBRES = {'original': 'Original', 'oscuro_0.6': 'Brillo\n×0,6', 'oscuro_0.3': 'Brillo\n×0,3',
           'brusco_1.0_a_0.3': 'Cambio\nbrusco'}


def cobertura(df):
    curva = curva_cobertura_error(df)
    snr = UMBRALES['snr_min']
    a_snr = df[(df['snr'] >= snr) & df['fc_bpm'].notna()]
    a_tres = df[df['fiable']]
    fig, ax = plt.subplots(figsize=(ANCHO, 2.25))
    ax.plot(curva['cobertura_%'], curva['MAE_bpm'], '-o', color=F.AZUL, lw=1.8, ms=4.5,
            label='Solo puerta de SNR (percentiles 0–80)')
    for _, f in curva.iterrows():
        ax.annotate(f"≥ {F.coma(f['umbral_snr']).replace('-', '−')} dB", (f['cobertura_%'], f['MAE_bpm']),
                    textcoords='offset points', xytext=(3, 5), fontsize=6, color=F.TINTA2)
    ax.plot(100 * len(a_snr) / len(df), a_snr['error'].mean(), 'D', color=F.AZUL, ms=6,
            markeredgecolor='white', markeredgewidth=1.2,
            label=f"Umbral elegido: SNR ≥ {F.coma(snr, 2).replace('-', '−')} dB")
    ax.plot(100 * len(a_tres) / len(df), a_tres['error'].mean(), 's', color=F.NARANJA, ms=6,
            markeredgecolor='white', markeredgewidth=1.2, label='Las tres puertas')
    ax.invert_xaxis()
    ax.set_ylim(0, curva['MAE_bpm'].max() * 1.25)
    ax.set_xlabel('Cobertura (% de ventanas con FC)')
    ax.set_ylabel('MAE aceptadas (bpm)')
    ax.legend(loc='upper right')
    F.ejes_con_coma(ax)
    fig.tight_layout(pad=0.3)
    fig.savefig(SALIDA / 'fig_cobertura.png')
    plt.close(fig)


def iluminacion(df):
    ilu = df[df['dataset'] == 'DATASET_1']
    conds = [c for c in ORDEN_CONDICIONES if c in set(ilu['condicion'])]
    r = [F.resumen(ilu[ilu['condicion'] == c]) for c in conds]
    tb = tabla_brillo(df)
    tb = tb[tb['aviso'] == '']
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(ANCHO, 1.9), gridspec_kw={'width_ratios': [1, 1.25]})
    x = np.arange(len(conds))
    a1.bar(x, [v['MAE_bpm'] for v in r], width=0.62, color=F.AZUL)
    for xi, v in zip(x, r):
        a1.text(xi, v['MAE_bpm'] + 0.1, F.coma(v['MAE_bpm'], 2), ha='center', va='bottom', fontsize=6.3)
    a1.set_xticks(x, [NOMBRES[c] for c in conds], fontsize=6)
    a1.set_ylabel('MAE (bpm)')
    a1.set_ylim(0, max(v['MAE_bpm'] for v in r) * 1.25)
    a1.set_title('a) Condición de luz', loc='left')
    a1.grid(axis='x', visible=False)
    a1.yaxis.set_major_formatter(F.EJE_COMA)

    centros = (tb['brillo_desde'] + tb['brillo_hasta']) / 2
    a2.bar(centros, tb['MAE_bpm'], width=16, color=F.AZUL)
    u = UMBRALES['brillo_min']
    a2.axvline(u, color=F.TINTA, lw=0.9, ls='--')
    a2.text(u + 4, a2.get_ylim()[1] * 0.95, f'umbral {u:.0f}', va='top', fontsize=6.3)
    a2.set_xlabel('Brillo en la piel (gris, 0–255)')
    a2.set_title('b) Tramo de brillo', loc='left')
    a2.grid(axis='x', visible=False)
    F.ejes_con_coma(a2)
    fig.tight_layout(pad=0.3, w_pad=0.8)
    fig.savefig(SALIDA / 'fig_iluminacion.png')
    plt.close(fig)


def movimiento(df):
    d = df[df['condicion'] == 'original'].dropna(subset=['error', 'movimiento'])
    fig, ax = plt.subplots(figsize=(ANCHO, 1.75))
    for ds, color, marca in [('DATASET_1', F.AZUL, 'o'), ('DATASET_2', F.NARANJA, '^')]:
        g = d[d['dataset'] == ds]
        ax.scatter(g['movimiento'], g['error'], s=7, marker=marca, color=color, alpha=0.65, linewidths=0,
                   label=f'{ds} ({len(g)} ventanas)')
    u = UMBRALES['movimiento_max']
    ax.axvline(u, color=F.TINTA, lw=0.9, ls='--')
    ax.text(u, 20, f' umbral {F.coma(u, 3)}', fontsize=6.3, va='center')
    ax.axhline(5, color=F.TINTA2, lw=0.7, ls=':')
    ax.set_xlabel('Movimiento (desv. típica nariz / ancho de cara)')
    ax.set_ylabel('Error (bpm)')
    ax.legend(loc='upper left', markerscale=1.6, handletextpad=0.2)
    F.ejes_con_coma(ax)
    fig.tight_layout(pad=0.3)
    fig.savefig(SALIDA / 'fig_movimiento.png')
    plt.close(fig)


def main():
    df = F.anotar_umbrales(cargar(RAIZ / 'results/ventanas'))
    cobertura(df); iluminacion(df); movimiento(df)


if __name__ == '__main__':
    main()
