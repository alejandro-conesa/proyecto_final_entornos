'''
Este script se encarga de leer el oxímetro y calcula
el pulso correcto cada segundo
'''
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, welch

F_MIN, F_MAX = 0.75, 4.0      
VENTANA_S, PASO_S = 10.0, 1.0
FS_REMUESTREO = 60.0                  


def leer_referencia(carpeta):
    '''
    Lee la referencia de un sujeto de UBFC-rPPG.
    Devuelve un DataFrame con: tiempo (s, empezando en 0), ppg, fc_oximetro.
    '''
    carpeta = Path(carpeta)
    f2 = carpeta / 'ground_truth.txt'
    f1 = carpeta / 'gtdump.xmp'

    if f2.exists():
        lineas = [np.array(l.split(), dtype=float)
                  for l in f2.read_text().splitlines() if l.strip()]
        ppg, fc, t = lineas[0], lineas[1], lineas[2]
    elif f1.exists():
        datos = np.loadtxt(f1, delimiter=",")
        t, fc, ppg = datos[:, 0] / 1000.0, datos[:, 1], datos[:, 3]

    t = t - t[0] 
    return pd.DataFrame({"tiempo": t, "ppg": ppg, "fc_oximetro": fc})


def fc_welch(x, fs):
    '''
    FC (bpm) de un fragmento de señal: pico del espectro de Welch en 45-240 bpm
    '''
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    # Mismos parámetros que espectro() de rppg.py (Persona A)
    nperseg = max(int(len(x) * 0.75), 8)
    f, p = welch(x, fs=fs, nperseg=nperseg, noverlap=nperseg * 3 // 4, nfft=8192)
    banda = (f >= F_MIN) & (f <= F_MAX)
    return 60.0 * f[banda][np.argmax(p[banda])]


def fc_referencia_ventanas(df, ventana_s=VENTANA_S, paso_s=PASO_S, fs=FS_REMUESTREO):
    '''
    Tabla (tiempo, fc_ref, fc_oxi_dispositivo) con una fila cada paso_s
    '''
    t = df["tiempo"].to_numpy()
    ok = np.concatenate([[True], np.diff(t) > 0])   # quita tiempos repetidos
    t, ppg, fc_dev = t[ok], df["ppg"].to_numpy()[ok], df["fc_oximetro"].to_numpy()[ok]

    t_u = np.arange(0.0, t[-1], 1.0 / fs)
    ppg_u = np.interp(t_u, t, ppg)

    b, a = butter(3, [F_MIN, F_MAX], btype="band", fs=fs)
    ppg_u = filtfilt(b, a, ppg_u)

    filas = []
    for fin in np.arange(ventana_s, t_u[-1] + 1e-9, paso_s):
        sel = (t_u > fin - ventana_s) & (t_u <= fin)
        sel_dev = (t > fin - ventana_s) & (t <= fin)
        filas.append({
            "tiempo": fin,
            "fc_ref": fc_welch(ppg_u[sel], fs),
            "fc_oxi_dispositivo": float(np.nanmean(fc_dev[sel_dev])),
        })
    return pd.DataFrame(filas)