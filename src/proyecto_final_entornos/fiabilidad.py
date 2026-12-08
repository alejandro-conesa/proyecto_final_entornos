"""
Puertas de confianza (Persona A, semana 2).
Aquí vive TODO lo relacionado con la decisión «fiable / no fiable».

Los umbrales están en un único sitio (UMBRALES). Son PROVISIONALES: Persona B
os pasará los calibrados a mitad de semana. Solo hay que cambiar este diccionario.
"""
import numpy as np
from proyecto_final_entornos.rppg import chrom, fc_y_snr, VENTANA_S

FPS_UNIFORME = 30.0   # la webcam no da fps constantes: se remuestrea a esta frecuencia

UMBRALES = {
    "snr_min": 2.0,          # dB; por debajo -> «Señal débil»
    "movimiento_max": 0.03,  # std de la nariz / ancho de cara; por encima -> «Mucho movimiento»
    "brillo_min": 60.0,      # gris medio (0-255) en las ROIs; por debajo -> «Poca luz»
}


def clasificar(snr, movimiento, brillo, umbrales=UMBRALES):
    """Devuelve (estado, motivo). El orden importa: la poca luz y el movimiento
    suelen ser la causa de un SNR bajo, así que se comprueban antes."""
    if brillo < umbrales["brillo_min"]:
        return "no fiable", "Poca luz"
    if movimiento > umbrales["movimiento_max"]:
        return "no fiable", "Mucho movimiento"
    if snr < umbrales["snr_min"]:
        return "no fiable", "Señal débil"
    return "fiable", ""


def evaluar_ventana(ts, rgb, nariz, ancho, brillo, umbrales=UMBRALES):
    """
    ts: tiempos reales (s) de cada muestra; rgb (N,3); nariz (N,2); ancho (N,); brillo (N,).
    Remuestrea el RGB a FPS_UNIFORME en los últimos VENTANA_S segundos y devuelve
    un dict con fc_bpm, snr, movimiento, brillo, estado y motivo.
    """
    ts = np.asarray(ts, float)
    t1 = ts[-1]
    t0 = max(ts[0], t1 - VENTANA_S)
    sel = ts >= t0
    ts, rgb, nariz = ts[sel], np.asarray(rgb)[sel], np.asarray(nariz)[sel]
    ancho, brillo = np.asarray(ancho)[sel], np.asarray(brillo)[sel]

    rejilla = np.arange(t0, t1, 1.0 / FPS_UNIFORME)
    rgb_u = np.stack([np.interp(rejilla, ts, rgb[:, c]) for c in range(3)], axis=1)

    fc, snr = fc_y_snr(chrom(rgb_u, FPS_UNIFORME), FPS_UNIFORME)
    mov = float(np.sqrt((nariz.std(axis=0) ** 2).sum()) / ancho.mean())
    br = float(brillo.mean())
    estado, motivo = clasificar(snr, mov, br, umbrales)
    return {"fc_bpm": float(fc), "snr": float(snr), "movimiento": mov,
            "brillo": br, "estado": estado, "motivo": motivo}
