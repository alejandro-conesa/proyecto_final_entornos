"""
Pipeline rPPG: vídeo/carpeta de imágenes de una cara -> tabla con FC por segundo.

Método: ROIs (frente + mejillas, MediaPipe Face Mesh) -> media RGB por fotograma
        -> CHROM (de Haan y Jeanne, 2013) -> Welch -> pico en 45-240 bpm.
"""
import argparse
import os
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, welch

# ---------------------------------------------------------------- parámetros
VENTANA_S = 10          # duración de ventana (s)
PASO_S = 1              # paso entre ventanas (s)
F_MIN, F_MAX = 0.75, 4.0  # Hz  (45-240 bpm)

ROIS = {
    "frente":        [67, 109, 10, 338, 297, 336, 9, 107],
    "mejilla_izq":   [116, 117, 118, 101, 36, 205, 187, 123],
    "mejilla_der":   [345, 346, 347, 330, 266, 425, 411, 352],
}
NARIZ = 1                 # punta de la nariz
BORDE_IZQ, BORDE_DER = 234, 454   # para medir el ancho de la cara


# ------------------------------------------------------------ lectura de datos
def iterar_fotogramas(ruta):
    """Devuelve fotogramas BGR de un vídeo o de una carpeta de imágenes (orden alfabético)."""
    import cv2
    if os.path.isdir(ruta):
        exts = (".png", ".jpg", ".jpeg", ".bmp")
        archivos = sorted(f for f in os.listdir(ruta) if f.lower().endswith(exts))
        for f in archivos:
            img = cv2.imread(os.path.join(ruta, f))
            if img is not None:
                yield img
    else:
        cap = cv2.VideoCapture(ruta)
        while True:
            ok, img = cap.read()
            if not ok:
                break
            yield img
        cap.release()


def fps_de_video(ruta, por_defecto=30.0):
    import cv2
    if os.path.isdir(ruta):
        return por_defecto
    cap = cv2.VideoCapture(ruta)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return fps if fps and fps > 1 else por_defecto


# ---------------------------------------------------- landmarks y señal RGB
def crear_face_mesh(estatico=False):
    import mediapipe as mp
    return mp.solutions.face_mesh.FaceMesh(
        static_image_mode=estatico, max_num_faces=1,
        refine_landmarks=False, min_detection_confidence=0.5,
        min_tracking_confidence=0.5)


def extraer_trazas(fotogramas, degradar=None, face_mesh=None):
    """
    Por cada fotograma devuelve: RGB medio (promedio de las ROIs), posición de la
    nariz, ancho de la cara y brillo (gris medio en las ROIs).
    Si no hay cara, repite el valor anterior (y avisa en 'cara_ok').
    """
    import cv2
    fm = face_mesh or crear_face_mesh()
    rgb, nariz, ancho, brillo, cara_ok = [], [], [], [], []
    prev = None
    for img in fotogramas:
        if degradar is not None:
            img = degradar(img)
        h, w = img.shape[:2]
        res = fm.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        if res.multi_face_landmarks:
            lm = res.multi_face_landmarks[0].landmark
            pts = np.array([[p.x * w, p.y * h] for p in lm])
            medias_rgb, medias_gris = [], []
            for idx in ROIS.values():
                mask = np.zeros((h, w), np.uint8)
                cv2.fillPoly(mask, [pts[idx].astype(np.int32)], 1)
                if mask.sum() == 0:
                    continue
                b, g, r = [img[..., c][mask == 1].mean() for c in range(3)]
                medias_rgb.append([r, g, b])
                medias_gris.append(0.299 * r + 0.587 * g + 0.114 * b)
            if medias_rgb:
                cur = (np.mean(medias_rgb, axis=0), pts[NARIZ],
                       np.linalg.norm(pts[BORDE_IZQ] - pts[BORDE_DER]),
                       float(np.mean(medias_gris)))
                prev = cur
                ok = True
            else:
                cur, ok = prev, False
        else:
            cur, ok = prev, False
        if cur is None:        # aún no ha aparecido ninguna cara
            continue
        rgb.append(cur[0]); nariz.append(cur[1]); ancho.append(cur[2]); brillo.append(cur[3])
        cara_ok.append(ok)
    return (np.array(rgb), np.array(nariz), np.array(ancho),
            np.array(brillo), np.array(cara_ok))


# ------------------------------------------------------------------ CHROM
def _paso_banda(x, fps, orden=3):
    b, a = butter(orden, [F_MIN, F_MAX], btype="bandpass", fs=fps)
    return filtfilt(b, a, x)


def chrom(rgb, fps):
    """rgb: (N,3) con columnas R,G,B de una ventana. Devuelve la señal de pulso (N,)."""
    n = rgb / rgb.mean(axis=0)                     # normalización por la media de la ventana
    X = 3 * n[:, 0] - 2 * n[:, 1]
    Y = 1.5 * n[:, 0] + n[:, 1] - 1.5 * n[:, 2]
    Xf, Yf = _paso_banda(X, fps), _paso_banda(Y, fps)
    alfa = np.std(Xf) / (np.std(Yf) + 1e-12)
    return Xf - alfa * Yf


# ------------------------------------------------------- señal -> FC (+ SNR)
def espectro(pulso, fps):
    n = len(pulso)
    nperseg = int(n * 0.75)
    f, p = welch(pulso - pulso.mean(), fs=fps, nperseg=nperseg,
                 noverlap=nperseg * 3 // 4, nfft=8192)   # nfft grande = buena resolución
    return f, p


def fc_y_snr(pulso, fps, semiancho=0.1):
    """FC (bpm) del pico en 45-240 bpm y SNR (dB) estilo Bobbia et al. (2019).
    Ecuaciones 3-4 de Bobbia et al.: señal = bandas de semiancho `semiancho` alrededor del
    pico f0 y de 2·f0; ruido = resto de la banda 0,75-4 Hz. Ellos usan 0,1 Hz de anchura
    para su métrica de SNR (0,35 Hz para segmentar); aquí 0,1 Hz de semiancho."""
    f, p = espectro(pulso, fps)
    banda = (f >= F_MIN) & (f <= F_MAX)
    fb, pb = f[banda], p[banda]
    f0 = fb[np.argmax(pb)]
    en_pico = (np.abs(fb - f0) <= semiancho) | (np.abs(fb - 2 * f0) <= semiancho)
    señal = pb[en_pico].sum()
    ruido = pb[~en_pico].sum() + 1e-12
    return f0 * 60.0, 10 * np.log10(señal / ruido + 1e-12)


# ---------------------------------------------------------------- principal
def tabla_desde_trazas(rgb, nariz, ancho, brillo, fps):
    n_v, n_p = int(round(VENTANA_S * fps)), int(round(PASO_S * fps))
    filas = []
    for ini in range(0, len(rgb) - n_v + 1, n_p):
        sl = slice(ini, ini + n_v)
        fc, snr = fc_y_snr(chrom(rgb[sl], fps), fps)
        mov = np.sqrt((nariz[sl].std(axis=0) ** 2).sum()) / ancho[sl].mean()
        filas.append({"tiempo": (ini + n_v) / fps,   # instante en que termina la ventana
                      "fc_bpm": fc, "snr": snr,
                      "movimiento": mov, "brillo": brillo[sl].mean()})
    return pd.DataFrame(filas, columns=["tiempo", "fc_bpm", "snr", "movimiento", "brillo"])


def estimar_fc(ruta, fps=None, degradar=None):
    """Función que usa Persona B. 'degradar' es una función fotograma->fotograma (opcional)."""
    fps = fps or fps_de_video(ruta)
    rgb, nariz, ancho, brillo, _ = extraer_trazas(iterar_fotogramas(ruta), degradar)
    return tabla_desde_trazas(rgb, nariz, ancho, brillo, fps)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ruta", help="vídeo o carpeta de imágenes")
    ap.add_argument("--fps", type=float, default=None)
    ap.add_argument("--out", default=None, help="CSV de salida")
    a = ap.parse_args()
    df = estimar_fc(a.ruta, a.fps)
    print(df.round(2).to_string(index=False))
    if a.out:
        df.to_csv(a.out, index=False)
