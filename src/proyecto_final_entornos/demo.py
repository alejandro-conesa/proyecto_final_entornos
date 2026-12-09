"""
Demo con webcam (Persona A, semana 2). Uso:  python src/demo.py   ('q' para salir)

- Guarda las últimas muestras (≈10 s) en memoria; NO guarda vídeo en disco.
- Recalcula la FC una vez por segundo.
- Fiable: FC en grande (verde). No fiable: causa (rojo). Siempre: barra de SNR.
- Los textos van sin tildes porque las fuentes de OpenCV no las dibujan.
"""
import time
from collections import deque
import cv2
import numpy as np
from proyecto_final_entornos.rppg import ROIS, NARIZ, BORDE_IZQ, BORDE_DER, VENTANA_S, crear_face_mesh
from proyecto_final_entornos.fiabilidad import UMBRALES, evaluar_ventana

VERDE, ROJO, GRIS, BLANCO = (0, 200, 0), (0, 0, 220), (150, 150, 150), (255, 255, 255)
SIN_TILDES = {"Señal débil": "Senal debil"}


def medir_fotograma(img, fm):
    """RGB medio de las ROIs, nariz, ancho de cara y brillo. None si no hay cara."""
    h, w = img.shape[:2]
    res = fm.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    if not res.multi_face_landmarks:
        return None
    pts = np.array([[p.x * w, p.y * h] for p in res.multi_face_landmarks[0].landmark])
    rgbs, grises = [], []
    for idx in ROIS.values():
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [pts[idx].astype(np.int32)], 1)
        if mask.sum() == 0:
            continue
        b, g, r = [img[..., c][mask == 1].mean() for c in range(3)]
        rgbs.append([r, g, b])
        grises.append(0.299 * r + 0.587 * g + 0.114 * b)
    if not rgbs:
        return None
    return (np.mean(rgbs, axis=0), pts[NARIZ],
            float(np.linalg.norm(pts[BORDE_IZQ] - pts[BORDE_DER])), float(np.mean(grises)))


def texto(img, s, pos, escala, color, grosor=2):
    cv2.putText(img, s, pos, cv2.FONT_HERSHEY_SIMPLEX, escala, color, grosor, cv2.LINE_AA)


def barra_snr(img, snr, y):
    x0, ancho, alto, min_db, max_db = 20, 250, 18, -10.0, 10.0   # el umbral calibrado es negativo
    escala = lambda v: np.clip((v - min_db) / (max_db - min_db), 0, 1)
    cv2.rectangle(img, (x0, y), (x0 + ancho, y + alto), GRIS, 1)
    lleno = int(ancho * escala(snr))
    color = VERDE if snr >= UMBRALES["snr_min"] else ROJO
    cv2.rectangle(img, (x0, y), (x0 + lleno, y + alto), color, -1)
    xu = x0 + int(ancho * escala(UMBRALES["snr_min"]))
    cv2.line(img, (xu, y - 4), (xu, y + alto + 4), BLANCO, 2)   # marca del umbral
    texto(img, f"SNR {snr:.1f} dB", (x0 + ancho + 10, y + 15), 0.5, BLANCO, 1)


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("No se puede abrir la webcam")
    fm = crear_face_mesh()
    buf = deque()                      # (t, rgb, nariz, ancho, brillo)
    ultimo_calculo, resultado = 0.0, None

    while True:
        ok, img = cap.read()
        if not ok:
            break
        ahora = time.time()
        m = medir_fotograma(img, fm)
        if m is not None:
            buf.append((ahora, *m))
        while buf and ahora - buf[0][0] > VENTANA_S + 1:
            buf.popleft()

        cara_reciente = bool(buf) and ahora - buf[-1][0] < 2.0
        llena = bool(buf) and buf[-1][0] - buf[0][0] >= VENTANA_S - 0.5

        if cara_reciente and llena and ahora - ultimo_calculo >= 1.0:
            ts, rgb, nar, anc, bri = (np.array([b[i] for b in buf]) for i in range(5))
            resultado = evaluar_ventana(ts, rgb, nar, anc, bri)
            ultimo_calculo = ahora

        if not cara_reciente:
            resultado = None
            texto(img, "No se detecta cara", (20, 50), 1.0, ROJO)
        elif resultado is None:
            falta = max(0, VENTANA_S - (buf[-1][0] - buf[0][0]))
            texto(img, f"Midiendo... {falta:.0f} s", (20, 50), 1.0, BLANCO)
        elif resultado["estado"] == "fiable":
            texto(img, f"{resultado['fc_bpm']:.0f} bpm", (20, 70), 2.2, VERDE, 4)
        else:
            motivo = SIN_TILDES.get(resultado["motivo"], resultado["motivo"])
            texto(img, "No fiable", (20, 50), 1.0, ROJO)
            texto(img, motivo, (20, 95), 1.2, ROJO, 3)

        if resultado is not None:
            barra_snr(img, resultado["snr"], img.shape[0] - 60)
            texto(img, f"mov {resultado['movimiento']:.3f}  brillo {resultado['brillo']:.0f}",
                  (20, img.shape[0] - 20), 0.5, BLANCO, 1)

        cv2.imshow("Espejo inteligente - FC", img)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
