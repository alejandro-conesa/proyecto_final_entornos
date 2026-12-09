"""
Demo con webcam. Uso (desde la raíz del proyecto):

    uv run python -m proyecto_final_entornos.demo        ('q' o Esc para salir)

- Guarda las últimas muestras (≈10 s) en memoria; NO guarda vídeo en disco.
- Recalcula la FC una vez por segundo.
- Fiable: FC en grande (verde). No fiable: causa (rojo). Sin cara: gris.
  Mientras se llena el buffer de 10 s: mensaje inicial y barra de progreso.
- La imagen se muestra en espejo (como un espejo real); la medida se hace
  sobre el fotograma original.
- Los textos van sin tildes porque las fuentes de OpenCV no las dibujan.
"""
import time
from collections import deque
import cv2
import numpy as np
from proyecto_final_entornos.rppg import ROIS, NARIZ, BORDE_IZQ, BORDE_DER, VENTANA_S, crear_face_mesh
from proyecto_final_entornos.fiabilidad import UMBRALES, evaluar_ventana

# colores en BGR
VERDE, ROJO, GRIS, BLANCO, NEGRO = (60, 200, 60), (50, 50, 230), (170, 170, 170), (255, 255, 255), (0, 0, 0)
FUENTE = cv2.FONT_HERSHEY_SIMPLEX
SIN_TILDES = {"Señal débil": "Senal debil"}
VENTANA = "Espejo inteligente - FC"
SIN_CARA_S = 2.0          # sin cara durante más de esto -> se vacía el buffer y se empieza de nuevo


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


# ------------------------------------------------------------------ dibujo
def texto(img, s, pos, escala, color, grosor=2):
    """Texto con contorno negro para que se lea sobre cualquier fondo.
    El grosor se da para una imagen de 640 px de ancho y crece con la resolución."""
    grosor = max(1, round(grosor * img.shape[1] / 640))
    cv2.putText(img, s, pos, FUENTE, escala, NEGRO, grosor + 3, cv2.LINE_AA)
    cv2.putText(img, s, pos, FUENTE, escala, color, grosor, cv2.LINE_AA)


def franja(img, y0, y1, opacidad=0.55):
    """Oscurece una franja horizontal para que el texto destaque."""
    img[y0:y1] = (img[y0:y1] * (1 - opacidad)).astype(np.uint8)


def barra(img, x0, y, ancho, alto, fraccion, color):
    cv2.rectangle(img, (x0, y), (x0 + ancho, y + alto), GRIS, 1)
    cv2.rectangle(img, (x0, y), (x0 + int(ancho * np.clip(fraccion, 0, 1)), y + alto), color, -1)


def barra_snr(img, snr, x0, y, s):
    min_db, max_db = -10.0, 10.0          # el umbral calibrado es negativo
    escala = lambda v: (v - min_db) / (max_db - min_db)
    ancho, alto = int(220 * s), int(16 * s)
    barra(img, x0, y, ancho, alto, escala(snr), VERDE if snr >= UMBRALES["snr_min"] else ROJO)
    xu = x0 + int(ancho * np.clip(escala(UMBRALES["snr_min"]), 0, 1))
    cv2.line(img, (xu, y - 4), (xu, y + alto + 4), BLANCO, 2)      # marca del umbral
    texto(img, f"Calidad (SNR {snr:.1f} dB)", (x0 + ancho + int(10 * s), y + alto - 2), 0.5 * s, BLANCO, 1)


def dibujar(img, estado, resultado=None, progreso=0.0):
    """
    Dibuja la interfaz sobre img (ya en espejo). estado: 'sin_cara', 'midiendo' o 'resultado'.
    progreso: fracción del buffer de 10 s ya llena (solo para 'midiendo').
    """
    h, w = img.shape[:2]
    s = w / 640                                    # escala de textos según la resolución
    x = int(20 * s)
    franja(img, 0, int(120 * s))
    franja(img, h - int(75 * s), h)

    if estado == "sin_cara":
        texto(img, "No se detecta cara", (x, int(50 * s)), 1.1 * s, GRIS, 2)
        texto(img, "Colocate frente a la camara", (x, int(95 * s)), 0.7 * s, GRIS, 2)
    elif estado == "midiendo":
        texto(img, "Mira de frente y quedate quieto", (x, int(45 * s)), 0.85 * s, BLANCO, 2)
        texto(img, f"unos segundos...  {max(0, VENTANA_S * (1 - progreso)):.0f} s",
              (x, int(80 * s)), 0.7 * s, BLANCO, 2)
        barra(img, x, int(95 * s), w - 2 * x, int(10 * s), progreso, BLANCO)
    elif resultado["estado"] == "fiable":
        texto(img, f"{resultado['fc_bpm']:.0f} bpm", (x, int(95 * s)), 2.6 * s, VERDE, 5)
        texto(img, "Medicion fiable", (w - int(230 * s), int(45 * s)), 0.7 * s, VERDE, 2)
    else:
        motivo = SIN_TILDES.get(resultado["motivo"], resultado["motivo"])
        texto(img, "No fiable", (x, int(45 * s)), 0.9 * s, ROJO, 2)
        texto(img, motivo, (x, int(98 * s)), 1.5 * s, ROJO, 4)

    if estado == "resultado":
        barra_snr(img, resultado["snr"], x, h - int(35 * s), s)
        texto(img, f"mov {resultado['movimiento']:.3f}  brillo {resultado['brillo']:.0f}",
              (x, h - int(50 * s)), 0.45 * s, GRIS, 1)
    texto(img, "q: salir", (w - int(95 * s), h - int(20 * s)), 0.5 * s, GRIS, 1)
    return img


# ------------------------------------------------------------------ bucle
def abrir_camara(indice=0):
    cap = cv2.VideoCapture(indice)
    if not cap.isOpened():
        raise SystemExit("No se puede abrir la webcam. Comprueba que esta conectada, que ninguna "
                         "otra aplicacion la esta usando y que el terminal tiene permiso de camara "
                         "(macOS: Ajustes del Sistema > Privacidad y seguridad > Camara).")
    return cap


def main():
    cap = abrir_camara()
    fm = crear_face_mesh()
    buf = deque()                      # (t, rgb, nariz, ancho, brillo)
    ultimo_calculo, resultado, fallos = 0.0, None, 0
    cv2.namedWindow(VENTANA, cv2.WINDOW_NORMAL)

    try:
        while True:
            ok, img = cap.read()
            if not ok:                 # algunas webcams fallan en los primeros fotogramas
                fallos += 1
                if fallos > 50:
                    raise SystemExit("La webcam ha dejado de enviar imagen.")
                time.sleep(0.02)
                continue
            fallos = 0
            ahora = time.time()
            m = medir_fotograma(img, fm)
            if m is not None:
                buf.append((ahora, *m))
            while buf and ahora - buf[0][0] > VENTANA_S + 1:
                buf.popleft()

            cara_reciente = bool(buf) and ahora - buf[-1][0] < SIN_CARA_S
            if not cara_reciente:      # sin cara: se empieza de cero para no medir con huecos
                buf.clear()
                resultado = None
            llena = bool(buf) and buf[-1][0] - buf[0][0] >= VENTANA_S - 0.5

            if cara_reciente and llena and ahora - ultimo_calculo >= 1.0:
                ts, rgb, nar, anc, bri = (np.array([b[i] for b in buf]) for i in range(5))
                resultado = evaluar_ventana(ts, rgb, nar, anc, bri)
                ultimo_calculo = ahora

            vista = cv2.flip(img, 1)
            if not cara_reciente:
                dibujar(vista, "sin_cara")
            elif resultado is None:
                dibujar(vista, "midiendo", progreso=(buf[-1][0] - buf[0][0]) / VENTANA_S)
            else:
                dibujar(vista, "resultado", resultado)

            cv2.imshow(VENTANA, vista)
            tecla = cv2.waitKey(1) & 0xFF
            if tecla in (ord("q"), 27):
                break
            if cv2.getWindowProperty(VENTANA, cv2.WND_PROP_VISIBLE) < 1:   # cerrada con la X
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
