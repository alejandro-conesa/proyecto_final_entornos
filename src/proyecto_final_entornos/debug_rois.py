"""Dibuja las ROIs sobre un fotograma para ajustar los índices. Uso:
   python src/debug_rois.py ruta_imagen_o_video [salida.png]"""
import sys, cv2, numpy as np
from proyecto_final_entornos.rppg import ROIS, iterar_fotogramas, crear_face_mesh

img = next(iterar_fotogramas(sys.argv[1]))
h, w = img.shape[:2]
res = crear_face_mesh(estatico=True).process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
if not res.multi_face_landmarks:
    sys.exit("No se detecta cara")
pts = np.array([[p.x * w, p.y * h] for p in res.multi_face_landmarks[0].landmark])
for (nombre, idx), col in zip(ROIS.items(), [(0, 255, 0), (255, 0, 0), (0, 0, 255)]):
    cv2.polylines(img, [pts[idx].astype(np.int32)], True, col, 2)
    for i in idx:
        cv2.putText(img, str(i), tuple(pts[i].astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1)
salida = sys.argv[2] if len(sys.argv) > 2 else "results/rois.png"
cv2.imwrite(salida, img)
print("Guardado en", salida)
