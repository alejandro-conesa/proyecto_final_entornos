# 3. Método: pipeline y puertas de confianza

El sistema recibe un vídeo de una cara (un archivo, una carpeta de imágenes o la webcam) y
devuelve una estimación de la frecuencia cardíaca (FC) por segundo, calculada sobre los últimos
10 s. Cada estimación lleva tres medidas de calidad: SNR espectral, movimiento y brillo. Con ellas
se decide si el resultado es fiable. El procesamiento sigue el enfoque clásico de
fotopletismografía remota (rPPG): se extrae el color medio de la piel en cada fotograma, se
obtiene de ahí una señal de pulso y se busca su frecuencia dominante.

## 3.1. Regiones de interés (ROIs)

En cada fotograma, MediaPipe Face Mesh localiza 468 puntos de referencia de la cara (en modo
seguimiento para vídeo). Con ellos se definen tres polígonos de 8 puntos cada uno: **frente**
(puntos 67, 109, 10, 338, 297, 336, 9, 107), **mejilla izquierda** (116, 117, 118, 101, 36, 205,
187, 123) y **mejilla derecha** (345, 346, 347, 330, 266, 425, 411, 352). Los índices se eligieron
a mano: se dibujaron sobre fotogramas reales y se ajustaron hasta que los polígonos quedaban solo
sobre piel, sin tocar ojos, cejas, nariz ni boca (figura X, `results/rois.png`). Como siguen a los
puntos de la cara, las ROIs se desplazan con la cabeza sin un seguimiento aparte.

Para cada fotograma y ROI se calcula la media de los canales R, G y B de los píxeles del polígono.
Las tres ROIs se promedian con el mismo peso, lo que da una señal RGB con una muestra por
fotograma. Si en un fotograma no se detecta cara, se repite la última muestra válida.

**Por qué frente y mejillas.** La revisión sistemática de Bondarenko et al. (2025), que analiza
70 estudios, concluye que, aunque lo más habitual es usar la cara completa, la frente y las
mejillas dan una estimación más precisa, y que combinar varias regiones mejora el resultado.
Bobbia et al. (2019) también observan que la señal de pulso extraída de la frente y de los
pómulos tiene un SNR claramente mayor que la de otras zonas, como la barbilla. Con tres regiones
fijas se aprovecha ese resultado sin el coste de segmentaciones más complejas.

## 3.2. Señal de pulso: CHROM

La señal RGB se convierte en una señal de pulso con el método de crominancia CHROM (de Haan y
Jeanne, 2013), aplicado de forma independiente a cada ventana de 10 s:

1. Cada canal se normaliza dividiéndolo por su media en la ventana. Así se elimina el nivel
   absoluto de luz y queda solo la variación relativa.
2. Se calculan las dos señales de crominancia `X = 3R − 2G` e `Y = 1,5R + G − 1,5B`.
3. X e Y se filtran con un paso banda Butterworth de orden 3 entre 0,75 y 4 Hz (45–240 bpm),
   aplicado hacia delante y hacia atrás (`filtfilt`) para no desfasar la señal.
4. La señal de pulso es `S = X − α·Y`, con `α = σ(X)/σ(Y)`.

CHROM combina los canales para cancelar las variaciones de color que se deben a la iluminación y
a la reflexión especular, y conservar las que produce el volumen de sangre. Es un método sin
entrenamiento, rápido y lo bastante robusto para una demo en tiempo real.

## 3.3. De la señal a la frecuencia cardíaca

La FC se estima en ventanas deslizantes de **10 s** (300 fotogramas a 30 fps) con un paso de
**1 s**. En cada ventana se calcula el espectro de potencia de S con el método de Welch
(segmentos del 75 % de la ventana, solapamiento del 75 % y FFT de 8192 puntos para afinar la
resolución en frecuencia). Después se busca el pico máximo en la banda 0,75–4 Hz, y la FC es la
frecuencia de ese pico multiplicada por 60. Para que la comparación sea justa, la FC de
referencia se calcula a partir de la señal del oxímetro con este mismo estimador (sección 4).

La ventana de 10 s es un compromiso. Con ventanas más largas el pico es más estable, pero la
estimación tarda más en reaccionar a los cambios de FC y es más probable que la ventana incluya
un movimiento o un cambio de luz.

## 3.4. Puertas de confianza

Para cada ventana se calculan tres medidas de calidad:

- **SNR espectral** (Bobbia et al., 2019, ecuaciones 3 y 4): cociente, en dB, entre la potencia
  de dos bandas de ±0,1 Hz centradas en el pico f₀ y en su segundo armónico 2f₀, y la potencia del
  resto de la banda 0,75–4 Hz. Un pulso limpio concentra la energía en f₀ y 2f₀ y da un SNR alto.
  El ruido reparte la energía y lo baja. La anchura se basa en la que usan Bobbia et al. para su
  métrica de SNR medio (0,1 Hz).
- **Movimiento**: desviación típica (combinada en x e y) de la posición de la punta de la nariz
  durante la ventana, dividida por el ancho medio de la cara (distancia entre los puntos 234 y
  454). Al dividir por el ancho no influye la distancia a la cámara.
- **Brillo**: nivel de gris medio (0,299R + 0,587G + 0,114B, escala 0–255) dentro de las ROIs.

La regla de decisión se aplica en este orden: si el brillo está por debajo de su umbral, el
resultado es **no fiable, «Poca luz»**. Si no, y el movimiento supera el suyo, es **no fiable,
«Mucho movimiento»**. Si no, y el SNR está por debajo del suyo, es **no fiable, «Señal débil»**.
En cualquier otro caso es **fiable**. Se comprueban primero la luz y el movimiento porque suelen
ser la causa de un SNR bajo, y así el motivo que se muestra es más útil para el usuario. Cuando
el resultado no es fiable, el sistema se abstiene: no muestra ninguna cifra.

Los tres umbrales se guardan en un único diccionario (`UMBRALES`, en `fiabilidad.py`) y se
calibraron con los experimentos de la sección 5:

| Puerta | Umbral | Criterio de calibración |
|---|---|---|
| SNR | ≥ −2,25 dB | Umbral más bajo que reduce el MAE de las ventanas aceptadas a menos de la mitad del MAE sin filtrar, manteniendo al menos el 50 % de cobertura |
| Movimiento | ≤ 0,047 | En los datos, el error no aumenta con el movimiento; se usa el máximo observado |
| Brillo | ≥ 80 | Límite superior del tramo de brillo más claro, por debajo de la iluminación normal, en el que el MAE supera 1,5 veces el error de los vídeos sin degradar |

## 3.5. Demo en tiempo real

La demo usa el mismo pipeline sobre la webcam (`cv2.VideoCapture(0)`). Por cada fotograma guarda
en memoria la marca de tiempo, el RGB medio de las ROIs, la posición de la nariz, el ancho de la
cara y el brillo, y conserva solo los últimos ~10 s. Como la webcam no entrega los fotogramas a
un ritmo constante, la señal RGB se remuestrea a 30 Hz por interpolación lineal antes de aplicar
CHROM. Una vez por segundo se recalculan la FC y las puertas. La pantalla muestra la FC en grande
y en verde si es fiable, «No fiable» y la causa en rojo si no lo es, y una barra con el SNR y la
marca del umbral. Mientras se llena el buffer de 10 s aparece el mensaje «Mira de frente y quédate
quieto unos segundos» con una barra de progreso. Si se pierde la cara durante más de 2 s, el
buffer se vacía y la medida empieza de cero, para no calcular sobre una señal con huecos.

Todo el procesamiento es local y la demo no guarda vídeo en disco: solo conserva en memoria los
valores medios de los últimos segundos.

## Referencias

- Bobbia, S., Macwan, R., Benezeth, Y., Mansouri, A. y Dubois, J. (2019). Unsupervised skin tissue
  segmentation for remote photoplethysmography. *Pattern Recognition Letters*, 124, 82–90.
- Bondarenko, M., Menon, C. y Elgendi, M. (2025). The role of face regions in remote
  photoplethysmography for contactless heart rate monitoring. *npj Digital Medicine*.
  https://doi.org/10.1038/s41746-025-01814-9
- de Haan, G. y Jeanne, V. (2013). Robust pulse rate from chrominance-based rPPG. *IEEE
  Transactions on Biomedical Engineering*, 60(10), 2878–2886.
