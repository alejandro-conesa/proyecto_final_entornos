# Estimación de la frecuencia cardíaca mediante vídeo facial

Trabajo 1 · Entornos Inteligentes

El sistema estima la frecuencia cardíaca (FC) a partir del vídeo de una cara, sin ningún sensor en
contacto: da una FC por segundo calculada sobre los últimos 10 s. Además, decide si cada medida es
fiable a partir de tres «puertas» (calidad de la señal, movimiento y brillo). Si no lo es, no da
ninguna cifra e indica el motivo. Se ha evaluado sobre el dataset UBFC-rPPG frente a un oxímetro
de dedo, con movimiento de la cabeza y con poca luz simulada, y se acompaña de una demo en tiempo
real con la webcam.

- Código e instrucciones de instalación y uso: `README.md`.
- Vídeo de la demo: <https://drive.google.com/file/d/169tALd2JPQPUXurW4uJshMj3GxZRpqKk/view?usp=sharing>

**Contenido**

1. Método: pipeline y puertas de confianza
2. Datos y evaluación
3. Resultados y discusión
4. Utilidad para el seguimiento del bienestar, límites y ética

Referencias

# 1. Método: pipeline y puertas de confianza

El sistema recibe un vídeo de una cara (un archivo, una carpeta de imágenes o la webcam) y
devuelve una estimación de la frecuencia cardíaca (FC) por segundo, calculada sobre los últimos
10 s. Cada estimación lleva tres medidas de calidad: SNR espectral, movimiento y brillo. Con ellas
se decide si el resultado es fiable. El procesamiento sigue el enfoque clásico de
fotopletismografía remota (rPPG): se extrae el color medio de la piel en cada fotograma, se
obtiene de ahí una señal de pulso y se busca su frecuencia dominante.

## 1.1. Regiones de interés (ROIs)

En cada fotograma, MediaPipe Face Mesh localiza 468 puntos de referencia de la cara (en modo
seguimiento para vídeo). Con ellos se definen tres polígonos de 8 puntos cada uno: **frente**
(puntos 67, 109, 10, 338, 297, 336, 9, 107), **mejilla izquierda** (116, 117, 118, 101, 36, 205,
187, 123) y **mejilla derecha** (345, 346, 347, 330, 266, 425, 411, 352). Los índices se eligieron
a mano: se dibujaron sobre fotogramas reales y se ajustaron hasta que los polígonos quedaban solo
sobre piel, sin tocar ojos, cejas, nariz ni boca (figura 1). Como siguen a los
puntos de la cara, las ROIs se desplazan con la cabeza sin un seguimiento aparte.

Para cada fotograma y ROI se calcula la media de los canales R, G y B de los píxeles del polígono.
Las tres ROIs se promedian con el mismo peso, lo que da una señal RGB con una muestra por
fotograma. Si en un fotograma no se detecta cara, se repite la última muestra válida.

![Figura 1](../results/rois.png)

*Figura 1. ROIs sobre el primer fotograma del sujeto 5-gt de UBFC-rPPG: frente (verde), mejilla izquierda (azul) y derecha (roja), con los índices de los puntos de MediaPipe.*

**Por qué frente y mejillas.** La revisión sistemática de Bondarenko et al. (2025), que analiza
70 estudios, concluye que, aunque lo más habitual es usar la cara completa, la frente y las
mejillas dan una estimación más precisa, y que combinar varias regiones mejora el resultado.
Bobbia et al. (2019) también observan que la señal de pulso extraída de la frente y de los
pómulos tiene un SNR claramente mayor que la de otras zonas, como la barbilla. Con tres regiones
fijas se aprovecha ese resultado sin el coste de segmentaciones más complejas.

## 1.2. Señal de pulso: CHROM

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

## 1.3. De la señal a la frecuencia cardíaca

La FC se estima en ventanas deslizantes de **10 s** (300 fotogramas a 30 fps) con un paso de
**1 s**. En cada ventana se calcula el espectro de potencia de S con el método de Welch
(segmentos del 75 % de la ventana, solapamiento del 75 % y FFT de 8192 puntos para afinar la
resolución en frecuencia). Después se busca el pico máximo en la banda 0,75–4 Hz, y la FC es la
frecuencia de ese pico multiplicada por 60. Para que la comparación sea justa, la FC de
referencia se calcula a partir de la señal del oxímetro con este mismo estimador (sección 2.2).

La ventana de 10 s es un compromiso. Con ventanas más largas el pico es más estable, pero la
estimación tarda más en reaccionar a los cambios de FC y es más probable que la ventana incluya
un movimiento o un cambio de luz.

## 1.4. Puertas de confianza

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
calibraron con los experimentos de la sección 3:

| Puerta | Umbral | Criterio de calibración |
|---|---|---|
| SNR | ≥ −2,25 dB | Umbral más bajo que reduce el MAE de las ventanas aceptadas a menos de la mitad del MAE sin filtrar, manteniendo al menos el 50 % de cobertura |
| Movimiento | ≤ 0,047 | En los datos, el error no aumenta con el movimiento; se usa el máximo observado |
| Brillo | ≥ 80 | Límite superior del tramo de brillo más claro, por debajo de la iluminación normal, en el que el MAE supera 1,5 veces el error de los vídeos sin degradar |

## 1.5. Demo en tiempo real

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

# 2. Datos y evaluación

## 2.1. Dataset: UBFC-rPPG en lugar de PURE

El plan inicial era usar PURE (Stricker et al., 2014). Como no se consiguió acceso a tiempo, se
pasó al plan B previsto: **UBFC-rPPG** (Bobbia et al., 2019). Este dataset se grabó con una webcam
de bajo coste (Logitech C920) a unos 30 fps, con una resolución de 640 × 480 y sin compresión. Cada
vídeo va sincronizado con un oxímetro de dedo (Contec CMS50E), que da la referencia. Está dividido
en dos conjuntos, y cada uno se usó para un experimento:

- **DATASET_2**: es el conjunto principal que describe el artículo. Los sujetos están sentados a
  un metro de la cámara mientras juegan a un juego matemático con límite de tiempo, pensado para
  subirles la FC e imitar una actividad normal delante del ordenador. Tiene movimientos naturales
  de la cabeza y FC altas. **Se usó en el experimento de movimiento: 8 sujetos** (16, 17, 18, 34,
  35, 36, 38 y 39), con clips de unos 68 s y una FC de referencia entre 78 y 131 bpm (media 104,5).
- **DATASET_1**: un conjunto más pequeño de sujetos sentados frente a la cámara, con iluminación
  natural de oficina. **Se usó en el experimento de iluminación: 4 sujetos** (5-gt, 10-gt, 11-gt y
  12-gt), con clips de 43 a 84 s y una FC de referencia entre 68 y 98 bpm (media 81,4).

Este cambio tiene una consecuencia importante. UBFC-rPPG no tiene los 6 escenarios de movimiento
controlados de PURE (quieto, hablando, traslación lenta y rápida, rotación pequeña y media). Por
eso, en lugar de comparar escenarios, el experimento de movimiento **mide el movimiento de cada
ventana** con la misma métrica de la puerta de confianza (sección 1.4) y relaciona el error con
esa medida.

## 2.2. FC de referencia

La referencia se obtiene de la señal PPG del oxímetro, y no de la FC que muestra el propio
dispositivo, para usar **el mismo estimador que el sistema**. La señal se remuestrea a 60 Hz por
interpolación lineal. Después se filtra con el mismo paso banda Butterworth de 0,75–4 Hz y se
calcula su FC en ventanas de 10 s con un paso de 1 s, tomando el pico del espectro de Welch en la
banda de 45–240 bpm. Así, las diferencias se deben a la señal de vídeo y no a dos formas distintas
de calcular la FC. Cada ventana del sistema se empareja con la ventana de referencia que termina
en el mismo instante (tolerancia de 0,5 s).

## 2.3. Métricas

Para un conjunto de ventanas con FC estimada y FC de referencia:

- **MAE** (error absoluto medio, en bpm): media de |FC estimada − FC de referencia|.
- **% a ±5 bpm**: porcentaje de ventanas con un error absoluto ≤ 5 bpm.
- **RMSE** (bpm): raíz del error cuadrático medio. Se da como complemento porque castiga más los
  errores grandes y aislados.
- **Cobertura**: porcentaje de ventanas en las que el sistema da una FC, es decir, que pasan las
  puertas de confianza. MAE y % a ±5 bpm se calculan **solo sobre las ventanas aceptadas**; las
  rechazadas restan cobertura, pero no suman error.

El código de evaluación se probó primero con datos inventados cuyo resultado se conocía de
antemano: MAE, porcentaje a ±5 bpm y cobertura, incluido el caso de ventanas en las que el
sistema se abstiene.

## 2.4. Degradación de la iluminación

Para el experimento de iluminación se oscurecen los clips de DATASET_1 de forma sintética, en
cada fotograma y antes de aplicar el pipeline:

1. Se multiplica la imagen por un factor de brillo (0,6 o 0,3).
2. Se añade ruido gaussiano de desviación típica σ = 4 niveles de gris.
3. Se redondea y se recorta a 8 bits (0–255).

Hacen falta los pasos 2 y 3 porque CHROM normaliza cada canal por su media. Si solo se
multiplicara en coma flotante, el factor se cancelaría y el resultado apenas cambiaría. En una
cámara real, con poca luz el ruido del sensor y la cuantización pesan más en proporción a la
señal, y eso es lo que degrada el pulso. La semilla del ruido es fija para que los resultados se
puedan reproducir.

Las cuatro condiciones son: **original**, **brillo × 0,6**, **brillo × 0,3** y **cambio brusco**
(brillo × 1 en la primera mitad del clip y × 0,3 a partir de la mitad).

En total se evaluaron **1465 ventanas de 10 s**: 469 del experimento de movimiento y 996 del de
iluminación (249 por condición).

# 3. Resultados y discusión

Todas las cifras salen de `results/ventanas/` (una fila por ventana de 10 s) y se regeneran con
`analisis.py` y `figuras.py`. Las tablas completas por sujeto están en
`results/figuras/tabla_sujetos.csv`.

## 3.1. Movimiento

**Pregunta: ¿cuánto empeora el error cuando la cabeza se mueve?**

Sin puertas, el sistema obtiene en DATASET_2 un **MAE de 0,66 bpm y un 99,1 % de ventanas a
±5 bpm** (469 ventanas, 8 sujetos). Todos los sujetos quedan por debajo de 1 bpm de MAE (de 0,40 a
0,99). Para ver el efecto del movimiento, las ventanas se dividieron en tres grupos del mismo
tamaño (terciles) según su nivel de movimiento:

| Grupo (DATASET_2) | Movimiento | Ventanas | MAE (bpm) | % a ±5 bpm |
|---|---|---|---|---|
| Poco movimiento | 0,004–0,012 | 157 | 0,78 | 97,5 % |
| Movimiento medio | 0,012–0,016 | 156 | 0,58 | 100 % |
| Mucho movimiento | 0,016–0,047 | 156 | 0,62 | 100 % |

**Dentro del rango de movimiento de DATASET_2, el error no aumenta con el movimiento.** El tercil
con más movimiento tiene incluso menos error que el de menos (0,62 frente a 0,78 bpm), y la
correlación de Spearman entre movimiento y error es prácticamente nula (−0,01). Los movimientos
de este conjunto (gestos al jugar sentado, como mucho un 4,7 % del ancho de la cara) son pequeños,
y las ROIs, que siguen a los puntos de la cara, los compensan bien.

La figura 2 muestra lo que pasa por encima de ese rango. Con los vídeos originales de los dos
conjuntos, las ventanas con un movimiento mayor que el umbral (0,047) son pocas (9), pero incluyen
los peores errores de todo el estudio. En el sujeto 12-gt de DATASET_1, un episodio de movimiento
entre los segundos 29 y 34 produce errores de **30 a 35 bpm** en seis ventanas seguidas. La
puerta de movimiento rechaza las cinco primeras, y la de SNR la sexta, cuyo movimiento queda justo
por debajo del umbral (0,0468) pero cuyo SNR es muy bajo (−4,1 dB). Las **26 ventanas que el sistema
rechaza por movimiento** en el conjunto de los experimentos tienen un MAE de **20,2 bpm**. Esto
encaja con lo esperado en rPPG: con movimientos pequeños el sistema es robusto, pero cuando la
cabeza se mueve de verdad la estimación deja de servir.

![Figura 2](../results/figuras/fig_movimiento.png)

*Figura 2. Error absoluto de cada ventana de 10 s frente a su movimiento (vídeos originales de
DATASET_1 y DATASET_2). La línea discontinua es el umbral de la puerta de movimiento (0,047) y la
punteada, el error de 5 bpm.*

Como UBFC-rPPG no tiene escenarios de movimiento intenso ni de rotación controlados, **no se puede
decir a partir de qué tipo de movimiento falla el sistema**. Solo se puede afirmar que con el
movimiento natural de alguien sentado frente a una pantalla funciona bien, y que los episodios de
movimiento mayor que aparecen en los datos producen errores grandes que la puerta detecta. Por eso
el umbral de movimiento es conservador: es el mayor movimiento que se observó sin que el error
aumentara.

## 3.2. Iluminación

**Pregunta: ¿a partir de qué brillo deja de ser fiable?**

| Condición (DATASET_1, 4 sujetos) | Brillo medio en ROIs | MAE (bpm) | % a ±5 bpm |
|---|---|---|---|
| Original | 166 | 1,39 | 97,2 % |
| Brillo × 0,6 | 100 | 1,67 | 96,4 % |
| Brillo × 0,3 | 50 | 4,67 | 88,0 % |
| Cambio brusco × 1 → × 0,3 | 109 | 2,28 | 94,4 % |

Bajar la luz al 60 % casi no afecta: el MAE pasa de 1,39 a 1,67 bpm. Con el 30 %, el **MAE se
multiplica por 3,4** (4,67 bpm) y el porcentaje a ±5 bpm baja al 88 %. Además, el efecto depende
mucho del sujeto: con brillo × 0,3, el sujeto 10-gt sigue en 0,92 bpm, pero 5-gt sube a 6,53 bpm
(frente a 0,39 en el original). En el cambio brusco, el error aumenta sobre todo en la mitad
oscura del clip (5-gt pasa de 0,47 a 5,72 bpm). El aumento del error en 12-gt, en cambio, se debe
al episodio de movimiento descrito antes y no a la luz.

Al agrupar todas las ventanas por tramos de brillo (figura 3b) aparece el punto de ruptura. Por
encima de 80 niveles de gris, el MAE se mantiene entre 0,7 y 1,5 bpm. Entre 40 y 80 sube a unos
2,4 bpm, y por debajo de 40, a 7,7 bpm. **El sistema deja de ser fiable por debajo de un brillo de
unos 80 (sobre 255) en la piel**, y ese es el umbral de la puerta de luz. El tramo 200–220 también
tiene un error alto (4,9 bpm), pero procede de un solo clip (12-gt, la persona con más luz en la
cara) y de su episodio de movimiento, así que no indica un problema de exceso de luz.

![Figura 3](../results/figuras/fig_iluminacion.png)

*Figura 3. a) MAE por condición de luz en DATASET_1, con el % de ventanas a ±5 bpm entre
paréntesis. b) MAE por tramos de brillo de 20 niveles (con todas las ventanas de los dos
experimentos y solo los tramos con al menos 10 ventanas). La línea discontinua es el umbral de la
puerta de brillo (80).*

Una limitación importante es que la poca luz se ha **simulado**. El ruido añadido (σ = 4) es una
aproximación al ruido del sensor y no reproduce otros efectos de grabar con poca luz de verdad,
como los ajustes automáticos de exposición y ganancia de la webcam, la compresión o el parpadeo de
algunas lámparas.

## 3.3. Abstención: cobertura frente a error

**Pregunta: ¿sirve de algo que el sistema diga cuándo no es fiable?**

La figura 4 muestra qué pasa al exigir un SNR cada vez mayor con las 1465 ventanas de los dos
experimentos. Si se aceptan todas, el MAE es de 1,91 bpm. Si solo se acepta el 80 % con mejor SNR,
baja a 0,78 bpm; con el 60 %, a 0,56 bpm, y con el 20 %, a 0,44 bpm. **Cuanta más calidad se exige,
menos resultados se dan, pero con menos error.** La mayor parte de la mejora se consigue
descartando el 20 % de ventanas con peor SNR.

![Figura 4](../results/figuras/fig_cobertura_error.png)

*Figura 4. Cobertura frente a MAE de las ventanas aceptadas. Círculos: puerta de SNR sola, con
umbrales en los percentiles 0, 20, 40, 60 y 80 del SNR. Rombo: umbral de SNR elegido (−2,25 dB).
Cuadrado: las tres puertas juntas, con los umbrales de la demo.*

Con las tres puertas y los umbrales calibrados (SNR ≥ −2,25 dB, movimiento ≤ 0,047 y
brillo ≥ 80):

| Grupo | Ventanas | MAE sin puertas | Cobertura | MAE con puertas | % a ±5 bpm con puertas |
|---|---|---|---|---|---|
| Movimiento (DATASET_2) | 469 | 0,66 | 98,5 % | 0,64 | 99,6 % |
| Iluminación: original | 249 | 1,39 | 91,6 % | 0,55 | 100 % |
| Iluminación: brillo × 0,6 | 249 | 1,67 | 67,9 % | 0,71 | 100 % |
| Iluminación: brillo × 0,3 | 249 | 4,67 | 0 % | — | — |
| Iluminación: cambio brusco | 249 | 2,28 | 46,6 % | 0,63 | 100 % |
| **Todas** | **1465** | **1,91** | **66,6 %** | **0,63** | **99,8 %** |

Las puertas **reducen el MAE a un tercio (de 1,91 a 0,63 bpm) y dan una FC en dos de cada tres
ventanas**. Cuando dan un número, casi siempre está a menos de 5 bpm de la referencia. De las 490
ventanas rechazadas, 428 lo son por poca luz, 26 por movimiento y 36 por señal débil. Las
rechazadas por movimiento y por señal débil tienen un MAE de 20,2 y 4,9 bpm, así que se descartan
con razón. En los vídeos con buena luz, el sistema casi no se abstiene (98,5 % de cobertura en
DATASET_2) y su precisión apenas cambia, que es lo deseable. En el cambio brusco, se abstiene más o
menos en la mitad oscura del clip.

La puerta de luz es **conservadora**. Con brillo × 0,3 rechaza todas las ventanas, aunque algunos
sujetos todavía se medían bien (10-gt: 0,92 bpm), y las 428 ventanas que rechaza por poca luz
tienen un MAE de solo 3,5 bpm. Es preferible que el sistema se abstenga de más a que dé cifras
erróneas con seguridad. Aun así, un umbral algo más bajo (unos 60) recuperaría cobertura con poca
luz a cambio de algo más de error.

**Limitación de la calibración.** Los umbrales se eligieron y se evaluaron con las mismas ventanas,
así que estas cifras son optimistas. Una evaluación más rigurosa separaría sujetos para calibrar y
sujetos para evaluar (validación cruzada por sujeto), lo que con 12 sujetos dejaría muy pocos en
cada parte.

## 3.4. Limitaciones del estudio

- **Pocos sujetos**: 8 en movimiento y 4 en iluminación, con poca variedad de tono de piel. Algunos
  resultados dependen de un solo clip (el episodio de movimiento y el tramo de brillo alto vienen
  de 12-gt).
- **Movimiento no controlado**: UBFC-rPPG no tiene los escenarios de PURE, así que no se ha medido
  el efecto de hablar, de trasladarse ni de rotar la cabeza.
- **Iluminación sintética**: el oscurecimiento con ruido aproxima, pero no reproduce, una
  grabación real con poca luz.
- **Umbrales calibrados y evaluados con los mismos datos**, sin un conjunto de prueba aparte.
- **Referencia**: el oxímetro de dedo también tiene error, y se ha tomado como verdad.

# 4. Utilidad para el seguimiento del bienestar, límites y ética

**Para qué sirve.** Con buena luz y la cabeza quieta, y aplicando las puertas, el sistema mide la FC en reposo con un
error medio de unos 0,6 bpm frente a un oxímetro. Además, sabe abstenerse: cuando da un número, en el
99,8 % de los casos está a menos de 5 bpm de la referencia. Eso lo hace útil para un **espejo o una
pantalla inteligente** que, sin ningún sensor en contacto, registre cada día la FC en reposo
mientras la persona está delante (por ejemplo, al empezar a trabajar). El valor está en la
**tendencia a lo largo de días o semanas** (un aumento sostenido de la FC en reposo puede reflejar
cansancio, estrés o falta de sueño) más que en una medida aislada.

**Para qué no sirve.** No sirve con movimiento intenso (hacer ejercicio, caminar, hablar
gesticulando) ni con poca luz. En esos casos el sistema se abstiene en lugar de equivocarse, pero
entonces no da ninguna medida. Tampoco sirve **para ningún uso médico**: no es un dispositivo
sanitario, no está validado clínicamente y se ha probado con pocos sujetos y con luz degradada de
forma sintética. No debe usarse para diagnosticar ni para vigilar a pacientes, ni para tomar
decisiones sobre la salud de nadie.

**Privacidad.** Todo el procesamiento es local y la demo no guarda vídeo: de cada fotograma solo
conserva en memoria el color medio de la piel y la posición de la cara durante los últimos 10 s.
Aun así, la FC es un dato de salud y una cámara siempre encendida resulta intrusiva. Un despliegue
real tendría que pedir consentimiento explícito, indicar claramente cuándo está midiendo y dejar
que el usuario controle y borre su historial.

**Trabajo futuro.** Comparar CHROM con POS. Ponderar las ROIs según su calidad de señal en lugar de
promediarlas por igual. Evaluar con más sujetos y más variedad de tonos de piel, con movimiento
controlado (PURE) y con poca luz real en lugar de simulada. Calibrar los umbrales con sujetos
distintos de los de evaluación.

# Referencias

- Bobbia, S., Macwan, R., Benezeth, Y., Mansouri, A. y Dubois, J. (2019). Unsupervised skin tissue
  segmentation for remote photoplethysmography. *Pattern Recognition Letters*, 124, 82–90.
- Bondarenko, M., Menon, C. y Elgendi, M. (2025). The role of face regions in remote
  photoplethysmography for contactless heart rate monitoring. *npj Digital Medicine*.
  https://doi.org/10.1038/s41746-025-01814-9
- de Haan, G. y Jeanne, V. (2013). Robust pulse rate from chrominance-based rPPG. *IEEE
  Transactions on Biomedical Engineering*, 60(10), 2878–2886.
- Stricker, R., Müller, S. y Gross, H.-M. (2014). Non-contact video-based pulse rate measurement
  on a mobile service robot. *Proc. 23rd IEEE International Symposium on Robot and Human
  Interactive Communication (RO-MAN)*, 1056–1062.
