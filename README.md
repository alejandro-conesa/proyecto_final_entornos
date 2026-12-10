# Estimación de la frecuencia cardíaca mediante vídeo facial

Estima la frecuencia cardíaca (FC) a partir del vídeo de una cara (rPPG): frente y mejillas
con MediaPipe Face Mesh → CHROM → espectro de Welch en ventanas de 10 s, una FC por segundo.
Tres «puertas» (calidad de señal, movimiento y brillo) deciden si el resultado es fiable; si no
lo es, no se da número y se indica el motivo.

## Instalación

Requiere [uv](https://docs.astral.sh/uv/). El proyecto usa Python 3.12 porque `mediapipe==0.10.21`
(la última versión con Face Mesh) no existe para versiones más nuevas; uv lo descarga solo.

```bash
uv sync
```

## Demo con webcam

```bash
uv run python -m proyecto_final_entornos.demo
```

Mira de frente a la cámara y quédate quieto unos 10 s mientras se llena el buffer. Después:

- **FC en verde**: medición fiable.
- **«No fiable» en rojo** con la causa: *Poca luz*, *Mucho movimiento* o *Señal débil*.
- **Gris**: no se detecta ninguna cara.

`q` o `Esc` para salir. El vídeo se procesa en local y **no se guarda en disco**. En macOS, la
primera vez hay que dar permiso de cámara al terminal (Ajustes del Sistema → Privacidad y
seguridad → Cámara).

Los umbrales de las puertas están en `src/proyecto_final_entornos/fiabilidad.py` (`UMBRALES`).

## Evaluación sobre UBFC-rPPG

Los datos no están en el repositorio. Colocad las dos carpetas de UBFC-rPPG en `data/`:

```
data/DATASET_1/<sujeto>/vid.avi + gtdump.xmp
data/DATASET_2/<sujeto>/vid.avi + ground_truth.txt
```

Los comandos siguientes se ejecutan desde `src/`:

```bash
cd src

# Un sujeto: MAE y % de ventanas a ±5 bpm frente al oxímetro
uv run python -m proyecto_final_entornos.evaluar_clip ../data/DATASET_1/5-gt
uv run python -m proyecto_final_entornos.evaluar_clip ../data/DATASET_1/5-gt --factor 0.3   # más oscuro

# Experimentos (guardan una tabla por clip en results/ventanas/)
uv run python -m proyecto_final_entornos.experimento movimiento  --dataset ../data/DATASET_2 --n 8
uv run python -m proyecto_final_entornos.experimento iluminacion --dataset ../data/DATASET_1 --n 4

# Tablas, curva cobertura-error y umbrales calibrados (results/)
uv run python -m proyecto_final_entornos.analisis

# Figuras y tablas finales de la memoria (results/figuras/)
uv run python -m proyecto_final_entornos.figuras

# Método base (canal verde) frente a CHROM en los mismos clips (results/base/)
uv run python -m proyecto_final_entornos.base_verde
```

## Póster

Desde la raíz del proyecto (reportlab solo se usa aquí, por eso va con `--with`):

```bash
uv run python poster/figuras_poster.py
uv run --with reportlab python poster/poster.py        # A3 -> poster/poster.pdf
uv run --with reportlab python poster/poster.py --a2   # A2 -> poster/poster_A2.pdf
```

## Estructura

| Archivo | Qué hace |
|---|---|
| `rppg.py` | Pipeline: ROIs, CHROM, Welch. `estimar_fc(ruta)` → tabla `tiempo, fc_bpm, snr, movimiento, brillo` |
| `fiabilidad.py` | Umbrales y regla fiable / no fiable |
| `demo.py` | Demo con webcam |
| `referencia.py` | FC de referencia del oxímetro con el mismo estimador |
| `evaluacion.py` | MAE, % a ±5 bpm y cobertura |
| `degradacion.py` | Oscurecimiento con ruido de sensor (y cambio brusco a mitad del clip) |
| `evaluar_clip.py`, `experimento.py`, `analisis.py` | Evaluación de un sujeto, experimentos y análisis |
| `debug_rois.py` | Dibuja las ROIs sobre un fotograma (`results/rois.png`) |

Uso no médico: es un prototipo académico para seguimiento del bienestar, no un dispositivo sanitario.
