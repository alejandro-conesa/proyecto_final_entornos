'''
Genera el póster del proyecto (PDF vectorial, A3 vertical; escala sin pérdidas a A2).

Uso (desde la raíz del proyecto):
  uv run --with reportlab python poster/poster.py            # A3 -> poster/poster.pdf
  uv run --with reportlab python poster/poster.py --a2       # A2 -> poster/poster_A2.pdf

Lee las cifras de results/ (no hay números escritos a mano salvo los de los textos).
'''
import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_CENTER
from reportlab.lib.pagesizes import A3, A2
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Frame, Paragraph, Spacer, Table, TableStyle, Image, Flowable, KeepTogether

RAIZ = Path(__file__).resolve().parent.parent
FUENTES = Path('/System/Library/Fonts/Supplemental')
pdfmetrics.registerFont(TTFont('Arial', str(FUENTES / 'Arial.ttf')))
pdfmetrics.registerFont(TTFont('Arial-Bold', str(FUENTES / 'Arial Bold.ttf')))
pdfmetrics.registerFont(TTFont('Arial-Italic', str(FUENTES / 'Arial Italic.ttf')))
pdfmetrics.registerFontFamily('Arial', normal='Arial', bold='Arial-Bold', italic='Arial-Italic')

TINTA, TINTA2 = colors.HexColor('#191919'), colors.HexColor('#555555')
AZUL, AZUL_OSC, AZUL_CLARO = colors.HexColor('#257de0'), colors.HexColor('#0e3d7e'), colors.HexColor('#e8f1fc')
NARANJA, VERDE, ROJO = colors.HexColor('#f47230'), colors.HexColor('#0a8a1e'), colors.HexColor('#d03a3b')
LINEA = colors.HexColor('#c2c2c2')

TITULO = 'Frecuencia cardíaca sin contacto en un espejo inteligente'
SUBTITULO = 'Estimación por vídeo facial (rPPG) que sabe cuándo no fiarse de sí misma'
INTEGRANTES = 'Alejandro Conesa · Irene Robles'
CURSO = 'Entornos Inteligentes (AAL) · 4.º curso · Grupo de prácticas 1 · Trabajo 1 (A. Servicios para un espejo inteligente)'


# ------------------------------------------------------------------ cifras
def coma(x, d=1):
    return f'{x:.{d}f}'.replace('.', ',')


def cifras():
    v = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(RAIZ / 'results/ventanas/*.csv')))], ignore_index=True)
    b = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(RAIZ / 'results/base/*.csv')))], ignore_index=True)
    puertas = pd.read_csv(RAIZ / 'results/figuras/tabla_puertas.csv')
    b['e_v'] = (b.fc_verde - b.fc_ref).abs()
    b['e_c'] = (b.fc_chrom - b.fc_ref).abs()
    if len(b) != len(v):
        print(f'AVISO: results/base tiene {len(b)} de {len(v)} ventanas: ejecuta base_verde.py')
    grupos = [('Movimiento', (b.dataset == 'DATASET_2'), 'Movimiento (DATASET_2)'),
              ('Luz original', (b.dataset == 'DATASET_1') & (b.condicion == 'original'), 'Iluminación: Original'),
              ('Brillo ×0,6', b.condicion == 'oscuro_0.6', 'Iluminación: Brillo x0,6'),
              ('Brillo ×0,3', b.condicion == 'oscuro_0.3', 'Iluminación: Brillo x0,3'),
              ('Cambio brusco', b.condicion == 'brusco_1.0_a_0.3', 'Iluminación: Cambio brusco x1 a x0,3'),
              ('Todas', np.ones(len(b), bool), 'Todas las ventanas')]
    filas = []
    for nombre, m, clave in grupos:
        g, p = b[m], puertas[puertas.grupo == clave].iloc[0]
        filas.append((nombre, len(g), g.e_v.mean(), g.e_c.mean(), 100 * (g.e_v <= 5).mean(), 100 * (g.e_c <= 5).mean(),
                      p['cobertura_%'], p['MAE_con_puertas']))
    tot = puertas[puertas.grupo == 'Todas las ventanas'].iloc[0]
    return {'tabla': filas, 'total': tot, 'n': len(v),
            'n_sujetos': v[['dataset', 'sujeto']].drop_duplicates().shape[0]}


# ------------------------------------------------------------------ estilos
def estilos(k):
    '''k: factor de escala (1 = A3).'''
    s = lambda **kw: ParagraphStyle('x', **{'fontName': 'Arial', 'textColor': TINTA, **kw})
    return {
        'cuerpo': s(fontSize=9.8 * k, leading=12.8 * k, spaceAfter=3.5 * k),
        'lista': s(fontSize=9.8 * k, leading=12.8 * k, leftIndent=9 * k, bulletIndent=1 * k, spaceAfter=2 * k),
        'pie': s(fontSize=8.2 * k, leading=10.2 * k, textColor=TINTA2, spaceAfter=5 * k),
        'h2': s(fontName='Arial-Bold', fontSize=15 * k, leading=18 * k, textColor=AZUL_OSC, spaceBefore=7 * k, spaceAfter=4 * k),
        'h3': s(fontName='Arial-Bold', fontSize=10.5 * k, leading=13 * k, textColor=AZUL, spaceBefore=4 * k, spaceAfter=2 * k),
        'celda': s(fontSize=8 * k, leading=9.6 * k),
        'celda_b': s(fontName='Arial-Bold', fontSize=7.4 * k, leading=9 * k),
        'ref': s(fontSize=7.4 * k, leading=9 * k, leftIndent=7 * k, firstLineIndent=-7 * k, spaceAfter=1.5 * k),
        'cifra': s(fontName='Arial-Bold', fontSize=20 * k, leading=22 * k, textColor=AZUL_OSC, alignment=TA_CENTER),
        'cifra_t': s(fontSize=7 * k, leading=8.5 * k, textColor=TINTA2, alignment=TA_CENTER),
    }


# ------------------------------------------------------------- diagrama
class Pipeline(Flowable):
    '''Esquema del proceso: dos filas de cajas y la decisión de las puertas.'''

    def __init__(self, ancho, k):
        super().__init__()
        self.width, self.k = ancho, k
        self.height = 118 * k            # 2 filas de cajas (38) + separación (12) + salidas (30)

    def caja(self, c, x, y, w, h, titulo, texto, fondo=AZUL_CLARO, borde=AZUL, color_t=AZUL_OSC):
        k = self.k
        c.setFillColor(fondo); c.setStrokeColor(borde); c.setLineWidth(0.8 * k)
        c.roundRect(x, y, w, h, 3 * k, stroke=1, fill=1)
        c.setFillColor(color_t); c.setFont('Arial-Bold', 7.6 * k)
        c.drawCentredString(x + w / 2, y + h - 10 * k, titulo)
        c.setFillColor(TINTA); c.setFont('Arial', 6.6 * k)
        for i, linea in enumerate(texto.split('\n')):
            c.drawCentredString(x + w / 2, y + h - 19.5 * k - i * 8 * k, linea)

    def flecha(self, c, x0, y0, x1, y1):
        k = self.k
        c.setStrokeColor(TINTA2); c.setFillColor(TINTA2); c.setLineWidth(1 * k)
        c.line(x0, y0, x1, y1)
        ang = np.arctan2(y1 - y0, x1 - x0); L = 4 * k
        p = c.beginPath(); p.moveTo(x1, y1)
        p.lineTo(x1 - L * np.cos(ang - 0.45), y1 - L * np.sin(ang - 0.45))
        p.lineTo(x1 - L * np.cos(ang + 0.45), y1 - L * np.sin(ang + 0.45)); p.close()
        c.drawPath(p, stroke=0, fill=1)

    def draw(self):
        c, k, W = self.canv, self.k, self.width
        gap = 7 * k
        w = (W - 2 * gap) / 3
        h = 38 * k
        y1 = self.height - h
        fila1 = [('1 · Cámara', 'webcam ~30 fps\n640×480'),
                 ('2 · ROIs', 'MediaPipe Face Mesh\nfrente + 2 mejillas'),
                 ('3 · Señal RGB', 'media de R, G, B\nen las ROIs')]
        fila2 = [('4 · CHROM', 'X = 3R − 2G\nY = 1,5R + G − 1,5B'),
                 ('5 · Welch', 'ventana 10 s, paso 1 s\npico en 45–240 bpm'),
                 ('6 · Puertas', 'SNR · movimiento\n· brillo')]
        for i, (t, x) in enumerate(fila1):
            self.caja(c, i * (w + gap), y1, w, h, t, x)
            if i < 2:
                self.flecha(c, i * (w + gap) + w + 1 * k, y1 + h / 2, (i + 1) * (w + gap) - 1 * k, y1 + h / 2)
        y2 = y1 - h - 12 * k
        self.flecha(c, 2 * (w + gap) + w / 2, y1 - 1 * k, 0 + w / 2 + 6 * k, y2 + h + 1 * k)
        for i, (t, x) in enumerate(fila2):
            self.caja(c, i * (w + gap), y2, w, h, t, x,
                      **({'fondo': colors.HexColor('#fdeee5'), 'borde': NARANJA, 'color_t': colors.HexColor('#a8461a')} if i == 2 else {}))
            if i < 2:
                self.flecha(c, i * (w + gap) + w + 1 * k, y2 + h / 2, (i + 1) * (w + gap) - 1 * k, y2 + h / 2)
        # salidas
        y3 = y2 - 30 * k
        hw = (W - gap) / 2
        for j, (titulo, texto, col) in enumerate([('Fiable', 'se muestra la FC (verde)', VERDE),
                                                  ('No fiable', 'sin cifra + motivo (rojo)', ROJO)]):
            x = j * (hw + gap)
            c.setFillColor(col); c.roundRect(x, y3, hw, 18 * k, 3 * k, stroke=0, fill=1)
            c.setFillColor(colors.white); c.setFont('Arial-Bold', 7.8 * k)
            c.drawCentredString(x + hw / 2, y3 + 10.5 * k, titulo)
            c.setFont('Arial', 6.6 * k); c.drawCentredString(x + hw / 2, y3 + 3.5 * k, texto)
            self.flecha(c, 2 * (w + gap) + w / 2, y2 - 1 * k, x + hw / 2, y3 + 18 * k + 1 * k)

    def wrap(self, aw, ah):
        return self.width, self.height


# ------------------------------------------------------------------ texto
def P(t, e):
    return Paragraph(t, e)


def lista(items, e):
    return [Paragraph(t, e['lista'], bulletText='•') for t in items]


def figura(ruta, ancho):
    from reportlab.lib.utils import ImageReader
    iw, ih = ImageReader(str(ruta)).getSize()
    return Image(str(ruta), width=ancho, height=ancho * ih / iw)


def tabla(datos, anchos, e, k, cabecera=1, resaltar=None, num_desde=1):
    '''Celdas de texto como párrafos (hacen salto de línea). Columnas >= num_desde a la derecha.'''
    izq = ParagraphStyle('ci', parent=e['celda'])
    der = ParagraphStyle('cd', parent=e['celda'], alignment=2)
    datos = [[Paragraph(str(v).replace('\n', '<br/>'),
                        ParagraphStyle('h', parent=(der if j >= num_desde else izq), fontName='Arial-Bold',
                                       textColor=AZUL_OSC, fontSize=(7.4 * k if i < cabecera else 8 * k))
                        if i < cabecera or i == resaltar else
                        (der if j >= num_desde else izq))
              for j, v in enumerate(fila)] for i, fila in enumerate(datos)]
    t = Table(datos, colWidths=anchos, hAlign='LEFT')
    st = [          ('TEXTCOLOR', (0, 0), (-1, cabecera - 1), AZUL_OSC),
          ('LINEBELOW', (0, cabecera - 1), (-1, cabecera - 1), 0.8 * k, AZUL_OSC),
          ('LINEBELOW', (0, -1), (-1, -1), 0.5 * k, LINEA),
          ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
          ('TOPPADDING', (0, 0), (-1, -1), 1.6 * k), ('BOTTOMPADDING', (0, 0), (-1, -1), 1.6 * k),
          ('LEFTPADDING', (0, 0), (-1, -1), 1.5 * k), ('RIGHTPADDING', (0, 0), (-1, -1), 1.5 * k)]
    if resaltar is not None:
        st += [('BACKGROUND', (0, resaltar), (-1, resaltar), AZUL_CLARO),
               ]
    t.setStyle(TableStyle(st))
    return t


def columnas(e, k, anchocol, c):
    t = c['total']

    # ---------------- columna 1: problema, propuesta, dataset
    col1 = [
        P('1. Problema AAL', e['h2']),
        P('La frecuencia cardíaca (FC) en reposo es un indicador sencillo de bienestar: su tendencia a lo largo '
          'de días refleja cansancio, estrés o falta de sueño. Medirla a diario exige llevar un sensor puesto. '
          '<b>¿Puede un espejo inteligente medirla solo con mirarse en él, y avisar cuando la medida no es de fiar?</b>', e['cuerpo']),
        P('2. Propuesta de solución', e['h2']),
        P('Objetivos', e['h3']),
        *lista(['Estimar la FC cada segundo a partir del vídeo de la cara, sin contacto.',
                'Medir cómo afectan el <b>movimiento de la cabeza</b> y la <b>falta de luz</b>.',
                '<b>Abstenerse</b> cuando la medida no es fiable y explicar por qué.',
                'Demo en tiempo real con webcam que muestre FC o motivo.'], e),
        P('Funcionamiento del servicio', e['h3']),
        P('Mientras la persona está frente al espejo, la cámara registra el color medio de la piel de la frente y '
          'las mejillas. Cada latido cambia levemente ese color (fotopletismografía remota, rPPG). Cada segundo se '
          'estima la FC con los últimos 10 s y tres puertas de calidad deciden si se muestra.', e['cuerpo']),
        P('Decisiones de diseño', e['h3']),
        *lista(['<b>Método sin entrenamiento</b> (CHROM): no necesita datos etiquetados, es rápido y funciona en un '
                'portátil en tiempo real.',
                '<b>Frente y mejillas</b>: las regiones con mejor señal según la revisión de Bondarenko et al. (2025).',
                '<b>Ventana de 10 s</b>: compromiso entre estabilidad del pico y rapidez de respuesta.',
                '<b>Abstención con motivo</b> («Poca luz», «Mucho movimiento», «Señal débil») en vez de dar un número dudoso.'], e),
        P('3. Dataset', e['h2']),
        P(f'<b>UBFC-rPPG</b> (Bobbia et al., 2019): vídeos de webcam Logitech C920, 640×480, ~30 fps, sin compresión, '
          f'sincronizados con un oxímetro de dedo Contec CMS50E (referencia).', e['cuerpo']),
        tabla([['', 'Uso', 'Sujetos', 'Ventan.'],
               ['DATASET_2', 'Movimiento: juego en pantalla,\nFC 78–131 bpm', '8', '469'],
               ['DATASET_1', 'Iluminación: sentados,\nFC 68–98 bpm', '4 (×4 luz)', '996']],
              [19 * mm * k, 41 * mm * k, 13.5 * mm * k, 12.5 * mm * k], e, k, num_desde=2),
        Spacer(1, 3 * k),
        *lista(['<b>Selección</b>: PURE era la primera opción, pero no se obtuvo acceso a tiempo; se usó UBFC-rPPG '
                '(plan B previsto). Clips completos, sin descartar ninguno.',
                '<b>Preparación</b>: la FC de referencia se calcula de la señal PPG del oxímetro con <i>el mismo estimador</i> '
                '(Welch, 10 s, paso 1 s); se empareja por instante final de ventana.',
                '<b>Degradación de luz</b> sintética: brillo ×0,6, ×0,3 y cambio brusco ×1→×0,3, con ruido gaussiano '
                '(σ = 4) y cuantización a 8 bits.',
                '<b>Permisos</b>: el dataset se obtiene bajo petición para investigación; no se redistribuye (no está en el repositorio).',
                '<b>Limitaciones</b>: pocos sujetos y poca variedad de tono de piel; sin escenarios de movimiento '
                'controlados; poca luz simulada.'], e),
        P('Privacidad y ética', e['h2']),
        *lista(['Procesamiento <b>local</b>; no se guarda vídeo: solo medias de color de los últimos 10 s en memoria.',
                'La FC es un dato de salud: uso voluntario, con consentimiento, aviso visible de que mide e historial borrable.',
                'Uso de <b>bienestar, no médico</b>: sin validación clínica; no sirve para diagnosticar.'], e),
    ]

    # ---------------- columna 2: metodología, experimentación
    filas = [['', 'MAE\nverde', 'MAE\nCHROM', '±5 bpm\nverde', '±5 bpm\nCHROM', 'Cober-\ntura', 'MAE\npuertas']]
    for nombre, n, ev, ec, pv, pc, cob, mp in c['tabla']:
        filas.append([nombre, coma(ev, 2), coma(ec, 2), coma(pv) + ' %', coma(pc) + ' %', coma(cob) + ' %',
                      '—' if np.isnan(mp) else coma(mp, 2)])
    col2 = [
        P('4. Metodología', e['h2']),
        Pipeline(anchocol, k),
        Spacer(1, 4 * k),
        P('<b>CHROM</b> (de Haan y Jeanne, 2013): canales normalizados por su media, crominancias X e Y filtradas a '
          '0,75–4 Hz y pulso S = X − α·Y, con α = σ(X)/σ(Y). Cancela cambios de luz y reflejos.', e['cuerpo']),
        P('Puertas de confianza (por ventana de 10 s)', e['h3']),
        tabla([['Medida', 'Cómo se calcula', 'Umbral', 'Si falla'],
               ['Brillo', 'gris medio en las ROIs (0–255)', '≥ 80', 'Poca luz'],
               ['Movimiento', 'desv. típica de la nariz / ancho de la cara', '≤ 0,047', 'Mucho movimiento'],
               ['SNR', 'pico y 2.º armónico (±0,1 Hz) frente al resto (Bobbia et al., 2019)', '≥ −2,25 dB', 'Señal débil']],
              [16 * mm * k, 36 * mm * k, 15 * mm * k, 19 * mm * k], e, k, num_desde=4),
        Spacer(1, 2 * k),
        P('Se comprueban en ese orden (luz y movimiento suelen causar el SNR bajo). Umbrales calibrados con los '
          'experimentos.', e['pie']),
        P('5. Experimentación', e['h2']),
        P('Protocolo', e['h3']),
        *lista([f'Sin fase de entrenamiento (CHROM no aprende parámetros): se evalúan <b>{c["n"]} ventanas de 10 s</b> '
                f'de {c["n_sujetos"]} sujetos frente al oxímetro. Solo los 3 umbrales se ajustan con estos datos.',
                '<b>Métricas</b>: MAE (bpm), % de ventanas con error ≤ 5 bpm y cobertura (% de ventanas en que se da FC).',
                '<b>Método base</b>: canal verde (Verkruysse et al., 2008), con las mismas ROIs, ventanas y estimador; '
                'solo cambia la señal de pulso.'], e),
        P('CHROM frente al método base, y efecto de las puertas', e['h3']),
        tabla(filas, [19.5 * mm * k] + [11.1 * mm * k] * 6,
              e, k, resaltar=len(filas) - 1),
        Spacer(1, 2 * k),
        P('MAE en bpm. Las cuatro primeras columnas, sin puertas; las dos últimas aplican las tres puertas a CHROM. '
          'CHROM reduce el error del método base sobre todo cuando cambia la luz.', e['pie']),
        P('Movimiento de la cabeza', e['h3']),
        figura(RAIZ / 'poster/fig_movimiento.png', anchocol),
        P('Sentado frente a una pantalla (DATASET_2) el error no crece con el movimiento (correlación ≈ 0). Un episodio '
          'de movimiento mayor (sujeto 12-gt) da errores de 30–35 bpm, y las puertas descartan esas ventanas.', e['pie']),
        P('Conclusiones', e['h2']),
        *lista(['Con buena luz y la cabeza quieta, la FC en reposo se mide sin contacto con un error medio de ~0,6 bpm.',
                'CHROM mejora claramente al método base (canal verde), sobre todo con cambios de luz.',
                'Saber abstenerse es lo que hace útil el servicio: menos medidas, pero de fiar, y con un motivo que la persona entiende.'], e),
    ]

    # ---------------- columna 3: resultados, integración, referencias
    cifras_t = Table([[P(coma(t['MAE_sin_puertas'], 2), e['cifra']), P(coma(t['MAE_con_puertas'], 2), e['cifra']),
                       P(coma(t['pct5_con_puertas']) + ' %', e['cifra'])],
                      [P('MAE sin puertas (bpm)', e['cifra_t']), P('MAE con puertas (bpm)', e['cifra_t']),
                       P(f'a ±5 bpm cuando da cifra<br/>(cobertura {coma(t["cobertura_%"])} %)', e['cifra_t'])]],
                     colWidths=[anchocol / 3] * 3)
    cifras_t.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, -1), AZUL_CLARO), ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                                  ('TOPPADDING', (0, 0), (-1, 0), 5 * k), ('BOTTOMPADDING', (0, 1), (-1, 1), 5 * k)]))
    ancho_cap = (anchocol - 4 * k) / 2
    capturas = Table([[figura(RAIZ / 'poster/demo_fiable.jpg', ancho_cap), figura(RAIZ / 'poster/demo_movimiento.jpg', ancho_cap)]],
                     colWidths=[ancho_cap + 2 * k] * 2)
    capturas.setStyle(TableStyle([('LEFTPADDING', (0, 0), (-1, -1), 0), ('RIGHTPADDING', (0, 0), (-1, -1), 2 * k)]))
    col3 = [
        P('Resultados', e['h2']),
        cifras_t,
        Spacer(1, 3 * k),
        P('Cobertura frente a error', e['h3']),
        figura(RAIZ / 'poster/fig_cobertura.png', anchocol),
        P('<b>Abstenerse funciona</b>: al exigir más SNR se dan menos resultados, pero con menos error. Con las tres '
          'puertas el MAE baja a un tercio y se da FC en dos de cada tres ventanas.', e['pie']),
        P('Iluminación', e['h3']),
        figura(RAIZ / 'poster/fig_iluminacion.png', anchocol),
        P('Con brillo ×0,6 apenas cambia; con ×0,3 el MAE se multiplica por 3,4. Por debajo de ~80 niveles de gris en '
          'la piel deja de ser fiable (umbral de la puerta). Poca luz simulada: oscurecimiento + ruido de sensor.', e['pie']),
        P('6. Integración en el espejo inteligente', e['h2']),
        capturas,
        P('Capturas de la demo con webcam: medición fiable (izq.) y aviso de movimiento (dcha.).', e['pie']),
        *lista(['<b>Ejemplo de uso</b>: cada mañana, al peinarse frente al espejo 15–20 s, se registra la FC en reposo y '
                'el espejo muestra su tendencia semanal.',
                '<b>Acciones</b>: «Mira de frente y quédate quieto» mientras llena el buffer de 10 s; FC en verde si es '
                'fiable; si no, sin cifra y con el motivo en rojo para que la persona lo corrija (encender la luz, quedarse quieta).',
                '<b>Incertidumbre</b>: nunca se muestra una cifra no fiable; si se pierde la cara &gt; 2 s se reinicia la medida. '
                'Uso de bienestar, <b>no médico</b>.'], e),
        P('Referencias y fuentes de datos', e['h2']),
        *[P(r, e['ref']) for r in [
            'Bobbia, S. et al. (2019). Unsupervised skin tissue segmentation for remote photoplethysmography. '
            '<i>Pattern Recognition Letters</i>, 124, 82–90. — <b>Dataset UBFC-rPPG.</b>',
            'Bondarenko, M., Menon, C. y Elgendi, M. (2025). The role of face regions in remote photoplethysmography '
            'for contactless heart rate monitoring. <i>npj Digital Medicine</i>.',
            'de Haan, G. y Jeanne, V. (2013). Robust pulse rate from chrominance-based rPPG. <i>IEEE Trans. Biomed. Eng.</i>, 60(10), 2878–2886.',
            'Verkruysse, W., Svaasand, L. O. y Nelson, J. S. (2008). Remote plethysmographic imaging using ambient light. '
            '<i>Optics Express</i>, 16(26), 21434–21445.',
            'MediaPipe Face Mesh (Google). Código: README del repositorio del proyecto.']],
    ]
    return col1, col2, col3


def dibujar(ruta, tam, k):
    W, H = tam
    c = canvas.Canvas(str(ruta), pagesize=tam)
    c.setTitle(TITULO); c.setAuthor(INTEGRANTES)
    e = estilos(k)
    m, gut = 11 * mm * k, 7 * mm * k
    # cabecera
    hc = 46 * mm * k
    c.setFillColor(AZUL_OSC); c.rect(0, H - hc, W, hc, stroke=0, fill=1)
    tam_t = min(30 * k, 30 * k * (W - 2 * m) / pdfmetrics.stringWidth(TITULO, 'Arial-Bold', 30 * k))
    c.setFillColor(colors.white); c.setFont('Arial-Bold', tam_t)
    c.drawString(m, H - 19 * mm * k, TITULO)
    c.setFont('Arial', 16 * k); c.setFillColor(colors.HexColor('#cce3fd'))
    c.drawString(m, H - 28 * mm * k, SUBTITULO)
    c.setFont('Arial-Bold', 11.5 * k); c.setFillColor(colors.white)
    c.drawString(m, H - 37 * mm * k, INTEGRANTES)
    c.setFont('Arial', 9 * k); c.setFillColor(colors.HexColor('#cce3fd'))
    c.drawString(m, H - 42 * mm * k, CURSO)
    # columnas
    anchocol = (W - 2 * m - 2 * gut) / 3
    alto = H - hc - 2 * m + 4 * mm * k
    cols = columnas(e, k, anchocol, cifras())
    for i, flow in enumerate(cols):
        x = m + i * (anchocol + gut)
        f = Frame(x, m, anchocol, alto, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, showBoundary=0)
        sobra = f.addFromList(flow, c) or flow
        if flow:
            print(f'AVISO: no cabe en la columna {i + 1}: {len(flow)} elementos')
        if i < 2:
            c.setStrokeColor(LINEA); c.setLineWidth(0.5 * k)
            c.line(x + anchocol + gut / 2, m, x + anchocol + gut / 2, m + alto)
    c.showPage(); c.save()
    print('Guardado', ruta)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--a2', action='store_true')
    a = ap.parse_args()
    if a.a2:
        dibujar(RAIZ / 'poster/poster_A2.pdf', A2, A2[0] / A3[0])
    else:
        dibujar(RAIZ / 'poster/poster.pdf', A3, 1.0)
