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
from reportlab.platypus import Paragraph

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


# ------------------------------------------------------------------ utilidades de dibujo
NARANJA_OSC, NARANJA_CLARO = colors.HexColor('#a8461a'), colors.HexColor('#fdeee5')
GRIS_FONDO, BORDE_TARJ = colors.HexColor('#f4f7fb'), colors.HexColor('#d5e3f5')


class Lienzo:
    """Coordenadas en mm medidas desde arriba a la izquierda (A3); k escala a A2."""

    def __init__(self, c, H, k):
        self.c, self.H, self.k = c, H, k

    def x(self, v): return v * mm * self.k
    def y(self, top): return self.H - top * mm * self.k
    def pt(self, v): return v * self.k

    def texto(self, t, x, top, w, tam=10, negrita=False, color=TINTA, alin=TA_LEFT, interl=1.28):
        """Párrafo con su borde superior en top (mm). Devuelve el alto en mm."""
        est = ParagraphStyle('t', fontName='Arial-Bold' if negrita else 'Arial', fontSize=self.pt(tam),
                             leading=self.pt(tam * interl), textColor=color, alignment=alin)
        p = Paragraph(t, est)
        _, h = p.wrap(self.x(w), 10_000)
        p.drawOn(self.c, self.x(x), self.y(top) - h)
        return h / (mm * self.k)

    def caja(self, x, top, w, h, fondo, borde=None, r=3):
        c = self.c
        c.setFillColor(fondo)
        if borde is not None:
            c.setStrokeColor(borde); c.setLineWidth(self.pt(1))
        c.roundRect(self.x(x), self.y(top + h), self.x(w), self.x(h), self.x(r), stroke=borde is not None, fill=1)

    def seccion(self, n, titulo, x, top, w):
        c = self.c
        c.setFillColor(AZUL_OSC)
        c.circle(self.x(x + 4), self.y(top + 4), self.x(4), stroke=0, fill=1)
        c.setFillColor(colors.white); c.setFont('Arial-Bold', self.pt(12))
        c.drawCentredString(self.x(x + 4), self.y(top + 5.5), str(n))
        c.setFillColor(AZUL_OSC); c.setFont('Arial-Bold', self.pt(19))
        c.drawString(self.x(x + 11), self.y(top + 6.3), titulo)
        c.setStrokeColor(AZUL); c.setLineWidth(self.pt(1.2))
        c.line(self.x(x + 11 + 4) + c.stringWidth(titulo, 'Arial-Bold', self.pt(19)), self.y(top + 4),
               self.x(x + w), self.y(top + 4))

    def imagen(self, ruta, x, top, w):
        from reportlab.lib.utils import ImageReader
        iw, ih = ImageReader(str(ruta)).getSize()
        h = w * ih / iw
        self.c.drawImage(str(ruta), self.x(x), self.y(top + h), self.x(w), self.x(h))
        return h

    def flecha(self, x0, y0, x1, y1, color=TINTA2, grosor=1.6):
        c = self.c
        X0, Y0, X1, Y1 = self.x(x0), self.y(y0), self.x(x1), self.y(y1)
        c.setStrokeColor(color); c.setFillColor(color); c.setLineWidth(self.pt(grosor))
        ang = np.arctan2(Y1 - Y0, X1 - X0); L = self.pt(6)
        c.line(X0, Y0, X1 - 0.8 * L * np.cos(ang), Y1 - 0.8 * L * np.sin(ang))
        p = c.beginPath(); p.moveTo(X1, Y1)
        p.lineTo(X1 - L * np.cos(ang - 0.45), Y1 - L * np.sin(ang - 0.45))
        p.lineTo(X1 - L * np.cos(ang + 0.45), Y1 - L * np.sin(ang + 0.45)); p.close()
        c.drawPath(p, stroke=0, fill=1)


# ------------------------------------------------------------------ iconos (centro cx, cy en mm; radio r)
def icono(L, tipo, cx, cy, r, fondo=AZUL_CLARO, borde=AZUL, tinta=AZUL_OSC):
    c, X, Y = L.c, L.x, L.y
    c.setFillColor(fondo); c.setStrokeColor(borde); c.setLineWidth(L.pt(1.4))
    c.circle(X(cx), Y(cy), X(r), stroke=1, fill=1)
    u = r / 10                        # unidad del icono en mm (y crece hacia abajo)
    c.setStrokeColor(tinta); c.setFillColor(tinta); c.setLineWidth(L.pt(1.6 * r / 10))
    c.setLineCap(1); c.setLineJoin(1)

    def linea(pts, cerrar=False):
        p = c.beginPath(); p.moveTo(X(cx + pts[0][0] * u), Y(cy + pts[0][1] * u))
        for a, b in pts[1:]:
            p.lineTo(X(cx + a * u), Y(cy + b * u))
        if cerrar: p.close()
        c.drawPath(p, stroke=1, fill=0)

    def rect(x0, y0, w, h, col):     # esquina superior izquierda en unidades de icono
        c.setFillColor(col); c.rect(X(cx + x0 * u), Y(cy + (y0 + h) * u), X(w * u), X(h * u), stroke=0, fill=1)

    if tipo == 'camara':
        c.roundRect(X(cx - 5.5 * u), Y(cy + 3.5 * u), X(11 * u), X(7.5 * u), X(1.2 * u), stroke=1, fill=0)
        rect(-2, -5.4, 4, 1.4, tinta)
        c.circle(X(cx), Y(cy - 0.2 * u), X(2.3 * u), stroke=1, fill=0)
    elif tipo == 'cara':
        c.ellipse(X(cx - 4.5 * u), Y(cy + 6 * u), X(cx + 4.5 * u), Y(cy - 6 * u), stroke=1, fill=0)
        rect(-2.5, -4.4, 5, 1.8, NARANJA)
        rect(-3.3, 1.4, 1.9, 1.9, NARANJA); rect(1.4, 1.4, 1.9, 1.9, NARANJA)
        c.setFillColor(tinta)
        for dx in (-1.7, 1.7):
            c.circle(X(cx + dx * u), Y(cy - 0.6 * u), X(0.45 * u), stroke=0, fill=1)
    elif tipo == 'rgb':
        for dx, h, col in [(-4, 7, ROJO), (-1.2, 9, VERDE), (1.6, 5.5, AZUL)]:
            rect(dx, 4.5 - h, 2.4, h, col)
    elif tipo in ('onda', 'senal'):
        t = np.linspace(-5.5, 5.5, 80)
        if tipo == 'onda':
            pts = [(a, -3 * np.sin(a * 1.75)) for a in t]
        else:
            pts = [(a, -1.4 * np.sin(a * 1.75) + 1.1 * np.sin(a * 7.3) + 0.6 * np.cos(a * 13)) for a in t]
        linea(pts)
    elif tipo == 'espectro':
        for dx, h in [(-5, 1.5), (-3.2, 2.2), (-1.4, 3), (0.4, 8.5), (2.2, 2.8), (4, 1.6)]:
            rect(dx, 4.5 - h, 1.3, h, NARANJA if h > 8 else tinta)
    elif tipo == 'puerta':
        linea([(0, -5.5), (4.6, -3.5), (4.6, 0.5), (0, 5.5), (-4.6, 0.5), (-4.6, -3.5)], cerrar=True)
        linea([(-2.3, -0.2), (-0.5, 1.8), (2.6, -2)])
    elif tipo == 'sol':
        c.setFillColor(tinta); c.circle(X(cx), Y(cy), X(2.6 * u), stroke=0, fill=1)
        for a in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            linea([(4 * np.cos(a), 4 * np.sin(a)), (5.8 * np.cos(a), 5.8 * np.sin(a))])
    elif tipo == 'movimiento':
        c.circle(X(cx), Y(cy - 0.3 * u), X(2.8 * u), stroke=1, fill=0)
        linea([(-2.6, 4.9), (2.6, 4.9)])
        for s_ in (-1, 1):
            linea([(s_ * 4.6, -3.2), (s_ * 6, -0.3), (s_ * 4.6, 2.6)])
    c.setLineCap(0); c.setLineJoin(0)


def pildora(L, x, top, w, h, fondo, texto, sub):
    L.caja(x, top, w, h, fondo, r=h / 2)
    c = L.c
    c.setFillColor(colors.white); c.setFont('Arial-Bold', L.pt(12.5))
    c.drawCentredString(L.x(x + w / 2), L.y(top + h * 0.48), texto)
    c.setFont('Arial', L.pt(9.5))
    c.drawCentredString(L.x(x + w / 2), L.y(top + h * 0.83), sub)


# ------------------------------------------------------------------ póster
def dibujar(ruta, tam, k):
    W, H = tam
    c = canvas.Canvas(str(ruta), pagesize=tam)
    c.setTitle(TITULO); c.setAuthor(INTEGRANTES)
    L = Lienzo(c, H, k)
    d = cifras(); t = d['total']
    M, AN = 12, 297 - 24                       # margen y ancho útil (mm de A3)
    fila_base = {f[0]: f for f in d['tabla']}

    # ---------- cabecera
    c.setFillColor(AZUL_OSC); c.rect(0, L.y(40), W, L.x(40) + 1, stroke=0, fill=1)
    tam_t = min(31 * k, 31 * k * L.x(AN) / pdfmetrics.stringWidth(TITULO, 'Arial-Bold', 31 * k))
    c.setFillColor(colors.white); c.setFont('Arial-Bold', tam_t); c.drawString(L.x(M), L.y(17), TITULO)
    c.setFillColor(colors.HexColor('#cce3fd')); c.setFont('Arial', L.pt(15.5)); c.drawString(L.x(M), L.y(26), SUBTITULO)
    c.setFillColor(colors.white); c.setFont('Arial-Bold', L.pt(12)); c.drawString(L.x(M), L.y(34.5), INTEGRANTES)
    c.setFillColor(colors.HexColor('#cce3fd')); c.setFont('Arial', L.pt(9))
    c.drawRightString(L.x(M + AN), L.y(34.5), 'Entornos Inteligentes (AAL) · Grupo 1 · Trabajo 1A: servicios para un espejo inteligente')

    # ---------- 1. problema + captura
    top = 46
    wim = 120
    L.seccion(1, 'El problema', M, top, AN - wim - 6)
    L.texto('La frecuencia cardíaca en reposo refleja cansancio, estrés o falta de sueño… pero medirla cada día '
            'exige llevar un sensor.', M, top + 13, 140, tam=12, color=TINTA2)
    L.texto('¿Puede un espejo medir tu pulso <font color="#257de0">solo con mirarte</font>, y avisarte cuando '
            '<font color="#d03a3b">no está seguro</font>?', M, top + 29, 140, tam=17, negrita=True, color=AZUL_OSC, interl=1.2)
    for i, (txt, ic) in enumerate([('Sin contacto', 'cara'), ('Tiempo real', 'camara'), ('Sabe abstenerse', 'puerta')]):
        x = M + i * 47
        icono(L, ic, x + 6, top + 57, 6)
        L.texto(txt, x + 14, top + 54.8, 30, tam=10.5, negrita=True, color=AZUL_OSC)
    him = L.imagen(RAIZ / 'poster/demo_fiable.jpg', M + AN - wim, top + 1, wim)
    L.texto('Nuestra demo con webcam: medición fiable en verde', M + AN - wim, top + 2.5 + him, wim, tam=8.5,
            color=TINTA2, alin=TA_CENTER)

    # ---------- 2. cómo funciona
    top = 122
    L.seccion(2, 'Cómo funciona', M, top, AN)
    pasos = [('camara', 'Cámara', 'webcam, ~30 fps'), ('cara', 'Frente y mejillas', 'MediaPipe Face Mesh'),
             ('rgb', 'Color de la piel', 'media de R, G y B'), ('onda', 'Pulso (CHROM)', 'cancela luz y reflejos'),
             ('espectro', 'Frecuencia', 'pico del espectro, 10 s'), ('puerta', '3 puertas', '¿es de fiar?')]
    paso = AN / 6
    cy = top + 23
    for i, (ic, tit, sub) in enumerate(pasos):
        cx = M + paso * (i + 0.5)
        n = i == 5
        icono(L, ic, cx, cy, 10.5, **({'fondo': NARANJA_CLARO, 'borde': NARANJA, 'tinta': NARANJA_OSC} if n else {}))
        L.texto(tit, cx - paso / 2, cy + 13, paso, tam=11, negrita=True, color=NARANJA_OSC if n else AZUL_OSC, alin=TA_CENTER)
        L.texto(sub, cx - paso / 2, cy + 18.5, paso, tam=9, color=TINTA2, alin=TA_CENTER)
        if i < 5:
            L.flecha(cx + 12.5, cy, cx + paso - 12.5, cy)

    # ---------- 3. puertas
    top = 172
    L.seccion(3, 'Tres puertas de confianza', M, top, AN)
    puertas = [('sol', 'Brillo de la piel', '≥ 80', 'Poca luz'),
               ('movimiento', 'Movimiento de la cabeza', '≤ 0,047', 'Mucho movimiento'),
               ('senal', 'Calidad de la señal (SNR)', '≥ −2,25 dB', 'Señal débil')]
    gp = 7
    wp = (AN - 2 * gp) / 3
    for i, (ic, med, umb, motivo) in enumerate(puertas):
        x = M + i * (wp + gp)
        L.caja(x, top + 12, wp, 27, GRIS_FONDO)
        icono(L, ic, x + 12, top + 25.5, 8)
        L.texto(med, x + 23, top + 15.5, wp - 25, tam=10, color=TINTA2)
        L.texto(umb, x + 23, top + 20.5, wp - 25, tam=17, negrita=True, color=AZUL_OSC)
        L.texto(f'si no: <b>«{motivo}»</b>', x + 23, top + 30, wp - 25, tam=10, color=ROJO)
    pildora(L, M + 28, top + 44, 100, 12, VERDE, 'Pasa las tres → Fiable', 'se muestra la FC')
    pildora(L, M + AN - 128, top + 44, 100, 12, ROJO, 'Falla una → No fiable', 'no da cifra y dice el motivo')

    # ---------- 4. resultados
    top = 232
    L.seccion(4, 'Resultados', M, top, AN)
    L.texto(f'{d["n"]} ventanas de 10 s · {d["n_sujetos"]} sujetos · comparadas con un oxímetro de dedo · '
            'sin fase de entrenamiento', M + 11, top + 9.5, AN - 11, tam=9.5, color=TINTA2)
    gx = [(coma(fila_base['Todas'][2], 2), coma(t['MAE_sin_puertas'], 2), 'bpm de error medio',
           'método base → CHROM'),
          (coma(t['MAE_sin_puertas'], 2), coma(t['MAE_con_puertas'], 2), 'bpm de error medio',
           'sin puertas → con puertas'),
          (None, coma(t['pct5_con_puertas']) + ' %', 'de las cifras, a menos de 5 bpm',
           f'da FC en el {coma(t["cobertura_%"], 0)} % de las ventanas')]
    gb = 6
    wb = (AN - 2 * gb) / 3
    for i, (a, b_, u, sub) in enumerate(gx):
        x = M + i * (wb + gb)
        L.caja(x, top + 16, wb, 25, AZUL_CLARO)
        txt = (f'<font color="#8a8a8a" size="{L.pt(17)}">{a}</font> → ' if a else '') + b_
        L.texto(txt, x, top + 18.5, wb, tam=25, negrita=True, color=AZUL_OSC, alin=TA_CENTER, interl=1.1)
        L.texto(u, x, top + 29, wb, tam=9.5, color=TINTA, alin=TA_CENTER)
        L.texto(sub, x, top + 34, wb, tam=9, color=TINTA2, alin=TA_CENTER)
    gf = 9
    wf = (AN - gf) / 2
    L.texto('CHROM frente al método base (canal verde)', M, top + 45, wf, tam=11.5, negrita=True, color=AZUL)
    L.texto('Abstenerse reduce el error', M + wf + gf, top + 45, wf, tam=11.5, negrita=True, color=AZUL)
    h1 = L.imagen(RAIZ / 'poster/fig_base.png', M, top + 51, wf)
    L.imagen(RAIZ / 'poster/fig_cobertura_grande.png', M + wf + gf, top + 51, wf)
    L.texto('Mismas regiones y ventanas: solo cambia cómo se obtiene el pulso.', M, top + 52 + h1, wf, tam=8.5, color=TINTA2)
    L.texto('Cuanto más exigentes las puertas, menos cifras, pero más precisas.', M + wf + gf, top + 52 + h1, wf,
            tam=8.5, color=TINTA2)

    # ---------- 5. tarjetas finales
    top = 346
    gc = 6
    wc = (AN - 2 * gc) / 3
    alto_t = 58
    tarjetas = [('Datos: UBFC-rPPG', [
                    '<b>12 sujetos</b>: webcam 640×480 + oxímetro de dedo como referencia',
                    'Movimiento (8 sujetos) y luz degradada ×0,6 · ×0,3 · cambio brusco (4 sujetos)',
                    'Plan B (PURE no llegó a tiempo). Bajo petición: no se redistribuye',
                    'Límites: pocos sujetos y tonos de piel; poca luz simulada']),
                ('En el espejo', None),
                ('Uso responsable', [
                    'Todo <b>en local</b>: no se guarda vídeo, solo 10 s de medias de color',
                    'Uso <b>voluntario</b>, con aviso visible e historial borrable',
                    '<b>Bienestar, no diagnóstico</b>: sin validación clínica',
                    'Nunca muestra una cifra dudosa; si pierde la cara más de 2 s, vuelve a empezar'])]
    for i, (tit, items) in enumerate(tarjetas):
        x = M + i * (wc + gc)
        L.caja(x, top, wc, alto_t, colors.white, borde=BORDE_TARJ)
        c.setFillColor(AZUL_OSC)
        c.roundRect(L.x(x), L.y(top + 9), L.x(wc), L.x(9), L.x(3), stroke=0, fill=1)
        c.rect(L.x(x), L.y(top + 9), L.x(wc), L.x(4), stroke=0, fill=1)
        L.texto(tit, x + 4, top + 2.4, wc - 8, tam=12, negrita=True, color=colors.white)
        if items:
            yy = top + 12.5
            for it in items:
                yy += L.texto('• ' + it, x + 4, yy, wc - 8, tam=9.3) + 1.6
        else:
            wi = 30 * 1920 / 1072
            hi = L.imagen(RAIZ / 'poster/demo_movimiento.jpg', x + (wc - wi) / 2, top + 12, wi)
            wi = wc - 8
            L.texto('Cada mañana, 15 s frente al espejo: FC en reposo y su tendencia semanal. '
                    'Si no es fiable, dice qué corregir.', x + 4, top + 13.5 + hi, wi, tam=9.3)

    # ---------- referencias
    L.texto('<b>Referencias.</b> Bobbia et al. (2019), <i>Pattern Recognit. Lett.</i> 124:82–90 (dataset UBFC-rPPG) · '
            'de Haan y Jeanne (2013), <i>IEEE TBME</i> 60(10):2878–86 (CHROM) · Verkruysse et al. (2008), '
            '<i>Opt. Express</i> 16(26):21434–45 (canal verde) · Bondarenko et al. (2025), <i>npj Digit. Med.</i> '
            '(regiones de la cara) · MediaPipe Face Mesh (Google) · Código: README del repositorio.',
            M, 407, AN, tam=7.8, color=TINTA2)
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
