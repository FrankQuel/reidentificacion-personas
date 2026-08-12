# -*- coding: utf-8 -*-
"""Por que una persona NO recibe nombre en un fotograma concreto.

Reaprovecha las cajas ya guardadas en la traza: no hace falta volver a pasar
YOLO ni el seguimiento, basta recortar la caja registrada y repetir sobre ella
las comprobaciones de rostro. Asi el diagnostico es exactamente el mismo camino
que siguio el sistema, y ademas es rapido.

Cada deteccion cae en uno de estos motivos:

    ok             el rostro paso todos los filtros
    sin_deteccion  YuNet no vio ninguna cara ni con el umbral permisivo
    score_bajo     la vio, pero por debajo de CONF_ROSTRO
    rostro_pequeno menos de MIN_LADO_ROSTRO px de lado
    caja_absurda   la cara ocuparia mas del 55 % de la persona visible
                   (pasa cuando la persona esta tan cerca que su caja se sale
                    del encuadre y solo queda cabeza y hombros)
    no_frontal     la nariz se salio del rango interocular: perfil

Uso:
    python src/diagnostico_rostro.py --csv salidas/traza_v3.csv \
        --video ../Videos/3.mov --pistas 42,43
"""
import argparse
import collections
import csv
import os
import sys

import cv2
import joblib
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.dataset import similitud_prototipo
from src.detector import Detector
from src.features import features_identificacion
from src.orientation import alinear_rostro, mira_al_frente, rostro_en_borde


def motivo(rostros, alto_persona):
    """Motivo por el que la persona no es identificable, o 'ok'.

    Se recorre en el mismo orden que orientation._mejor (de mayor a menor
    area). Si ninguno pasa, se informa del fallo del candidato mas grande, que
    es el que el sistema habria usado.
    """
    if not rostros:
        return 'sin_deteccion', 0, 0.0, None
    primero = None
    for r in rostros:
        x, y, w, h = r['caja']
        lado, sc = min(w, h), r['score']
        if sc < config.CONF_ROSTRO:
            fallo = 'score_bajo'
        elif lado < config.MIN_LADO_ROSTRO:
            fallo = 'rostro_pequeno'
        elif alto_persona and h > 0.55 * alto_persona:
            fallo = 'caja_absurda'
        elif not mira_al_frente(r):
            fallo = 'no_frontal'
        else:
            return 'ok', lado, sc, r
        primero = primero or (fallo, lado, sc, None)
    return primero


def clasificar(modelo, protos, cara):
    """(clase, probabilidad, margen, similitud) del rostro ya recortado."""
    v = features_identificacion(cara)
    probs = modelo.predict_proba([v])[0]
    orden = np.argsort(-probs)
    clase = modelo.classes_[orden[0]]
    p1 = float(probs[orden[0]])
    p2 = float(probs[orden[1]]) if len(orden) > 1 else 0.0
    sim = similitud_prototipo(modelo, protos, v, clase) if protos else 1.0
    return clase, p1, p1 - p2, sim


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', required=True)
    ap.add_argument('--video', required=True)
    ap.add_argument('--pistas', required=True, help='ej. 42,43')
    ap.add_argument('--ancho-bin', type=int, default=100,
                    help='ancho del tramo de altura de persona, en px')
    args = ap.parse_args()

    quiero = {int(x) for x in args.pistas.split(',')}
    with open(args.csv, encoding='utf-8') as f:
        porframe = collections.defaultdict(list)
        for r in csv.DictReader(f):
            if int(r['pista']) in quiero:
                porframe[int(r['frame'])].append(r)
    if not porframe:
        print('Esas pistas no estan en la traza.')
        return

    # Identidad esperada de cada pista: la que el sistema le puso mas veces.
    # Sirve para distinguir "el clasificador se equivoca" de "el clasificador
    # acierta pero los filtros no le dejan hablar".
    espera = {}
    for fs in porframe.values():
        for r in fs:
            if r['identidad'] != 'Desconocido':
                espera.setdefault(int(r['pista']), collections.Counter())
                espera[int(r['pista'])][r['identidad']] += 1
    espera = {t: c.most_common(1)[0][0] for t, c in espera.items()}

    det = Detector()
    d = joblib.load(config.MODELO_IDENT)
    modelo, protos = d['modelo'], d.get('prototipos')

    cap = cv2.VideoCapture(args.video)
    primero, ultimo = min(porframe), max(porframe)
    cap.set(cv2.CAP_PROP_POS_FRAMES, primero - 1)

    filas = []
    n = primero - 1
    while n < ultimo:
        ok, frame = cap.read()
        if not ok:
            break
        n += 1
        for r in porframe.get(n, ()):
            x1, y1 = max(0, int(r['x1'])), max(0, int(r['y1']))
            x2, y2 = int(r['x2']), int(r['y2'])
            roi = frame[y1:y2, x1:x2]
            if roi.size == 0:
                continue
            alto = y2 - y1
            pista = int(r['pista'])
            m, lado, sc, rostro = motivo(det.rostros(roi), alto)

            clase = prob = margen = sim = None
            borde = False
            if rostro is not None:
                fx, fy, fw, fh = rostro['caja']
                borde = rostro_en_borde(
                    (x1 + fx, y1 + fy, x1 + fx + fw, y1 + fy + fh),
                    frame.shape)
                cara = alinear_rostro(roi, rostro)
                if cara is not None and cara.size:
                    clase, prob, margen, sim = clasificar(modelo, protos, cara)

            # Recortada = la caja toca el borde superior o inferior: la persona
            # ya no cabe entera en el encuadre.
            recortada = y1 <= 2 or y2 >= frame.shape[0] - 2
            filas.append((pista, alto, m, lado, sc, recortada, borde,
                          clase, prob, margen, sim,
                          clase is not None and clase == espera.get(pista)))
    cap.release()

    ancho = args.ancho_bin
    tramos = collections.defaultdict(collections.Counter)
    lados = collections.defaultdict(list)
    clasif = collections.defaultdict(list)   # (prob, margen, sim, acierta)
    cortes = collections.Counter()
    totales = collections.Counter()
    for _, alto, m, lado, sc, rec, borde, cl, pr, mg, si, bien in filas:
        b = (alto // ancho) * ancho
        tramos[b][m] += 1
        totales[b] += 1
        cortes[b] += rec
        if lado:
            lados[b].append(lado)
        if pr is not None:
            clasif[b].append((pr, mg, si, bien, borde))

    motivos = ['ok', 'sin_deteccion', 'score_bajo', 'rostro_pequeno',
               'caja_absurda', 'no_frontal']
    print(f'{len(filas)} detecciones de las pistas {sorted(quiero)}')
    print(f'identidad esperada: '
          + ', '.join(f'{t} = {n}' for t, n in sorted(espera.items())))

    print('\n--- 1. Por que el rostro no llega al clasificador ---')
    print('Altura de la persona en px (mas alto = mas cerca de la camara)\n')
    cab = f'{"altura":>12}{"n":>6}{"rostro px":>11}{"recortada":>11}'
    print(cab + ''.join(f'{m:>15}' for m in motivos))
    print('-' * (len(cab) + 15 * len(motivos)))
    for b in sorted(tramos):
        c = tramos[b]
        lm = sum(lados[b]) / len(lados[b]) if lados[b] else 0
        fila = (f'{b:>5}-{b + ancho - 1:<6}{totales[b]:>6}{lm:>11.0f}'
                f'{cortes[b] / totales[b]:>10.0%} ')
        fila += ''.join(f'{c[m] / totales[b]:>14.0%} ' if c[m] else f'{"":>15}'
                        for m in motivos)
        print(fila)

    print('\n--- 2. Que hace el clasificador con los rostros que SI llegan ---')
    print(f'{"altura":>12}{"n":>6}{"prob":>8}{"margen":>8}{"simil":>8}'
          f'{"clase correcta":>17}{"pasa filtros":>15}{"cara en borde":>16}')
    print('-' * 90)
    for b in sorted(clasif):
        v = clasif[b]
        pr = sum(x[0] for x in v) / len(v)
        mg = sum(x[1] for x in v) / len(v)
        si = sum(x[2] for x in v) / len(v)
        bien = sum(x[3] for x in v) / len(v)
        borde = sum(x[4] for x in v) / len(v)
        pasa = sum(1 for p, m, s, _, _ in v
                   if p >= config.UMBRAL_IDENT and m >= config.MARGEN_IDENT
                   and s >= config.UMBRAL_SIMILITUD_ROSTRO) / len(v)
        print(f'{b:>5}-{b + ancho - 1:<6}{len(v):>6}{pr:>8.2f}{mg:>8.2f}'
              f'{si:>8.2f}{bien:>16.0%}{pasa:>15.0%}{borde:>16.0%}')

    print('\nUmbrales vigentes: '
          f'CONF_ROSTRO={config.CONF_ROSTRO}  '
          f'MIN_LADO_ROSTRO={config.MIN_LADO_ROSTRO}  '
          f'TOLERANCIA_FRONTAL={config.TOLERANCIA_FRONTAL}  '
          f'UMBRAL_IDENT={config.UMBRAL_IDENT}  '
          f'MARGEN_IDENT={config.MARGEN_IDENT}  '
          f'SIMILITUD={config.UMBRAL_SIMILITUD_ROSTRO}')


if __name__ == '__main__':
    main()
