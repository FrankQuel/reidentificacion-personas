# -*- coding: utf-8 -*-
"""Extrae del video anotado los tramos donde hay alguien identificado.

El video 3 dura cinco minutos y las quince personas del grupo cruzan el encuadre
en siete tandas cortas; el resto es pasillo vacio o gente ajena. Este script
lee la traza y corta solo lo que demuestra algo, ademas de dejar una captura por
persona para el informe.

Los tiempos de la traza y los del video anotado coinciden porque
ejecutar_video.py graba a fps_original/paso: el resultado se reproduce a
velocidad real.

Uso:
    python src/resumen_video.py --csv salidas/traza_v3.csv \
                                --video salidas/demo_v3.mp4 \
                                --salida salidas/resumen_v3.mp4
"""
import argparse
import collections
import csv
import os
import sys

import cv2

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.imagen_io import escribir as escribir_imagen

DESCONOCIDO = 'Desconocido'


def tramos(filas, margen=2.0, union=4.0):
    """Intervalos [inicio, fin] con al menos una persona identificada.

    `margen` anade contexto antes y despues: se ve llegar a la persona sin
    nombre y como el sistema se lo pone al acercarse, que es justo lo que hay
    que demostrar. `union` fusiona intervalos casi pegados.
    """
    ts = sorted(float(r['tiempo_s']) for r in filas
                if r['identidad'] != DESCONOCIDO)
    if not ts:
        return []
    fusion = [[ts[0] - margen, ts[0] + margen]]
    for t in ts[1:]:
        if t - fusion[-1][1] <= union:
            fusion[-1][1] = t + margen
        else:
            fusion.append([t - margen, t + margen])
    return [[max(0.0, a), b] for a, b in fusion]


def quienes(filas, a, b):
    c = collections.Counter(r['identidad'] for r in filas
                            if r['identidad'] != DESCONOCIDO
                            and a <= float(r['tiempo_s']) <= b)
    return sorted(c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', required=True)
    ap.add_argument('--video', required=True, help='video YA anotado')
    ap.add_argument('--salida', required=True)
    ap.add_argument('--margen', type=float, default=2.0)
    ap.add_argument('--capturas', action='store_true',
                    help='guarda ademas un fotograma por persona')
    args = ap.parse_args()

    with open(args.csv, encoding='utf-8') as f:
        filas = list(csv.DictReader(f))
    intervalos = tramos(filas, args.margen)
    if not intervalos:
        print('La traza no contiene ninguna identificacion.')
        return

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print('No se pudo abrir', args.video)
        return
    fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    ancho = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    os.makedirs(os.path.dirname(os.path.abspath(args.salida)), exist_ok=True)
    salida = cv2.VideoWriter(args.salida, cv2.VideoWriter_fourcc(*'mp4v'),
                             fps, (ancho, alto))

    print(f'{len(intervalos)} tramos con identificaciones:')
    escritos = 0
    for i, (a, b) in enumerate(intervalos, 1):
        nombres = quienes(filas, a, b)
        print(f'  {i}. {a:6.1f} - {b:6.1f} s   {", ".join(nombres)}')
        cap.set(cv2.CAP_PROP_POS_MSEC, a * 1000)
        while True:
            ok, frame = cap.read()
            if not ok or cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0 > b:
                break
            salida.write(frame)
            escritos += 1

    salida.release()
    dur = escritos / fps
    print(f'\n{escritos} fotogramas ({dur:.0f} s) -> {args.salida}')

    if args.capturas:
        # Un fotograma por persona, tomado donde el sistema esta mas seguro:
        # es la captura que sirve para el informe.
        mejor = {}
        for r in filas:
            if r['identidad'] == DESCONOCIDO:
                continue
            s = float(r['score'])
            if s > mejor.get(r['identidad'], (0.0, 0.0))[0]:
                mejor[r['identidad']] = (s, float(r['tiempo_s']))
        carpeta = os.path.join(config.DIR_SALIDAS, 'capturas')
        os.makedirs(carpeta, exist_ok=True)
        for nombre, (s, t) in sorted(mejor.items()):
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, frame = cap.read()
            if ok:
                seguro = nombre.replace(' ', '_')
                escribir_imagen(os.path.join(carpeta, f'{seguro}.png'), frame)
        print(f'{len(mejor)} capturas -> {carpeta}')
    cap.release()


if __name__ == '__main__':
    main()
