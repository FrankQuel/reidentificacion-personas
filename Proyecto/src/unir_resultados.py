# -*- coding: utf-8 -*-
"""Une los cuatro videos anotados en uno solo, con rotulos entre ellos.

Por defecto NO concatena los cuatro enteros -serian veinte minutos y casi un
giga- sino los TRAMOS donde el sistema esta reconociendo a alguien, leidos de
cada traza. El resultado es un unico video de unos cinco minutos donde se ve
todo lo que hay que ver.

Los cuatro videos no se procesan como una sola secuencia a proposito: ByteTrack
reinicia su contador en cada uno y las identidades de pista son independientes.
Unir los FOTOGRAMAS antes de procesar haria que el seguidor intentase enlazar a
una persona que sale del video 1 con otra que entra en el 2, lo cual es falso.
Se procesa cada camara por separado y se concatena el RESULTADO.

Uso:
    python src/unir_resultados.py
    python src/unir_resultados.py --completos          # los cuatro enteros
    python src/unir_resultados.py --salida salidas/demo_final.mp4
"""
import argparse
import collections
import csv
import os
import sys

import cv2
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.resumen_video import tramos

DESCONOCIDO = 'Desconocido'

# (video, mp4 anotado, csv de traza, rotulo)
PARTES = [
    ('1', 'completo_v1.mp4', 'completo_v1.csv',
     'VIDEO 1  -  de frente  -  matricula facial (esta en la galeria)'),
    ('2', 'completo_v2.mp4', 'completo_v2.csv',
     'VIDEO 2  -  de espaldas  -  galeria dorsal (esta en la galeria)'),
    ('3', 'completo_v3.mp4', 'completo_v3.csv',
     'VIDEO 3  -  de frente  -  PRUEBA de identificacion facial'),
    ('4', 'completo_v4.mp4', 'completo_v4.csv',
     'VIDEO 4  -  de espaldas  -  PRUEBA de re-identificacion'),
]


def rotulo(texto, ancho, alto, segundos, fps):
    """Cartel intermedio, para que se vea donde empieza cada camara."""
    lienzo = np.zeros((alto, ancho, 3), np.uint8)
    lienzo[:] = (20, 20, 20)
    (tw, th), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 2)
    cv2.putText(lienzo, texto, ((ancho - tw) // 2, (alto + th) // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (240, 240, 240), 2)
    cv2.line(lienzo, ((ancho - tw) // 2, (alto + th) // 2 + 24),
             ((ancho + tw) // 2, (alto + th) // 2 + 24), (0, 170, 255), 3)
    return [lienzo] * int(segundos * fps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--salida', default='salidas/sistema_completo.mp4')
    ap.add_argument('--completos', action='store_true',
                    help='concatena los cuatro videos enteros')
    ap.add_argument('--margen', type=float, default=2.0)
    ap.add_argument('--rotulo', type=float, default=2.5,
                    help='segundos de cartel entre videos')
    args = ap.parse_args()

    disponibles = []
    for video, mp4, traza, texto in PARTES:
        rm = os.path.join(config.DIR_SALIDAS, mp4)
        rt = os.path.join(config.DIR_SALIDAS, traza)
        if os.path.exists(rm) and os.path.exists(rt):
            disponibles.append((video, rm, rt, texto))
        else:
            print(f'  falta {mp4} o {traza}: el video {video} se omite')
    if not disponibles:
        raise SystemExit('No hay ningun video anotado. Ejecuta '
                         'ejecutar_completo.py --guardar para cada uno.')

    primero = cv2.VideoCapture(disponibles[0][1])
    fps = primero.get(cv2.CAP_PROP_FPS) or 10.0
    ancho = int(primero.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto = int(primero.get(cv2.CAP_PROP_FRAME_HEIGHT))
    primero.release()

    os.makedirs(os.path.dirname(os.path.abspath(args.salida)), exist_ok=True)
    salida = cv2.VideoWriter(args.salida, cv2.VideoWriter_fourcc(*'mp4v'),
                             fps, (ancho, alto))
    total = 0
    for video, mp4, traza, texto in disponibles:
        for f in rotulo(texto, ancho, alto, args.rotulo, fps):
            salida.write(f)
            total += 1

        cap = cv2.VideoCapture(mp4)
        if args.completos:
            intervalos = [[0.0, 1e9]]
        else:
            with open(traza, encoding='utf-8') as f:
                intervalos = tramos(list(csv.DictReader(f)), args.margen)
            if not intervalos:
                print(f'  video {video}: sin identificaciones, se copia entero')
                intervalos = [[0.0, 1e9]]

        escritos = 0
        for a, b in intervalos:
            cap.set(cv2.CAP_PROP_POS_MSEC, a * 1000)
            while True:
                ok, frame = cap.read()
                if not ok or cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0 > b:
                    break
                salida.write(frame)
                escritos += 1
        cap.release()
        total += escritos
        print(f'  video {video}: {len(intervalos)} tramo(s), '
              f'{escritos} fotogramas ({escritos / fps:.0f} s)')

    salida.release()
    tam = os.path.getsize(args.salida) / (1024 ** 2)
    print(f'\n{total} fotogramas ({total / fps / 60:.1f} min, {tam:.0f} MB) '
          f'-> {args.salida}')


if __name__ == '__main__':
    main()
