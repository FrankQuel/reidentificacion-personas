# -*- coding: utf-8 -*-
"""Muestra TODOS los rostros de una pista, numerados y en orden temporal.

Sirve para verificar que una pista corresponde a una sola persona antes de
etiquetarla. Si ByteTrack salto de un individuo a otro a mitad de recorrido, se
ve como un corte claro entre dos numeros consecutivos.

Uso:
    python src/ver_pista.py --video 1 --pista 2      # una pista
    python src/ver_pista.py --video 1 --todas        # todas las del video
    python src/ver_pista.py --video 1 --pista 2 --cols 10
"""
import argparse
import csv
import glob
import os
import sys

import cv2
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.imagen_io import escribir as escribir_imagen
from src.imagen_io import leer as leer_imagen

CSV_PRED = os.path.join(config.DIR_SALIDAS, 'prediccion.csv')


def datos_pista(video, pista):
    """Medidas por rostro que dejo evaluar_identificacion.py, si existen."""
    if not os.path.exists(CSV_PRED):
        return {}
    with open(CSV_PRED, encoding='utf-8') as f:
        return {int(x['rostro']): x for x in csv.DictReader(f)
                if x['video'] == str(video) and int(x['pista']) == pista}


def hoja_completa(video, pista, lado=150, cols=8):
    carpeta = os.path.join(config.DIR_PRUEBA, str(video), f'pista_{pista:04d}')
    rutas = sorted(glob.glob(os.path.join(carpeta, '*.jpg')))
    if not rutas:
        print(f'No hay rostros en {carpeta}')
        return None

    info = datos_pista(video, pista)
    celdas = []
    for i, ruta in enumerate(rutas):
        im = leer_imagen(ruta)
        if im is None:
            continue
        im = cv2.resize(im, (lado, lado))
        cv2.rectangle(im, (0, lado - 30), (lado, lado), (0, 0, 0), -1)
        cv2.putText(im, f'#{i + 1}', (5, lado - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
        x = info.get(i)
        if x:
            cv2.putText(im, f'{x["lado_px"]}px', (int(lado * 0.35), lado - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (170, 170, 170), 1)
        cv2.rectangle(im, (0, 0), (lado - 1, lado - 1), (70, 70, 70), 1)
        celdas.append(im)

    filas = []
    for k in range(0, len(celdas), cols):
        fila = celdas[k:k + cols]
        while len(fila) < cols:
            fila.append(np.zeros((lado, lado, 3), np.uint8))
        filas.append(cv2.hconcat(fila))

    cab = np.zeros((40, cols * lado, 3), np.uint8)
    cv2.putText(cab, f'VIDEO {video} - PISTA {pista} - los {len(celdas)} '
                     'rostros, en orden temporal',
                (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)

    ruta = os.path.join(config.DIR_SALIDAS,
                        f'pista_v{video}_{pista}_completa.png')
    os.makedirs(config.DIR_SALIDAS, exist_ok=True)
    escribir_imagen(ruta, cv2.vconcat([cab] + filas))
    print(f'pista {pista} del video {video}: {len(celdas)} rostros -> {ruta}')
    return ruta


def main():
    ap = argparse.ArgumentParser(
        description='Muestra todos los rostros de una pista.')
    ap.add_argument('--video', required=True)
    ap.add_argument('--pista', type=int,
                    help='numero de pista; omitir si se usa --todas')
    ap.add_argument('--todas', action='store_true',
                    help='genera la hoja de TODAS las pistas del video')
    ap.add_argument('--lado', type=int, default=150)
    ap.add_argument('--cols', type=int, default=8)
    args = ap.parse_args()

    if args.todas:
        base = os.path.join(config.DIR_PRUEBA, str(args.video))
        if not os.path.isdir(base):
            print('No existe', base)
            return
        # de mayor a menor numero de rostros: las pistas largas son las que
        # de verdad aportan al entrenamiento
        pistas = sorted(
            (int(d.split('_')[1]) for d in os.listdir(base)
             if d.startswith('pista_')),
            key=lambda t: -len(glob.glob(os.path.join(
                base, f'pista_{t:04d}', '*.jpg'))))
        for t in pistas:
            hoja_completa(args.video, t, args.lado, args.cols)
        print(f'\n{len(pistas)} hojas generadas en {config.DIR_SALIDAS}')
    elif args.pista is not None:
        hoja_completa(args.video, args.pista, args.lado, args.cols)
    else:
        ap.error('indica --pista N o --todas')


if __name__ == '__main__':
    main()
