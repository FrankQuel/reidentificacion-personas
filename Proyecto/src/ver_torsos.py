# -*- coding: utf-8 -*-
"""FASE 2 - Hoja de contactos de los torsos matriculados, una fila por persona.

Sirve para dos cosas antes de entrenar nada: comprobar que el recorte cae de
verdad sobre el torso y no sobre la cara o el suelo, y ver de un vistazo que
personas van a confundirse -si dos filas se parecen a simple vista, el
descriptor tampoco las va a separar-.

Uso:
    python src/ver_torsos.py --video 1
    python src/ver_torsos.py --video 1 --grupo sin_cara --n 12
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
from src.imagen_io import escribir as escribir_imagen
from src.imagen_io import leer as leer_imagen
from src.tracker import DESCONOCIDO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video', required=True)
    ap.add_argument('--grupo', default='con_cara',
                    choices=['con_cara', 'sin_cara', 'ambos'])
    ap.add_argument('--n', type=int, default=10, help='torsos por persona')
    ap.add_argument('--ancho', type=int, default=64)
    ap.add_argument('--semilla', type=int, default=7)
    args = ap.parse_args()

    base = os.path.join(config.DIR_TORSOS, str(args.video))
    with open(os.path.join(base, 'torsos.csv'), encoding='utf-8') as f:
        filas = [r for r in csv.DictReader(f) if r['identidad'] != DESCONOCIDO
                 and (args.grupo == 'ambos' or r['grupo'] == args.grupo)]
    if not filas:
        raise SystemExit('No hay torsos matriculados con ese filtro.')

    por_persona = collections.defaultdict(list)
    for r in filas:
        por_persona[r['identidad']].append(r)

    # Muestreo aleatorio, no los primeros: los primeros de una pista son todos
    # del mismo instante y a la misma distancia.
    rng = np.random.default_rng(args.semilla)
    alto = args.ancho * 2
    etiqueta_px = 160
    lineas = []
    for nombre in sorted(por_persona):
        rs = por_persona[nombre]
        idx = rng.choice(len(rs), min(args.n, len(rs)), replace=False)
        celdas = []
        for i in sorted(idx):
            r = rs[i]
            im = leer_imagen(os.path.join(
                base, f'pista_{int(r["pista"]):04d}', r['archivo']))
            if im is None:
                continue
            celdas.append(cv2.resize(im, (args.ancho, alto)))
        while len(celdas) < args.n:
            celdas.append(np.zeros((alto, args.ancho, 3), np.uint8))

        etiq = np.zeros((alto, etiqueta_px, 3), np.uint8)
        cv2.putText(etiq, nombre[:20], (6, alto // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
        cv2.putText(etiq, f'{len(rs)} torsos', (6, alto // 2 + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, (150, 150, 150), 1)
        lineas.append(cv2.hconcat([etiq] + celdas))

    ancho_total = lineas[0].shape[1]
    cab = np.zeros((36, ancho_total, 3), np.uint8)
    cv2.putText(cab, f'TORSOS video {args.video} - grupo {args.grupo}',
                (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    ruta = os.path.join(config.DIR_SALIDAS,
                        f'torsos_v{args.video}_{args.grupo}.png')
    os.makedirs(config.DIR_SALIDAS, exist_ok=True)
    escribir_imagen(ruta, cv2.vconcat([cab] + lineas))
    print(f'{len(por_persona)} personas -> {ruta}')


if __name__ == '__main__':
    main()
