# -*- coding: utf-8 -*-
"""FASE 2 - Hojas para etiquetar a mano las pistas de un video sin rostros.

En los videos 2 y 4 la gente camina de espaldas y no hay ni una confirmacion
facial, asi que la matricula automatica no puede actuar. El etiquetado manual no
es un parche del proyecto: es como se construyen Market-1501, DukeMTMC y CUHK03,
y como trabajan las tesis de la ESPE, que graban a un grupo reducido y conocido.

Genera dos cosas:
  salidas/etiquetar_v<video>_NN.png   hojas con los torsos de cada pista
  datos/etiquetas_torso_<video>.csv   plantilla con una fila por pista

Se rellena la columna `identidad` de la plantilla con el nombre exacto tal como
aparece en el Dataset, o DESCONOCIDO si es alguien de paso. Luego:

    python src/aplicar_etiquetas_torso.py --video 2

Uso:
    python src/etiquetar_torsos.py --video 2
    python src/etiquetar_torsos.py --video 4 --min-torsos 12 --por-hoja 5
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video', required=True)
    ap.add_argument('--min-torsos', type=int, default=10,
                    help='pistas con menos recortes se ignoran')
    ap.add_argument('--n', type=int, default=10, help='torsos por pista')
    ap.add_argument('--por-hoja', type=int, default=6, help='pistas por hoja')
    ap.add_argument('--ancho', type=int, default=110)
    ap.add_argument('--semilla', type=int, default=5)
    args = ap.parse_args()

    base = os.path.join(config.DIR_TORSOS, str(args.video))
    ruta = os.path.join(base, 'torsos.csv')
    if not os.path.exists(ruta):
        raise SystemExit(f'Falta {ruta}. Ejecuta preparar_torsos.py primero.')
    with open(ruta, encoding='utf-8') as f:
        filas = list(csv.DictReader(f))

    por_pista = collections.defaultdict(list)
    for r in filas:
        por_pista[int(r['pista'])].append(r)
    pistas = {t: rs for t, rs in por_pista.items()
              if len(rs) >= args.min_torsos}
    if not pistas:
        raise SystemExit('Ninguna pista alcanza el minimo de recortes.')
    print(f'{len(pistas)} pistas con al menos {args.min_torsos} torsos '
          f'(de {len(por_pista)} en total)')

    rng = np.random.default_rng(args.semilla)
    alto = args.ancho * 2
    etiqueta_px = 200
    lineas = []
    orden = sorted(pistas, key=lambda t: -len(pistas[t]))
    for t in orden:
        rs = pistas[t]
        # Muestreo aleatorio a lo largo de toda la pista: los primeros N serian
        # del mismo instante y no dejarian ver como cambia la persona.
        idx = sorted(rng.choice(len(rs), min(args.n, len(rs)), replace=False))
        celdas = []
        for i in idx:
            im = leer_imagen(os.path.join(
                base, f'pista_{t:04d}', rs[i]['archivo']))
            if im is not None:
                celdas.append(cv2.resize(im, (args.ancho, alto)))
        while len(celdas) < args.n:
            celdas.append(np.zeros((alto, args.ancho, 3), np.uint8))

        etiq = np.zeros((alto, etiqueta_px, 3), np.uint8)
        cv2.putText(etiq, f'PISTA {t}', (10, 40), cv2.FONT_HERSHEY_SIMPLEX,
                    0.85, (0, 255, 255), 2)
        cv2.putText(etiq, f'{len(rs)} torsos', (10, 72),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
        t0 = min(float(r['tiempo_s']) for r in rs)
        t1 = max(float(r['tiempo_s']) for r in rs)
        cv2.putText(etiq, f't {t0:.0f}-{t1:.0f} s', (10, 96),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
        vistas = collections.Counter(r['vista'] for r in rs)
        cv2.putText(etiq, f'espaldas {vistas["espaldas"]}', (10, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)
        lineas.append(cv2.hconcat([etiq] + celdas))

    os.makedirs(config.DIR_SALIDAS, exist_ok=True)
    hojas = 0
    for k in range(0, len(lineas), args.por_hoja):
        grupo = lineas[k:k + args.por_hoja]
        cab = np.zeros((44, grupo[0].shape[1], 3), np.uint8)
        cv2.putText(cab, f'ETIQUETAR - video {args.video} - hoja '
                         f'{k // args.por_hoja + 1}', (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        salida = os.path.join(
            config.DIR_SALIDAS,
            f'etiquetar_v{args.video}_{k // args.por_hoja + 1:02d}.png')
        escribir_imagen(salida, cv2.vconcat([cab] + grupo))
        hojas += 1
    print(f'{hojas} hojas -> {config.DIR_SALIDAS}')

    plantilla = os.path.join(config.DIR_DATOS,
                             f'etiquetas_torso_{args.video}.csv')
    if os.path.exists(plantilla):
        print(f'\nYa existe {plantilla}, no se sobrescribe.')
        return
    os.makedirs(config.DIR_DATOS, exist_ok=True)
    with open(plantilla, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['video', 'pista', 'identidad', 'n_torsos'])
        for t in orden:
            w.writerow([args.video, t, '', len(pistas[t])])
    print(f'Plantilla -> {plantilla}')
    print('Rellena la columna `identidad` con el nombre exacto del Dataset '
          '(o DESCONOCIDO).')


if __name__ == '__main__':
    main()
