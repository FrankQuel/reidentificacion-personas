# -*- coding: utf-8 -*-
"""FASE 2 - Consulta el modelo de torso sobre un video SIN ground truth.

Cuando un video no tiene ni una sola confirmacion facial -el caso del video 2-
no hay forma de matricular ni de medir automaticamente. Lo unico honesto es
enseniar que propone el sistema para cada pista y que una persona lo verifique,
igual que se hizo con los rostros en la fase 1.

Reaprovecha las cajas ya guardadas en la traza, asi que no vuelve a pasar YOLO.
Genera una hoja: una fila por pista, con sus torsos y el nombre propuesto.

Uso:
    python src/consultar_torsos.py --csv salidas/completo_v2.csv \
        --video ../Videos/2.MOV --min-frames 40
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
from src import torso as tor
from src.dataset import similitud_prototipo
from src.features_torso import features_reid
from src.imagen_io import escribir as escribir_imagen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', required=True, help='traza con las cajas')
    ap.add_argument('--video', required=True)
    ap.add_argument('--min-frames', type=int, default=40,
                    help='pistas mas cortas se ignoran')
    ap.add_argument('--n', type=int, default=8, help='torsos por pista')
    ap.add_argument('--salida', default='pistas_torso.png')
    ap.add_argument('--semilla', type=int, default=11)
    args = ap.parse_args()

    d = joblib.load(config.MODELO_REID)
    modelo, protos = d['modelo'], d.get('prototipos')
    cuales = d['descriptores']
    print(f'Modelo de torso: {"+".join(cuales)}, '
          f'{len(modelo.classes_)} identidades, galeria video {d["galeria"]}')

    with open(args.csv, encoding='utf-8') as f:
        filas = list(csv.DictReader(f))
    por_pista = collections.defaultdict(list)
    for r in filas:
        por_pista[int(r['pista'])].append(r)
    pistas = {t: rs for t, rs in por_pista.items() if len(rs) >= args.min_frames}
    print(f'{len(pistas)} pistas con al menos {args.min_frames} fotogramas')

    # Se eligen fotogramas al azar dentro de la pista, no los primeros.
    rng = np.random.default_rng(args.semilla)
    quiero = collections.defaultdict(dict)
    for t, rs in pistas.items():
        idx = rng.choice(len(rs), min(args.n, len(rs)), replace=False)
        for i in sorted(idx):
            quiero[int(rs[i]['frame'])][t] = rs[i]

    cap = cv2.VideoCapture(args.video)
    recortes = collections.defaultdict(list)
    n = 0
    objetivo = max(quiero) if quiero else 0
    while n < objetivo:
        ok, frame = cap.read()
        if not ok:
            break
        n += 1
        for t, r in quiero.get(n, {}).items():
            caja = (max(0, int(r['x1'])), max(0, int(r['y1'])),
                    int(r['x2']), int(r['y2']))
            if not tor.torso_utilizable(caja, frame.shape):
                continue
            im = tor.recortar(frame, caja)
            if im is not None:
                recortes[t].append(im)
    cap.release()

    lado_w, lado_h = 64, 128
    lineas, resumen = [], []
    for t in sorted(recortes):
        ims = recortes[t]
        if not ims:
            continue
        X = np.array([features_reid(im, cuales) for im in ims])
        probs = modelo.predict_proba(X).mean(axis=0)
        orden = np.argsort(-probs)
        clase = modelo.classes_[orden[0]]
        p1, p2 = float(probs[orden[0]]), float(probs[orden[1]])
        sim = float(np.mean([similitud_prototipo(modelo, protos, x, clase)
                             for x in X])) if protos else 1.0
        acepta = (p1 >= config.UMBRAL_REID
                  and (p1 - p2) >= config.MARGEN_REID
                  and sim >= config.UMBRAL_SIMILITUD_TORSO)
        resumen.append((t, clase, p1, p1 - p2, sim, acepta, len(ims)))

        celdas = [cv2.resize(im, (lado_w, lado_h)) for im in ims[:args.n]]
        while len(celdas) < args.n:
            celdas.append(np.zeros((lado_h, lado_w, 3), np.uint8))
        etiq = np.zeros((lado_h, 260, 3), np.uint8)
        col = (0, 255, 0) if acepta else (120, 120, 120)
        cv2.putText(etiq, f'pista {t}', (6, 24), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1)
        cv2.putText(etiq, clase[:22] if acepta else 'Desconocido', (6, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1)
        cv2.putText(etiq, f'mejor {clase[:16]}', (6, 74),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, (170, 170, 170), 1)
        cv2.putText(etiq, f'p={p1:.2f} margen={p1 - p2:.2f}', (6, 94),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, (170, 170, 170), 1)
        cv2.putText(etiq, f'simil={sim:.2f}', (6, 112),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, (170, 170, 170), 1)
        lineas.append(cv2.hconcat([etiq] + celdas))

    print(f'\n{"pista":>7}{"mejor candidato":>22}{"prob":>7}{"margen":>8}'
          f'{"simil":>7}{"acepta":>9}{"torsos":>8}')
    print('-' * 68)
    for t, c, p, m, s, a, k in resumen:
        print(f'{t:>7}{c:>22}{p:>7.2f}{m:>8.2f}{s:>7.2f}'
              f'{"SI" if a else "no":>9}{k:>8}')
    n_ok = sum(1 for r in resumen if r[5])
    print(f'\naceptadas: {n_ok}/{len(resumen)} pistas')

    if lineas:
        cab = np.zeros((36, lineas[0].shape[1], 3), np.uint8)
        cv2.putText(cab, f'CONSULTA DE TORSO - {os.path.basename(args.video)}'
                         f'  (verde = el sistema se atreve)', (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        ruta = os.path.join(config.DIR_SALIDAS, args.salida)
        os.makedirs(config.DIR_SALIDAS, exist_ok=True)
        escribir_imagen(ruta, cv2.vconcat([cab] + lineas))
        print(f'-> {ruta}')


if __name__ == '__main__':
    main()
