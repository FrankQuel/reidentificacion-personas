# -*- coding: utf-8 -*-
"""FASE 2 - Calibra la consolidacion por pista sin volver a pasar el video.

Reaprovecha los torsos ya cosechados: se reproducen en orden temporal por
pista, se clasifican una sola vez y luego se simula la votacion con distintos
parametros. Asi se pueden comparar veinte combinaciones en el tiempo que costaria
una sola pasada de video.

OJO con la aproximacion: los torsos guardados son un MUESTREO de la pista (hasta
60 por grupo), asi que la ventana de votos cubre mas tiempo real que en la
ejecucion. Sirve para ordenar los parametros entre si, no para predecir la cifra
exacta. El ganador hay que confirmarlo con una pasada de verdad.

Uso:
    python src/calibrar_votacion.py --video 4
"""
import argparse
import collections
import csv
import itertools
import os
import sys

import joblib
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.dataset import similitud_prototipo
from src.features_torso import features_reid
from src.imagen_io import leer as leer_imagen
from src.tracker import DESCONOCIDO
from src.tracker_reid import CorrectorSesgo


def predicciones(video, modelo, protos, cuales):
    """{pista: [(nombre, score) en orden temporal]} con los tres filtros."""
    base = os.path.join(config.DIR_TORSOS, str(video))
    with open(os.path.join(base, 'torsos.csv'), encoding='utf-8') as f:
        filas = sorted(csv.DictReader(f), key=lambda r: int(r['frame']))

    porpista = collections.defaultdict(list)
    X, refs = [], []
    for r in filas:
        im = leer_imagen(os.path.join(
            base, f'pista_{int(r["pista"]):04d}', r['archivo']))
        if im is None:
            continue
        X.append(features_reid(im, cuales))
        refs.append(int(r['pista']))
    if not X:
        return porpista
    X = np.array(X)

    probs = modelo.predict_proba(X)
    if config.CORREGIR_SESGO_REID:
        # Misma correccion que aplica ejecutar_completo. Sin ella la simulacion
        # dejaria de corresponderse con lo que hace el sistema de verdad.
        corrector = CorrectorSesgo(len(modelo.classes_))
        probs = np.array([corrector(p) for p in probs])
    orden = np.argsort(-probs, axis=1)
    p1 = probs[np.arange(len(X)), orden[:, 0]]
    p2 = probs[np.arange(len(X)), orden[:, 1]]
    nombres = modelo.classes_[orden[:, 0]]
    sims = (np.array([similitud_prototipo(modelo, protos, x, n)
                      for x, n in zip(X, nombres)])
            if protos else np.ones(len(X)))
    ok = ((p1 >= config.UMBRAL_REID) & ((p1 - p2) >= config.MARGEN_REID)
          & (sims >= config.UMBRAL_SIMILITUD_TORSO))
    for t, n, s, acepta in zip(refs, nombres, p1, ok):
        porpista[t].append((n if acepta else DESCONOCIDO, float(s)))
    return porpista


def consolidar(secuencia, ventana, min_nombrados, consistencia, suelta):
    """Nombre final de la pista simulando la votacion fotograma a fotograma."""
    from collections import deque
    hist = deque(maxlen=ventana)
    confirmado = None
    ultimo = DESCONOCIDO
    nombrados_totales = 0
    for nombre, score in secuencia:
        hist.append((nombre, score))
        conocidos = [(n, s) for n, s in hist if n != DESCONOCIDO]
        salida = DESCONOCIDO
        if conocidos:
            puntajes = collections.defaultdict(float)
            for n, s in conocidos:
                puntajes[n] += s
            gana = max(puntajes, key=puntajes.get)
            apoyo = [s for n, s in conocidos if n == gana]
            if (len(apoyo) >= min_nombrados
                    and len(apoyo) / len(conocidos) >= consistencia):
                confirmado = gana
                salida = gana
        if salida == DESCONOCIDO and confirmado is not None:
            apoyo = [s for n, s in conocidos if n == confirmado]
            if not conocidos or len(apoyo) / len(conocidos) >= suelta:
                salida = confirmado
            else:
                confirmado = None
        ultimo = salida
        nombrados_totales += salida != DESCONOCIDO
    return ultimo, nombrados_totales / max(1, len(secuencia))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video', required=True)
    args = ap.parse_args()

    d = joblib.load(config.MODELO_REID)
    modelo, protos, cuales = d['modelo'], d.get('prototipos'), d['descriptores']
    print(f'Modelo: {"+".join(cuales)}, galeria video {d["galeria"]}')

    ruta_gt = os.path.join(config.DIR_DATOS, f'etiquetas_torso_{args.video}.csv')
    with open(ruta_gt, encoding='utf-8') as f:
        gt = {int(r['pista']): (DESCONOCIDO
                                if r['identidad'].strip().upper() == 'DESCONOCIDO'
                                else r['identidad'].strip())
              for r in csv.DictReader(f) if r['identidad'].strip()}

    print(f'clasificando torsos del video {args.video}...')
    porpista = predicciones(args.video, modelo, protos, cuales)
    print(f'{len(porpista)} pistas, {len(gt)} con etiqueta\n')

    print(f'{"ventana":>8}{"min.nom":>9}{"consist":>9}{"suelta":>8}'
          f'{"correctas":>11}{"erroneas":>10}{"sin nombre":>12}'
          f'{"ajenas OK":>11}{"cobertura":>11}')
    print('-' * 89)
    mejor = None
    for ventana, minnom, cons, suelta in itertools.product(
            (20, 30), (3, 5, 8, 12), (0.60, 0.75), (0.35,)):
        ok = mal = mudo = aj_ok = aj_mal = 0
        cobs = []
        for t, sec in porpista.items():
            if t not in gt:
                continue
            final, cob = consolidar(sec, ventana, minnom, cons, suelta)
            if gt[t] == DESCONOCIDO:
                aj_ok += final == DESCONOCIDO
                aj_mal += final != DESCONOCIDO
                continue
            if final == DESCONOCIDO:
                mudo += 1
            elif final == gt[t]:
                ok += 1
                cobs.append(cob)
            else:
                mal += 1
        cob_media = float(np.mean(cobs)) if cobs else 0.0
        print(f'{ventana:>8}{minnom:>9}{cons:>9.2f}{suelta:>8.2f}'
              f'{ok:>11}{mal:>10}{mudo:>12}'
              f'{aj_ok:>7}/{aj_ok + aj_mal:<3}{cob_media:>11.0%}')
        # Se prioriza no equivocarse: un nombre erroneo acusa a quien no es.
        puntos = ok - 2 * mal - 2 * aj_mal
        if mejor is None or puntos > mejor[0]:
            mejor = (puntos, ventana, minnom, cons, suelta)

    print(f'\nMejor: ventana={mejor[1]}  votos_nombrados_min={mejor[2]}  '
          f'consistencia={mejor[3]}  suelta={mejor[4]}')
    print('Confirmar con una pasada real: el muestreo de torsos hace que la '
          'ventana cubra mas tiempo del que cubrira en ejecucion.')


if __name__ == '__main__':
    main()
