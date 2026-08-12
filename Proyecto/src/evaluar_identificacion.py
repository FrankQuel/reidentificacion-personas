# -*- coding: utf-8 -*-
"""Mide la identificacion sobre los VIDEOS, que el modelo nunca vio.

El modelo se entreno solo con las fotos del Dataset. Los videos son conjunto de
prueba puro, asi que lo que salga aqui es el rendimiento real.

Que hace:
  1. Recorre cada video, sigue a las personas y recorta los rostros utilizables
     con el MISMO criterio que usara la inferencia (estricto).
  2. Predice cada rostro y consolida por pista, igual que hara el video.
  3. Guarda los recortes en datos/prueba/<video>/pista_XXXX/ y genera una hoja
     de contactos por video con la prediccion de cada pista.
  4. Escribe prediccion.csv para poder calcular metricas cuando se confirme
     quien es quien.

Uso:
    python src/evaluar_identificacion.py --carpeta ../Videos
    python src/evaluar_identificacion.py --video ../Videos/1.mov --paso 6
"""
import argparse
import collections
import csv
import glob
import os
import shutil
import sys

import cv2
import joblib
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.dataset import similitud_prototipo
from src.detector import Detector
from src.features import features_identificacion
from src.imagen_io import escribir as escribir_imagen
from src.orientation import alinear_rostro, rostro_utilizable

EXTS_VIDEO = ('*.mp4', '*.MP4', '*.mov', '*.MOV', '*.avi', '*.mkv')
MAX_ROSTROS_PISTA = 40
CARA = 84            # lado de cada rostro en la hoja de contactos
CARAS_FILA = 10


def cargar_modelo():
    if not os.path.exists(config.MODELO_IDENT):
        print('Falta el modelo. Ejecuta: python src/entrenar_identificacion.py')
        return None, None
    d = joblib.load(config.MODELO_IDENT)
    return d['modelo'], d.get('prototipos')


def predecir(modelo, protos, vector):
    """Identidad de UN rostro, con los tres filtros de rechazo.

    El SVM es cerrado: siempre reparte la probabilidad entre las personas que
    conoce, asi que a un desconocido le asignaria igual el nombre mas parecido.
    """
    probs = modelo.predict_proba([vector])[0]
    orden = np.argsort(-probs)
    score = float(probs[orden[0]])
    segundo = float(probs[orden[1]]) if len(orden) > 1 else 0.0
    nombre = modelo.classes_[orden[0]]
    sim = similitud_prototipo(modelo, protos, vector, nombre) if protos else 1.0

    acepta = (score >= config.UMBRAL_IDENT
              and (score - segundo) >= config.MARGEN_IDENT
              and sim >= config.UMBRAL_SIMILITUD_ROSTRO)
    return nombre, score, score - segundo, sim, acepta


def recorrer(video, det, modelo, protos, paso, rng=None):
    """Devuelve {track_id: {'rostros': [...], 'pred': [...], 't0','t1'}}.

    Los rostros se guardan por MUESTREO POR DEPOSITO, no los primeros N. Los
    primeros fotogramas de una pista son cuando la persona acaba de entrar y
    esta lejos: quedarse con esos descarta justo los rostros grandes, que
    aparecen cuando se acerca. Con deposito la muestra es uniforme sobre toda
    la pista sin tener que guardarla entera.
    """
    rng = rng or np.random.default_rng(42)
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        print('  no se pudo abrir')
        return {}
    pistas = collections.defaultdict(
        lambda: {'rostros': [], 'pred': [], 't0': None, 't1': None})
    n = 0
    total = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        n += 1
        if n % paso:
            continue
        if total and n % 900 == 0:
            print(f'    {100 * n / total:5.1f}%   pistas: {len(pistas)}', flush=True)
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0

        for (x1, y1, x2, y2, conf, tid) in det.personas_track(frame):
            if tid is None or (x2 - x1) * (y2 - y1) < config.AREA_MIN_PERSONA:
                continue
            roi = frame[max(0, y1):y2, max(0, x1):x2]
            if roi.size == 0:
                continue
            # criterio ESTRICTO: el mismo que decidira identificar en el video
            r = rostro_utilizable(det.rostros(roi), alto_persona=y2 - y1)
            if r is None:
                continue
            cara = alinear_rostro(roi, r)
            if cara is None or cara.size == 0:
                continue
            cara = cv2.resize(cara, config.TAM_ROSTRO,
                              interpolation=cv2.INTER_AREA)

            p = pistas[tid]
            p['t0'] = t if p['t0'] is None else p['t0']
            p['t1'] = t
            p['vistos'] = p.get('vistos', 0) + 1
            dato = (cara, predecir(modelo, protos,
                                   features_identificacion(cara))
                    + (r['caja'][2],))
            if len(p['rostros']) < MAX_ROSTROS_PISTA:
                p['rostros'].append(dato[0])
                p['pred'].append(dato[1])
            else:
                j = int(rng.integers(0, p['vistos']))
                if j < MAX_ROSTROS_PISTA:
                    p['rostros'][j], p['pred'][j] = dato
    cap.release()
    return pistas


def consolidar(pred):
    """Identidad de la pista por mayoria entre los rostros aceptados."""
    aceptados = [x for x in pred if x[4]]
    if not aceptados:
        return 'Desconocido', 0.0, 0.0
    cuenta = collections.Counter(x[0] for x in aceptados)
    nombre, apoyo = cuenta.most_common(1)[0]
    scores = [x[1] for x in aceptados if x[0] == nombre]
    return nombre, float(np.mean(scores)), apoyo / len(pred)


def hoja(pistas, nombre_video):
    filas = []
    for tid, p in sorted(pistas.items(), key=lambda kv: -len(kv[1]['rostros'])):
        nombre, score, consist = consolidar(p['pred'])
        idx = np.linspace(0, len(p['rostros']) - 1,
                          min(CARAS_FILA, len(p['rostros']))).astype(int)
        caras = [cv2.resize(p['rostros'][i], (CARA, CARA)) for i in idx]
        lienzo = np.zeros((CARA, CARA * CARAS_FILA, 3), np.uint8)
        for i, c in enumerate(caras):
            lienzo[:, i * CARA:(i + 1) * CARA] = c
            if not p['pred'][idx[i]][4]:      # rechazado por los filtros
                cv2.line(lienzo, (i * CARA, 0), ((i + 1) * CARA, CARA),
                         (0, 0, 200), 1)

        et = np.zeros((CARA, 250, 3), np.uint8)
        color = (0, 255, 255) if nombre != 'Desconocido' else (0, 120, 255)
        cv2.putText(et, f'pista {tid}', (5, 16), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (200, 200, 200), 1)
        cv2.putText(et, nombre[:22], (5, 38), cv2.FONT_HERSHEY_SIMPLEX,
                    0.48, color, 1)
        cv2.putText(et, f'score {score:.2f}  consist {consist:.0%}', (5, 58),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (170, 170, 170), 1)
        cv2.putText(et, f'{len(p["rostros"])} rostros  {p["t0"]:.0f}-{p["t1"]:.0f}s',
                    (5, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (140, 140, 140), 1)
        filas.append(cv2.hconcat([et, lienzo]))

    if not filas:
        return None
    ruta = os.path.join(config.DIR_SALIDAS, f'prueba_{nombre_video}.png')
    os.makedirs(config.DIR_SALIDAS, exist_ok=True)
    escribir_imagen(ruta, cv2.vconcat(filas))
    return ruta


def main():
    ap = argparse.ArgumentParser(
        description='Mide la identificacion sobre los videos.')
    fuente = ap.add_mutually_exclusive_group(required=True)
    fuente.add_argument('--carpeta')
    fuente.add_argument('--video', nargs='+')
    ap.add_argument('--paso', type=int, default=6,
                    help='analizar 1 de cada N fotogramas')
    ap.add_argument('--min-rostros', type=int, default=3,
                    help='ignorar pistas con menos rostros que esto')
    args = ap.parse_args()

    modelo, protos = cargar_modelo()
    if modelo is None:
        return

    if args.carpeta:
        videos = []
        for e in EXTS_VIDEO:
            videos.extend(glob.glob(os.path.join(args.carpeta, e)))
        videos = sorted(set(videos))
    else:
        videos = args.video
    if not videos:
        print('No se encontraron videos.')
        return

    if os.path.isdir(config.DIR_PRUEBA):
        shutil.rmtree(config.DIR_PRUEBA)
    det = Detector()
    rng = np.random.default_rng(42)
    registro = []
    print(f'{len(videos)} video(s) | {len(modelo.classes_)} identidades conocidas\n')

    for k, video in enumerate(videos, 1):
        nombre_video = os.path.splitext(os.path.basename(video))[0]
        print(f'[{k}/{len(videos)}] {os.path.basename(video)}')
        pistas = {t: p for t, p in recorrer(video, det, modelo, protos,
                                            args.paso, rng).items()
                  if len(p['rostros']) >= args.min_rostros}
        if not pistas:
            print('  sin pistas con rostro\n')
            continue

        print(f'  {"pista":>6}{"rostros":>9}{"aceptados":>11}{"prediccion":>22}'
              f'{"score":>8}{"consist":>9}')
        for tid, p in sorted(pistas.items(), key=lambda kv: -len(kv[1]['rostros'])):
            nombre, score, consist = consolidar(p['pred'])
            n_ok = sum(1 for x in p['pred'] if x[4])
            print(f'  {tid:>6}{len(p["rostros"]):>9}{n_ok:>11}'
                  f'{nombre[:20]:>22}{score:>8.2f}{consist:>8.0%}')

            carpeta = os.path.join(config.DIR_PRUEBA, nombre_video,
                                   f'pista_{tid:04d}')
            os.makedirs(carpeta, exist_ok=True)
            for i, cara in enumerate(p['rostros']):
                escribir_imagen(os.path.join(carpeta, f'{i:03d}.jpg'), cara)
            for i, (nm, sc, mg, sim, ok, lado) in enumerate(p['pred']):
                registro.append({
                    'video': nombre_video, 'pista': tid, 'rostro': i,
                    'prediccion': nm, 'score': round(sc, 4),
                    'margen': round(mg, 4), 'similitud': round(sim, 4),
                    'aceptado': int(ok), 'lado_px': lado,
                    'identidad_real': ''})

        r = hoja(pistas, nombre_video)
        if r:
            print('  hoja ->', r)
        print()

    if registro:
        ruta = os.path.join(config.DIR_SALIDAS, 'prediccion.csv')
        with open(ruta, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(registro[0].keys()))
            w.writeheader()
            w.writerows(registro)
        print(f'{len(registro)} rostros -> {ruta}')
        aceptados = sum(x['aceptado'] for x in registro)
        print(f'aceptados por los filtros: {aceptados} '
              f'({aceptados / len(registro):.0%})')
        print('\nPara medir el acierto hay que rellenar la columna '
              'identidad_real del CSV,\no confirmar las predicciones sobre las '
              'hojas de contactos.')


if __name__ == '__main__':
    main()
