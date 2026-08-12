# -*- coding: utf-8 -*-
"""FASE 2 - Matricula automatica del torso usando la identificacion facial.

La idea, y es lo que hace innecesario etiquetar a mano: mientras el rostro
confirma quien es alguien, se guarda su TORSO con esa etiqueta. Como ByteTrack
mantiene el mismo track_id mientras la persona sea visible, los torsos que esa
misma pista produce cuando la cara YA NO SIRVE -porque esta lejos, girada o de
espaldas- heredan la identidad que el rostro confirmo. Asi se obtiene ground
truth para la re-identificacion sin que nadie etiquete nada.

    con cara utilizable  ->  el rostro dice quien es  ->  torso MATRICULADO
    sin cara utilizable  ->  el rostro no puede       ->  torso de CONSULTA

Esa segunda situacion es exactamente la regla 2 de la lamina 9 del Ing.:
"rostro no visible o score bajo -> identidad por SVM de Re-ID".

No modifica nada de la fase 1: importa `predecir` y `GestorIdentidades` tal como
estan y solo los consulta.

Salida:
    datos/torsos/<video>/pista_XXXX/c_000.jpg   el rostro identificaba
                                   /s_000.jpg   el rostro no podia
    datos/torsos/<video>/torsos.csv             una fila por recorte

Uso:
    python src/preparar_torsos.py --video ../Videos/1.mov
    python src/preparar_torsos.py --video ../Videos/3.mov
"""
import argparse
import collections
import csv
import os
import shutil
import sys

import cv2
import joblib
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src import torso as tor
from src.detector import Detector
from src.ejecutar_video import predecir          # fase 1, sin modificar
from src.features import features_identificacion
from src.imagen_io import escribir as escribir_imagen
from src.orientation import alinear_rostro, rostro_utilizable, rostro_visible
from src.tracker import DESCONOCIDO, GestorIdentidades

MAX_POR_PISTA = 60          # por grupo (con cara / sin cara)
GRUPOS = ('con_cara', 'sin_cara')
PREFIJO = {'con_cara': 'c', 'sin_cara': 's'}


def _ranura(ocupadas, vistos, rng):
    """Muestreo de deposito: ranura donde escribir, o None si se descarta.

    Nunca quedarse con los primeros N de una secuencia ordenada: serian todos
    del mismo instante y a la misma distancia. Este error ya aparecio tres veces
    en la fase 1 y esta anotado como regla en CLAUDE.md.
    """
    if len(ocupadas) < MAX_POR_PISTA:
        return len(ocupadas)
    j = int(rng.integers(0, vistos))
    return j if j < MAX_POR_PISTA else None


def recorrer(video, nombre_video, det, modelo, protos, paso, rng):
    """Extrae torsos por pista y consolida la identidad que dicta el rostro."""
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f'No se pudo abrir {video}')
    base = os.path.join(config.DIR_TORSOS, nombre_video)
    if os.path.isdir(base):
        shutil.rmtree(base)                      # no mezclar dos pasadas
    os.makedirs(base, exist_ok=True)

    gestor = GestorIdentidades()
    pistas = collections.defaultdict(
        lambda: {'con_cara': {}, 'sin_cara': {},
                 'vistos': collections.Counter(),
                 'votos': collections.Counter()})
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        n += 1
        if n % paso:
            continue
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        vivos = []

        for (x1, y1, x2, y2, conf, tid) in det.personas_track(frame):
            if tid is None or (x2 - x1) * (y2 - y1) < config.AREA_MIN_PERSONA:
                continue
            x1, y1 = max(0, x1), max(0, y1)
            roi = frame[y1:y2, x1:x2]
            if roi.size == 0:
                continue
            vivos.append(tid)
            gestor.marcar_caja(tid, y2 - y1, y2)

            # --- fase 1 tal cual: la cara decide quien es ---
            caras = det.rostros(roi)
            de_frente = rostro_visible(caras, alto_persona=y2 - y1) is not None
            r_ident = rostro_utilizable(caras, alto_persona=y2 - y1)
            cara_ok = False
            if r_ident is not None:
                cara = alinear_rostro(roi, r_ident)
                if cara is not None and cara.size:
                    nom, sc = predecir(modelo, protos,
                                       features_identificacion(cara))
                    gestor.votar(tid, nom, sc)
                    cara_ok = nom != DESCONOCIDO
            nombre, _, _ = gestor.identidad(tid)
            if nombre != DESCONOCIDO:
                pistas[tid]['votos'][nombre] += 1

            # --- fase 2: el torso ---
            if not tor.torso_utilizable((x1, y1, x2, y2), frame.shape):
                continue
            recorte = tor.recortar(frame, (x1, y1, x2, y2))
            if recorte is None:
                continue

            p = pistas[tid]
            grupo = 'con_cara' if cara_ok else 'sin_cara'
            p['vistos'][grupo] += 1
            ranura = _ranura(p[grupo], p['vistos'][grupo], rng)
            if ranura is None:
                continue
            carpeta = os.path.join(base, f'pista_{tid:04d}')
            os.makedirs(carpeta, exist_ok=True)
            escribir_imagen(
                os.path.join(carpeta, f'{PREFIJO[grupo]}_{ranura:03d}.jpg'),
                cv2.resize(recorte, (config.TAM_TORSO[0] * 2,
                                     config.TAM_TORSO[1] * 2),
                           interpolation=cv2.INTER_AREA))
            p[grupo][ranura] = (n, round(t, 3), y2 - y1,
                                'frente' if de_frente else 'espaldas')

        gestor.olvidar(vivos)
        gestor.envejecer()
    cap.release()
    return pistas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video', required=True)
    ap.add_argument('--paso', type=int, default=6,
                    help='debe coincidir con el usado en la fase 1')
    ap.add_argument('--semilla', type=int, default=42)
    args = ap.parse_args()

    if not os.path.exists(config.MODELO_IDENT):
        raise SystemExit('Falta el modelo facial. Ejecuta entrenar_desde_video.py')
    d = joblib.load(config.MODELO_IDENT)
    modelo, protos = d['modelo'], d.get('prototipos')

    nombre_video = os.path.splitext(os.path.basename(args.video))[0]
    det = Detector()
    rng = np.random.default_rng(args.semilla)
    print(f'Recorriendo {args.video} (paso {args.paso})...')
    pistas = recorrer(args.video, nombre_video, det, modelo, protos,
                      args.paso, rng)

    base = os.path.join(config.DIR_TORSOS, nombre_video)
    ruta_csv = os.path.join(base, 'torsos.csv')
    cuenta = collections.Counter()
    por_persona = collections.defaultdict(collections.Counter)
    con_nombre = 0
    with open(ruta_csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['video', 'pista', 'archivo', 'grupo', 'vista', 'frame',
                    'tiempo_s', 'alto_persona', 'identidad'])
        for tid in sorted(pistas):
            p = pistas[tid]
            # La identidad de la pista es la que el ROSTRO confirmo mas veces.
            # Se exige mayoria y no un solo fotograma para que un error puntual
            # no contamine todos los torsos de la pista.
            ident = (p['votos'].most_common(1)[0][0] if p['votos']
                     else DESCONOCIDO)
            con_nombre += ident != DESCONOCIDO
            for grupo in GRUPOS:
                for ranura, (fr, t, alto, vista) in sorted(p[grupo].items()):
                    w.writerow([nombre_video, tid,
                                f'{PREFIJO[grupo]}_{ranura:03d}.jpg', grupo,
                                vista, fr, t, alto, ident])
                    cuenta[grupo] += 1
                    if ident != DESCONOCIDO:
                        por_persona[ident][grupo] += 1

    print(f'\npistas: {len(pistas)}   con identidad confirmada: {con_nombre}')
    print(f'torsos con cara utilizable (galeria) : {cuenta["con_cara"]}')
    print(f'torsos sin cara utilizable (consulta): {cuenta["sin_cara"]}')
    print(f'-> {ruta_csv}')

    if por_persona:
        print(f'\n{"persona":<24}{"galeria":>9}{"consulta":>10}')
        print('-' * 43)
        for nombre in sorted(por_persona):
            c = por_persona[nombre]
            print(f'{nombre:<24}{c["con_cara"]:>9}{c["sin_cara"]:>10}')


if __name__ == '__main__':
    main()
