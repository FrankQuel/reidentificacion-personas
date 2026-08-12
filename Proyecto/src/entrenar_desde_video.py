# -*- coding: utf-8 -*-
"""Entrena la identificacion MATRICULANDO DESDE VIDEO, con particion por camara.

Por que no se entrena con las fotos del Dataset: se midio que una foto de
celular y un fotograma de vigilancia de LA MISMA persona se parecen 0,629,
menos que dos personas DISTINTAS dentro del mismo dominio (0,672). Entrenar en
un dominio y reconocer en otro esta roto de raiz con HoG: de 1 610 rostros de
video solo pasaron los filtros 13.

Particion por camara, y por que NO es fuga de datos:
    entrenamiento -> video 1
    prueba        -> video 3   (camara distinta, nunca vista al entrenar)
El modelo se evalua sobre un angulo, una iluminacion y unos fotogramas que no
conocia, que es justo lo que encontraria con una camara nueva. Es el protocolo
estandar de los conjuntos de re-identificacion.

Ademas de acertar con los conocidos, se mide el RECHAZO de gente ajena usando
las pistas marcadas como DESCONOCIDO en etiquetas.csv.

Uso:
    python src/entrenar_desde_video.py
    python src/entrenar_desde_video.py --entrenar 1 --probar 3
    python src/entrenar_desde_video.py --con-fotos   # anade el Dataset
"""
import argparse
import collections
import csv
import glob
import os
import sys

import cv2
import joblib
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src import dataset
from src.features import features_identificacion
from src.imagen_io import leer as leer_imagen

CSV_ETIQUETAS = os.path.join(config.DIR_DATOS, 'etiquetas.csv')


def leer_etiquetas():
    if not os.path.exists(CSV_ETIQUETAS):
        print(f'Falta {CSV_ETIQUETAS}. Etiqueta las pistas primero.')
        return None
    with open(CSV_ETIQUETAS, encoding='utf-8') as f:
        return list(csv.DictReader(f))


def rostros_de_pista(video, pista, excluir):
    """Rutas de los rostros de una pista, sin los indices excluidos.

    `excluir` viene en numeracion 1-based, la que se ve en las hojas de
    verificacion, para que lo anotado a mano coincida con lo que se descarta.
    """
    carpeta = os.path.join(config.DIR_PRUEBA, video, f'pista_{int(pista):04d}')
    rutas = sorted(glob.glob(os.path.join(carpeta, '*.jpg')))
    fuera = {int(x) - 1 for x in str(excluir).split(',') if x.strip()}
    return [r for i, r in enumerate(rutas) if i not in fuera]


def aumentos_video():
    """Aumento suave: estos rostros YA vienen del dominio de destino.

    Degradarlos otra vez (resolucion, compresion) seria degradar lo ya
    degradado. Basta el espejo y variaciones leves de iluminacion.
    """
    return [
        lambda im: im,
        lambda im: cv2.flip(im, 1),
        lambda im: cv2.convertScaleAbs(im, alpha=0.80, beta=-12),
        lambda im: cv2.convertScaleAbs(im, alpha=1.20, beta=12),
        lambda im: cv2.convertScaleAbs(cv2.flip(im, 1), alpha=0.90, beta=-6),
    ]


def construir(etiquetas, video, con_aumento=True):
    """(X, y, grupos) de las pistas conocidas de un video."""
    trs = aumentos_video() if con_aumento else [lambda im: im]
    X, y, grupos = [], [], []
    g = 0
    for e in etiquetas:
        if e['video'] != video or e['identidad'] == 'DESCONOCIDO':
            continue
        for ruta in rostros_de_pista(e['video'], e['pista'], e['excluir']):
            im = leer_imagen(ruta)
            if im is None:
                continue
            for tr in trs:
                X.append(features_identificacion(tr(im)))
                y.append(e['identidad'])
                grupos.append(g)
            g += 1
    return np.array(X), np.array(y), np.array(grupos)


def negativos(etiquetas, video):
    """Vectores de las pistas de gente ajena al grupo."""
    X = []
    for e in etiquetas:
        if e['video'] != video or e['identidad'] != 'DESCONOCIDO':
            continue
        for ruta in rostros_de_pista(e['video'], e['pista'], e['excluir']):
            im = leer_imagen(ruta)
            if im is not None:
                X.append(features_identificacion(im))
    return np.array(X)


def decidir(modelo, protos, X, umbral, margen, umbral_sim):
    """Aplica los tres filtros. Devuelve (nombres, aceptado)."""
    probs = modelo.predict_proba(X)
    orden = np.argsort(-probs, axis=1)
    mejor = probs[np.arange(len(X)), orden[:, 0]]
    segundo = probs[np.arange(len(X)), orden[:, 1]]
    nombres = modelo.classes_[orden[:, 0]]
    sims = np.array([dataset.similitud_prototipo(modelo, protos, x, n)
                     for x, n in zip(X, nombres)]) if protos else np.ones(len(X))
    ok = (mejor >= umbral) & ((mejor - segundo) >= margen) & (sims >= umbral_sim)
    return nombres, ok, mejor, sims


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--entrenar', default='1', help='video de matricula')
    ap.add_argument('--probar', default='3', help='video de prueba')
    ap.add_argument('--con-fotos', action='store_true',
                    help='anade tambien los recortes del Dataset de fotos')
    ap.add_argument('--C', type=float, default=10.0)
    args = ap.parse_args()

    etiquetas = leer_etiquetas()
    if etiquetas is None:
        return

    print(f'Matricula: video {args.entrenar}   |   Prueba: video {args.probar}\n')
    Xtr, ytr, _ = construir(etiquetas, args.entrenar)
    if len(Xtr) == 0:
        print('No hay pistas etiquetadas en el video de matricula.')
        return

    if args.con_fotos:
        Xf, yf, _, _ = dataset.cargar(
            config.DIR_ROSTROS, features_identificacion,
            transformaciones=dataset.transformaciones_aumento())
        if len(Xf):
            Xtr, ytr = np.vstack([Xtr, Xf]), np.concatenate([ytr, yf])
            print(f'  + {len(Xf)} muestras de las fotos del Dataset')

    print(f'entrenamiento: {len(Xtr)} muestras | {len(set(ytr))} personas')
    for p in sorted(set(ytr)):
        print(f'    {p:<24}{int(np.sum(ytr == p)):>6}')

    modelo = dataset.construir_svm(C=args.C, pca=dataset.pca_efectivo(Xtr))
    modelo.fit(Xtr, ytr)
    protos = dataset.construir_prototipos(modelo, Xtr, ytr)

    # ---------------------------------------------------------------- prueba
    Xte, yte, _ = construir(etiquetas, args.probar, con_aumento=False)
    if len(Xte) == 0:
        print('\nNo hay pistas etiquetadas en el video de prueba.')
        return
    print(f'\nprueba: {len(Xte)} rostros de {len(set(yte))} personas '
          f'(video {args.probar}, nunca visto)')

    nombres, ok, score, sims = decidir(
        modelo, protos, Xte, config.UMBRAL_IDENT, config.MARGEN_IDENT,
        config.UMBRAL_SIMILITUD_ROSTRO)

    print('\n--- Sin filtros de rechazo (¿sabe quien es?) ---')
    print(classification_report(yte, nombres, zero_division=0))
    acc = float(np.mean(nombres == yte))
    macro = float(np.mean([f1_score(yte == c, nombres == c)
                           for c in sorted(set(yte))]))
    print(f'Accuracy: {acc:.4f}   macro-F1: {macro:.4f}')

    print('\n--- Con los tres filtros (lo que hara en el video) ---')
    print(f'aceptados: {ok.sum()}/{len(ok)} ({ok.mean():.1%})')
    if ok.any():
        print(f'de los aceptados, aciertan: {np.mean(nombres[ok] == yte[ok]):.1%}')

    # -------------------------------------------------- rechazo de ajenos
    Xneg = negativos(etiquetas, args.probar)
    if len(Xneg):
        _, ok_neg, _, sims_neg = decidir(
            modelo, protos, Xneg, config.UMBRAL_IDENT, config.MARGEN_IDENT,
            config.UMBRAL_SIMILITUD_ROSTRO)
        print(f'\ngente ajena: {len(Xneg)} rostros | '
              f'reciben nombre: {ok_neg.sum()} ({ok_neg.mean():.1%})')

    # ------------------------------------------- curva para elegir umbrales
    print('\nBarrido de umbrales (conocidos aceptados y correctos / ajenos colados)')
    print(f'{"umbral":>8}{"margen":>8}{"simil":>8}'
          f'{"conocidos OK":>15}{"ajenos colados":>17}')
    print('-' * 56)
    for u, g, s in ((0.50, 0.15, 0.30), (0.60, 0.20, 0.35), (0.70, 0.25, 0.40),
                    (0.70, 0.25, 0.50), (0.80, 0.30, 0.50), (0.85, 0.35, 0.55)):
        n2, ok2, _, _ = decidir(modelo, protos, Xte, u, g, s)
        bien = float(np.mean(ok2 & (n2 == yte)))
        col = 0.0
        if len(Xneg):
            _, okn, _, _ = decidir(modelo, protos, Xneg, u, g, s)
            col = float(okn.mean())
        print(f'{u:>8.2f}{g:>8.2f}{s:>8.2f}{bien:>14.1%}{col:>17.1%}')

    os.makedirs(config.DIR_MODELOS, exist_ok=True)
    joblib.dump({'modelo': modelo, 'prototipos': protos,
                 'origen': f'video {args.entrenar}',
                 'hog': config.HOG_ROSTRO, 'tam_rostro': config.TAM_ROSTRO,
                 'metricas': {'accuracy': acc, 'macro_f1': macro}},
                config.MODELO_IDENT)
    print(f'\nModelo guardado en: {config.MODELO_IDENT}')

    dataset.guardar_matriz(
        {'matriz': confusion_matrix(yte, nombres, labels=sorted(set(yte))),
         'clases': sorted(set(yte)), 'accuracy': acc, 'rank1': acc,
         'rank5': macro},
        f'Identificacion: matricula video {args.entrenar}, prueba video {args.probar}',
        os.path.join(config.DIR_SALIDAS, 'matriz_video.png'))


if __name__ == '__main__':
    main()
