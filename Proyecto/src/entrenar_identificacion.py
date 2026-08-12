# -*- coding: utf-8 -*-
"""Entrena el SVM de IDENTIFICACION facial:  HoG(rostro) -> SVM.

Lee datos/rostros/<Persona>/*.jpg (generado por preparar_rostros.py) y entrena
un SVM RBF multiclase con normalizacion y PCA.

IMPORTANTE: se entrena SOLO con las fotos originales del dataset. Los videos
son el conjunto de PRUEBA y nunca se usan aqui. Entrenar con recortes de los
mismos videos que luego se evaluan seria fuga de datos y el accuracy saldria
inflado. Ver CLAUDE.md seccion 5.

Uso:
    python src/entrenar_identificacion.py
    python src/entrenar_identificacion.py --sin-aumento
"""
import argparse
import os
import sys

import joblib

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src import dataset
from src.features import features_identificacion


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--C', type=float, default=10.0)
    ap.add_argument('--sin-aumento', action='store_true',
                    help='no generar copias degradadas ni espejadas')
    args = ap.parse_args()

    trs = None if args.sin_aumento else dataset.transformaciones_aumento()
    print('Cargando rostros del dataset'
          + ('...' if not trs else f' (x{len(trs)} con aumento)...'))
    X, y, grupos, desc = dataset.cargar(
        config.DIR_ROSTROS, features_identificacion, transformaciones=trs)

    if not dataset.resumen(X, y, desc, 'Identificacion facial'):
        print('\nEjecuta primero:  python src/preparar_rostros.py')
        return
    if len(set(y)) < 2:
        print('Se necesitan al menos 2 personas para entrenar.')
        return

    modelo, met = dataset.entrenar_y_evaluar(
        X, y, 'identificacion facial', grupos=grupos, C=args.C)

    # Prototipos: permiten preguntar "¿de verdad se parece a alguien?" y
    # rechazar a quien no esta en el dataset, cosa que el SVM por si solo no
    # puede porque siempre reparte la probabilidad entre las clases conocidas.
    Xtr, ytr, Xte, yte = met['particion']
    protos = dataset.construir_prototipos(modelo, Xtr, ytr)
    dataset.calibrar_umbral_similitud(modelo, protos, Xte, yte)

    os.makedirs(config.DIR_MODELOS, exist_ok=True)
    joblib.dump({'modelo': modelo,
                 'prototipos': protos,
                 'tam_rostro': config.TAM_ROSTRO,
                 'hog': config.HOG_ROSTRO,
                 'metricas': {k: met[k] for k in ('accuracy', 'rank1', 'rank5')}},
                config.MODELO_IDENT)
    print('\nModelo guardado en:', config.MODELO_IDENT)

    dataset.guardar_matriz(
        met, 'Identificacion facial',
        os.path.join(config.DIR_SALIDAS, 'matriz_identificacion.png'))

    print('\nSiguiente paso: medir sobre los videos, que el modelo no ha visto.')


if __name__ == '__main__':
    main()
