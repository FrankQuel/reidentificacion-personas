# -*- coding: utf-8 -*-
"""Descriptor facial: HoG sobre el recorte de rostro alineado.

Especificacion del Ing.: identificacion = HoG(rostro) -> SVM.
LBP y HSV entraran en la fase 2, aplicados al torso.

La configuracion vive en config.py y DEBE ser identica en entrenamiento e
inferencia. Una diferencia en el tamano de celda o en el numero de bins
invalida el modelo sin producir ningun error visible.
"""
import os
import sys

import cv2
import numpy as np
from skimage.feature import hog

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def preparar(roi, size=None):
    """Redimensiona a tamano fijo y devuelve la version en gris ecualizada.

    CLAHE compensa las diferencias de iluminacion entre las fotos de estudio y
    los pasillos con luz natural desigual, que es la mayor fuente de variacion
    entre el conjunto de entrenamiento y el video.
    """
    size = size or config.TAM_ROSTRO
    roi = cv2.resize(roi, size, interpolation=cv2.INTER_AREA)
    gris = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gris)


def hog_desc(gris, params=None):
    """Histograma de Gradientes Orientados: forma y contornos del rostro."""
    return hog(gris, **(params or config.HOG_ROSTRO)).astype(np.float32)


def normalizar_l2(v):
    v = np.asarray(v, dtype=np.float32).ravel()
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def features_identificacion(roi_rostro):
    """Vector de identificacion a partir del recorte de rostro."""
    return normalizar_l2(hog_desc(preparar(roi_rostro)))


def dimensiones():
    """Tamano del descriptor, util para el informe."""
    vacio = np.zeros((config.TAM_ROSTRO[1], config.TAM_ROSTRO[0], 3), np.uint8)
    return {'HoG rostro': len(features_identificacion(vacio))}


if __name__ == '__main__':
    for k, v in dimensiones().items():
        print(f'{k}: {v} caracteristicas')
