# -*- coding: utf-8 -*-
"""FASE 2 - Descriptores del torso: LBP, HSV y HoG.

Modulo aparte de features.py a proposito: la fase 1 no se toca. Aqui viven los
tres descriptores que pide la lamina 9 del Ing., cada uno por separado para que
la ablacion obligatoria pueda medirlos de forma independiente.

    LBP  textura de la tela (rayas, cuadros, liso)
    HSV  color de la prenda
    HoG  silueta y contornos

Los tres se calculan por FRANJAS horizontales. Sin franjas, una camiseta clara
con pantalon oscuro y otra oscura con pantalon claro producen el mismo
histograma: se conserva que colores hay, pero se pierde donde estan.
"""
import os
import sys

import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.torso import preparar


def _franjas(imagen, n=None):
    n = n or config.FRANJAS_TORSO
    alto = imagen.shape[0]
    cortes = np.linspace(0, alto, n + 1).astype(int)
    return [imagen[cortes[i]:cortes[i + 1]] for i in range(n)]


def _norm(v):
    v = np.asarray(v, dtype=np.float32).ravel()
    s = v.sum()
    return v / s if s > 0 else v


def lbp_desc(torso):
    """Textura: histograma LBP uniforme por franja (10 bins cada una)."""
    gris = cv2.cvtColor(torso, cv2.COLOR_BGR2GRAY)
    p = config.LBP_TORSO
    salida = []
    for franja in _franjas(gris):
        codigo = local_binary_pattern(franja, p['P'], p['R'], p['method'])
        nbins = p['P'] + 2
        h, _ = np.histogram(codigo, bins=nbins, range=(0, nbins))
        salida.append(_norm(h))
    return np.concatenate(salida).astype(np.float32)


def hsv_desc(torso):
    """Color: histograma en HSV por franja, SIN el canal V.

    HSV y no BGR porque separa el tono de la intensidad: la misma chaqueta roja
    bajo la luz del pasillo o junto a la ventana conserva el tono aunque cambie
    el brillo; en BGR los tres canales se mueven a la vez.

    El canal V se descarta por medicion, no por teoria: entre el video 1 y el 3
    el brillo medio del mismo torso se desplaza +33 sobre 255, lo bastante para
    saltar un bin entero y desalinear el histograma. Ver config.HSV_CANALES.
    """
    hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)
    rangos = {0: [0, 180], 1: [0, 256], 2: [0, 256]}
    canales = list(config.HSV_CANALES)
    limites = [x for c in canales for x in rangos[c]]
    salida = []
    for franja in _franjas(hsv):
        h = cv2.calcHist([franja], canales, None, list(config.HSV_BINS),
                         limites)
        salida.append(_norm(h))
    return np.concatenate(salida).astype(np.float32)


def hog_desc(torso):
    """Silueta: HoG sobre el torso en gris.

    Celdas de 16x16, mas gruesas que en el rostro: aqui no hay detalle interno
    que capturar, solo el contorno general de la prenda.
    """
    gris = cv2.cvtColor(torso, cv2.COLOR_BGR2GRAY)
    return hog(gris, **config.HOG_TORSO).astype(np.float32)


DESCRIPTORES = {'lbp': lbp_desc, 'hsv': hsv_desc, 'hog': hog_desc}


def features_reid(torso_bgr, cuales=None):
    """Vector de re-identificacion; `cuales` selecciona los descriptores.

    Cada bloque se normaliza por separado ANTES de concatenar. Si no, el que
    tenga mas dimensiones o mayor rango domina la distancia y los demas dejan de
    influir: es la fusion por ponderacion implicita que menciona la lamina 25.
    """
    cuales = cuales or config.DESCRIPTORES_REID
    t = preparar(torso_bgr)
    partes = []
    for nombre in cuales:
        v = DESCRIPTORES[nombre](t)
        n = np.linalg.norm(v)
        partes.append(v / n if n > 0 else v)
    return np.concatenate(partes).astype(np.float32)


def dimensiones():
    vacio = np.zeros((config.TAM_TORSO[1], config.TAM_TORSO[0], 3), np.uint8)
    d = {k: len(f(preparar(vacio))) for k, f in DESCRIPTORES.items()}
    d['fusion actual ' + '+'.join(config.DESCRIPTORES_REID)] = len(
        features_reid(vacio))
    return d


if __name__ == '__main__':
    for k, v in dimensiones().items():
        print(f'{k}: {v} caracteristicas')
