# -*- coding: utf-8 -*-
"""FASE 2 - Recorte del torso a partir de la caja de persona.

No modifica nada de la fase 1: solo consume la caja que ya devuelve YOLO.

Por que el torso y no el cuerpo entero: las piernas cambian de forma en cada
paso y el suelo mete fondo dentro de la caja, asi que la mitad inferior aporta
ruido. El torso concentra lo que de verdad distingue a alguien de espaldas -el
color y la textura de la ropa- y se mantiene estable mientras camina.

La franja se toma en proporciones de la caja, no en pixeles, para que funcione
igual a tres metros que a quince.
"""
import os
import sys

import cv2

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def caja_torso(caja_persona, forma_frame=None):
    """(x1, y1, x2, y2) del torso dentro del encuadre, o None si no sirve."""
    x1, y1, x2, y2 = caja_persona
    ancho, alto = x2 - x1, y2 - y1
    if ancho <= 0 or alto <= 0:
        return None

    a0, a1 = config.TORSO_Y
    l0, l1 = config.TORSO_X
    tx1 = int(x1 + l0 * ancho)
    tx2 = int(x1 + l1 * ancho)
    ty1 = int(y1 + a0 * alto)
    ty2 = int(y1 + a1 * alto)

    if forma_frame is not None:
        h, w = forma_frame[:2]
        tx1, ty1 = max(0, tx1), max(0, ty1)
        tx2, ty2 = min(w, tx2), min(h, ty2)
    if (tx2 - tx1) < config.MIN_LADO_TORSO or (ty2 - ty1) < config.MIN_LADO_TORSO:
        return None
    return tx1, ty1, tx2, ty2


def recortar(frame, caja_persona):
    """Recorte del torso listo para describir, o None."""
    c = caja_torso(caja_persona, frame.shape)
    if c is None:
        return None
    tx1, ty1, tx2, ty2 = c
    trozo = frame[ty1:ty2, tx1:tx2]
    return trozo if trozo.size else None


def torso_utilizable(caja_persona, forma_frame):
    """Descarta torsos que no representan a la persona.

    La franja se define en PROPORCIONES de la caja, asi que solo vale si la caja
    corresponde de verdad al alto de la persona. Se descarta cuando:

      - toca un lateral: falta medio cuerpo y el recorte mezcla fondo;
      - toca a la vez arriba y abajo: la persona no cabe en el encuadre, el alto
        de la caja ya no es su altura y la franja 0.15-0.50 cae donde sea.

    Tocar SOLO el borde inferior no descalifica: es lo normal cuando alguien se
    acerca y los pies salen del cuadro antes que la cabeza; el torso sigue
    entero y es el mejor que se va a conseguir de esa persona.
    """
    x1, y1, x2, y2 = caja_persona
    h, w = forma_frame[:2]
    m = config.MARGEN_BORDE_TORSO
    if (y2 - y1) < config.MIN_ALTO_PERSONA_REID:
        return False
    if x1 <= m or x2 >= w - m:
        return False
    if y1 <= m and y2 >= h - m:
        return False
    return caja_torso(caja_persona, forma_frame) is not None


def preparar(torso_bgr):
    """Tamano fijo. Sin ecualizar: el color ES el descriptor.

    En el rostro se aplica CLAHE para compensar la luz, pero aqui eso destruiria
    justo la senal mas util. La normalizacion de iluminacion la aporta el
    espacio HSV, donde el tono es casi independiente del brillo.
    """
    return cv2.resize(torso_bgr, config.TAM_TORSO, interpolation=cv2.INTER_AREA)
