# -*- coding: utf-8 -*-
"""Decision de orientacion y recorte alineado del rostro.

Hay DOS preguntas distintas sobre las mismas detecciones de YuNet:

    rostro_visible()    ¿se le ve la cara?        -> decide la ORIENTACION
    rostro_utilizable() ¿sirve para reconocerla?  -> decide la IDENTIFICACION

Son de dificultad muy diferente. Usar el umbral estricto para ambas hacia que
una persona caminando hacia la camara con la cabeza inclinada o a contraluz
fuese clasificada como "de espaldas".
"""
import os
import sys

import cv2
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def rostro_visible(rostros, alto_persona=None):
    """Mejor rostro con criterio PERMISIVO: solo para decidir la orientacion.

    No aplica el test de pose porque YuNet ya casi no detecta caras cuando
    alguien esta realmente de espaldas: que haya deteccion es de por si
    evidencia de que mira hacia la camara.
    """
    return _mejor(rostros, config.CONF_ROSTRO_ORIENTACION, alto_persona,
                  exigir_frontal=False)


def rostro_utilizable(rostros, alto_persona=None, estricto=True,
                      tolerancia=None):
    """Mejor rostro con criterio ESTRICTO: apto para identificar.

    `tolerancia` permite relajar el test de pose al construir el dataset, donde
    los giros ligeros son deseables. Sin ese margen, personas que posaron de
    medio lado se quedan con muy pocos recortes.
    """
    return _mejor(rostros, config.CONF_ROSTRO, alto_persona,
                  exigir_frontal=estricto, tolerancia=tolerancia)


def _mejor(rostros, umbral, alto_persona, exigir_frontal, tolerancia=None):
    for r in rostros:
        x, y, w, h = r['caja']
        if r['score'] < umbral:
            continue
        if min(w, h) < config.MIN_LADO_ROSTRO:
            continue
        # Caja absurda: la "cara" ocuparia casi toda la persona
        if alto_persona and h > 0.55 * alto_persona:
            continue
        if exigir_frontal and not mira_al_frente(r, tolerancia):
            continue
        return r
    return None


def mira_al_frente(rostro, tolerancia=None):
    """Vista frontal segun los puntos faciales: la nariz cae entre los ojos.

    En perfil severo la nariz se desplaza fuera del rango interocular. La
    tolerancia se expresa en anchos interoculares.
    """
    tolerancia = config.TOLERANCIA_FRONTAL if tolerancia is None else tolerancia
    p = rostro.get('puntos')
    if p is None:
        return True
    ojo_d, ojo_i, nariz = p[0], p[1], p[2]
    ancho_ojos = abs(ojo_i[0] - ojo_d[0])
    if ancho_ojos < 4:
        return False
    centro = (ojo_d[0] + ojo_i[0]) / 2.0
    return abs(nariz[0] - centro) <= tolerancia * ancho_ojos


def rostro_en_borde(caja, forma_frame, margen=None):
    """True si la caja del rostro toca el borde del encuadre.

    Es el caso de quien pasa pegado a la camara: la cabeza se sale por arriba y
    lo que queda es media cara. El descriptor de media cara no se parece a nada
    del entrenamiento, asi que el clasificador devolveria un rechazo. Pero eso
    no es evidencia de que sea otra persona, sino ausencia de evidencia, y por
    tanto no debe votar en ningun sentido.
    """
    margen = config.MARGEN_BORDE_ROSTRO if margen is None else margen
    x1, y1, x2, y2 = caja
    alto, ancho = forma_frame[:2]
    return (x1 <= margen or y1 <= margen
            or x2 >= ancho - margen or y2 >= alto - margen)


def alinear_rostro(roi_persona, rostro):
    """Recorta el rostro y lo rota para dejar los ojos horizontales.

    Alinear reduce la varianza del descriptor: el mismo rostro inclinado
    produce gradientes distintos y confunde al SVM.
    """
    x, y, w, h = rostro['caja']
    p = rostro.get('puntos')

    if p is not None:
        ojo_d, ojo_i = p[0], p[1]
        angulo = np.degrees(np.arctan2(ojo_i[1] - ojo_d[1],
                                       ojo_i[0] - ojo_d[0]))
        centro = ((ojo_d[0] + ojo_i[0]) / 2.0, (ojo_d[1] + ojo_i[1]) / 2.0)
        M = cv2.getRotationMatrix2D(centro, angulo, 1.0)
        alto_r, ancho_r = roi_persona.shape[:2]
        roi_persona = cv2.warpAffine(roi_persona, M, (ancho_r, alto_r),
                                     flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_REPLICATE)

    m = config.MARGEN_ROSTRO
    x0, y0 = max(0, int(x - m * w)), max(0, int(y - m * h))
    x1 = min(roi_persona.shape[1], int(x + w + m * w))
    y1 = min(roi_persona.shape[0], int(y + h + m * h))
    recorte = roi_persona[y0:y1, x0:x1]
    return recorte if recorte.size else None
