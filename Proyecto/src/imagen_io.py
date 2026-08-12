# -*- coding: utf-8 -*-
"""Lectura y escritura de imagenes con rutas que llevan tildes o ñ.

En Windows cv2.imread() y cv2.imwrite() convierten la ruta a la pagina de
codigos del sistema y fallan EN SILENCIO cuando la carpeta de una persona lleva
una tilde o una n con virgulilla: imread devuelve None y esa persona desaparece
del entrenamiento sin ningun error visible.

La solucion es abrir el archivo con Python, que si maneja Unicode, y dejar que
OpenCV solo codifique o decodifique los bytes en memoria.

USAR SIEMPRE ESTAS DOS FUNCIONES en vez de cv2.imread / cv2.imwrite.
"""
import os

import cv2
import numpy as np


def leer(ruta, flags=cv2.IMREAD_COLOR):
    """Equivalente a cv2.imread() que soporta rutas Unicode."""
    try:
        datos = np.fromfile(ruta, dtype=np.uint8)
        if datos.size == 0:
            return None
        return cv2.imdecode(datos, flags)
    except (OSError, ValueError):
        return None


def escribir(ruta, img, calidad=95):
    """Equivalente a cv2.imwrite() que soporta rutas Unicode."""
    ext = os.path.splitext(ruta)[1] or '.jpg'
    params = ([cv2.IMWRITE_JPEG_QUALITY, calidad]
              if ext.lower() in ('.jpg', '.jpeg') else [])
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        return False
    try:
        buf.tofile(ruta)
        return True
    except OSError:
        return False
