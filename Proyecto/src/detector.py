# -*- coding: utf-8 -*-
"""Deteccion de personas (YOLOv8n) y de rostros (YuNet).

- YOLOv8n localiza la clase 0 'person'. Con .track() ademas conserva un
  identificador de pista estable por persona entre fotogramas.
- YuNet detecta el rostro dentro de la ROI de la persona y entrega cinco puntos
  faciales (ojos, nariz, comisuras) que sirven para alinear el recorte antes de
  extraer HoG.

OJO con el umbral de YuNet: se crea con el umbral PERMISIVO. Las detecciones
por debajo del umbral nunca llegarian al codigo, y hacen falta para decidir la
orientacion. El filtro estricto se aplica despues, en orientation.py.
"""
import os
import sys

import cv2
import numpy as np
from ultralytics import YOLO

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class Detector:
    def __init__(self, pesos=None, conf=None):
        pesos = pesos or config.YOLO_PESOS
        if not os.path.exists(pesos):
            raise FileNotFoundError(
                f'Falta {pesos}. Ejecuta: python src/descargar_modelos.py')
        self.conf = conf if conf is not None else config.CONF_YOLO
        self.yolo = YOLO(pesos)
        self.yunet = self._cargar_yunet()

    # ---------------------------------------------------------------- rostro
    def _cargar_yunet(self):
        if not os.path.exists(config.YUNET_ONNX):
            raise FileNotFoundError(
                f'Falta {config.YUNET_ONNX}. '
                'Ejecuta: python src/descargar_modelos.py')
        return cv2.FaceDetectorYN.create(
            config.YUNET_ONNX, '', (320, 320),
            score_threshold=config.CONF_ROSTRO_ORIENTACION,
            nms_threshold=0.3, top_k=50)

    def rostros(self, roi_bgr):
        """Rostros dentro de la ROI de una persona.

        Devuelve dicts {'caja': (x,y,w,h), 'score': float, 'puntos': (5,2)}
        ordenados de mayor a menor area. Las coordenadas son relativas a la ROI.
        """
        if roi_bgr is None or roi_bgr.size == 0:
            return []
        h, w = roi_bgr.shape[:2]
        if min(h, w) < config.MIN_LADO_ROSTRO:
            return []

        # YuNet rinde mal con ROIs diminutas: se amplia si hace falta y luego
        # se devuelven las coordenadas a la escala original.
        escala = 1.0
        if max(h, w) < 160:
            escala = 160.0 / max(h, w)
            roi_bgr = cv2.resize(roi_bgr, None, fx=escala, fy=escala)
            h, w = roi_bgr.shape[:2]

        self.yunet.setInputSize((w, h))
        _, caras = self.yunet.detect(roi_bgr)
        salida = []
        if caras is not None:
            for f in caras:
                x, y, fw, fh = (f[:4] / escala).astype(int)
                salida.append({'caja': (x, y, fw, fh),
                               'score': float(f[14]),
                               'puntos': (f[4:14].reshape(5, 2) / escala
                                          ).astype(np.float32)})
        return sorted(salida, key=lambda d: -d['caja'][2] * d['caja'][3])

    # --------------------------------------------------------------- persona
    def personas(self, frame):
        """Deteccion sin seguimiento -> (x1,y1,x2,y2,conf,None)."""
        res = self.yolo.predict(frame, classes=[config.CLASE_PERSONA],
                                conf=self.conf, imgsz=config.IMGSZ,
                                device=config.DEVICE, verbose=False)[0]
        return [self._caja(b) + (None,) for b in res.boxes]

    def personas_track(self, frame):
        """Deteccion CON seguimiento -> (x1,y1,x2,y2,conf,track_id).

        ByteTrack conserva el mismo track_id mientras la persona sea visible,
        aunque se gire. Eso permite consolidar la identidad por votacion.

        OJO: los track_id dependen de la secuencia de fotogramas procesada. No
        son comparables entre dos pasadas con muestreo distinto.
        """
        res = self.yolo.track(frame, classes=[config.CLASE_PERSONA],
                              conf=self.conf, imgsz=config.IMGSZ,
                              device=config.DEVICE, tracker=config.TRACKER_CFG,
                              persist=True, verbose=False)[0]
        salida = []
        for b in res.boxes:
            tid = int(b.id[0]) if b.id is not None else None
            salida.append(self._caja(b) + (tid,))
        return salida

    @staticmethod
    def _caja(b):
        x1, y1, x2, y2 = map(int, b.xyxy[0])
        return (x1, y1, x2, y2, float(b.conf[0]))
