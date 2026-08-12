# -*- coding: utf-8 -*-
"""Descarga los pesos necesarios en modelos/.

  yolov8n.pt                          (~6 MB)   deteccion de personas
  face_detection_yunet_2023mar.onnx   (~230 KB) deteccion de rostros

Uso:  python src/descargar_modelos.py
"""
import os
import sys
import urllib.request

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

DESCARGAS = {
    # OJO: opencv_zoo guarda los .onnx con Git LFS. raw.githubusercontent
    # devuelve solo el puntero LFS de 131 bytes; hay que usar media.github...
    config.YUNET_ONNX:
        'https://media.githubusercontent.com/media/opencv/opencv_zoo/main/'
        'models/face_detection_yunet/face_detection_yunet_2023mar.onnx',
    config.YOLO_PESOS:
        'https://github.com/ultralytics/assets/releases/download/v8.3.0/'
        'yolov8n.pt',
}


def main():
    os.makedirs(config.DIR_MODELOS, exist_ok=True)
    for destino, url in DESCARGAS.items():
        nombre = os.path.basename(destino)
        if os.path.exists(destino) and os.path.getsize(destino) > 1024:
            print(f'{nombre:<40} ya existe')
            continue
        print(f'{nombre:<40} descargando...')
        try:
            urllib.request.urlretrieve(url, destino)
            print(f'{nombre:<40} OK ({os.path.getsize(destino) / 1024:.0f} KB)')
        except Exception as e:
            print(f'{nombre:<40} ERROR: {e}\n   descargalo a mano desde: {url}')


if __name__ == '__main__':
    main()
