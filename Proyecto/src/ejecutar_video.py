# -*- coding: utf-8 -*-
"""FASE 1 - Identificacion sobre video, con ventana y registro.

Por cada fotograma:
  1. YOLOv8n detecta y ByteTrack sigue a cada persona.
  2. YuNet busca el rostro dentro de la ROI. Dos preguntas distintas:
     ¿va de frente? (permisivo)  ·  ¿sirve para identificar? (estricto)
  3. Si sirve: HoG -> SVM -> tres filtros de rechazo.
  4. El voto se consolida por pista y se dibuja el recuadro.

Regla de dibujo:
  - DE FRENTE  -> recuadro VERDE ajustado al ROSTRO, con el nombre.
  - DE FRENTE pero sin rostro reconocible -> recuadro verde sobre la persona.
  - DE ESPALDAS -> recuadro GRIS: el sistema la ve pero en la fase 1 no tiene
    nada que decir. Ahi entrara la re-identificacion en la fase 2.
  - DESCONOCIDO -> recuadro ROJO.

Uso:
    python src/ejecutar_video.py --video ../Videos/3.mov
    python src/ejecutar_video.py --video ../Videos/3.mov --guardar salidas/r.mp4 --csv salidas/r.csv
    python src/ejecutar_video.py --video ../Videos/3.mov --paso 2 --ventana 1280

Teclas:  [q] salir   [espacio] pausa   [s] captura
"""
import argparse
import csv
import os
import sys
import time

import cv2
import joblib
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.dataset import similitud_prototipo
from src.detector import Detector
from src.features import features_identificacion
from src.imagen_io import escribir as escribir_imagen
from src.orientation import alinear_rostro, rostro_utilizable, rostro_visible
from src.tracker import DESCONOCIDO, GestorIdentidades

GRIS = (150, 150, 150)


# --------------------------------------------------------------------------
# Ventana
# --------------------------------------------------------------------------
def tamano_pantalla():
    try:                                    # Windows
        import ctypes
        u = ctypes.windll.user32
        u.SetProcessDPIAware()
        return int(u.GetSystemMetrics(0)), int(u.GetSystemMetrics(1))
    except Exception:
        pass
    try:                                    # Linux / macOS
        import tkinter
        r = tkinter.Tk()
        w, h = r.winfo_screenwidth(), r.winfo_screenheight()
        r.destroy()
        return int(w), int(h)
    except Exception:
        return 1366, 768


def preparar_ventana(nombre, frame, ancho_forzado=0, margen=0.88):
    """Ajusta la ventana a la pantalla. Solo se reduce lo que se MUESTRA.

    El analisis sigue en resolucion nativa: encoger la imagen antes de
    procesarla dejaria los rostros por debajo del limite de deteccion.
    """
    alto_f, ancho_f = frame.shape[:2]
    if ancho_forzado > 0:
        ancho = ancho_forzado
    else:
        pw, ph = tamano_pantalla()
        escala = min(pw * margen / ancho_f, ph * margen / alto_f, 1.0)
        ancho = max(640, int(ancho_f * escala))
    cv2.namedWindow(nombre, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(nombre, ancho, int(alto_f * ancho / ancho_f))
    return ancho


def para_mostrar(frame, ancho):
    if ancho <= 0 or frame.shape[1] == ancho:
        return frame
    alto = int(frame.shape[0] * ancho / frame.shape[1])
    return cv2.resize(frame, (ancho, alto), interpolation=cv2.INTER_AREA)


# --------------------------------------------------------------------------
# Dibujo
# --------------------------------------------------------------------------
def _solapa(a, b):
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def _hueco(texto, x, y_pref, ancho_f, ocupados, esc, grosor):
    """Sitio libre para la etiqueta, subiendo si choca con otra ya dibujada."""
    (tw, th), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, esc, grosor)
    ancho, alto = int(tw) + 10, int(th) + 8
    x = int(max(0, min(x, ancho_f - ancho)))
    y_pref = int(y_pref)
    for i in range(8):
        y = y_pref - i * (alto + 2)
        if y < 0:
            break
        caja = (x, y, x + ancho, y + alto)
        if not any(_solapa(caja, o) for o in ocupados):
            return caja
    y = max(0, y_pref)
    return (x, y, x + ancho, y + alto)


def dibujar(frame, caja, texto_sup, texto_inf, color, ocupados, compacto):
    x1, y1, x2, y2 = caja
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    # Esquinas reforzadas solo en cuadros grandes; en uno de 30 px estorban
    if not compacto and (x2 - x1) >= 60:
        L = max(12, (x2 - x1) // 6)
        for (px, py, dx, dy) in ((x1, y1, 1, 1), (x2, y1, -1, 1),
                                 (x1, y2, 1, -1), (x2, y2, -1, -1)):
            cv2.line(frame, (px, py), (px + dx * L, py), color, 4)
            cv2.line(frame, (px, py), (px, py + dy * L), color, 4)

    esc, gr = (0.45, 1) if compacto else (0.55, 2)
    r = _hueco(texto_sup, x1, y1 - int(esc * 40 + 10), frame.shape[1],
               ocupados, esc, gr)
    cv2.rectangle(frame, (r[0], r[1]), (r[2], r[3]), color, -1)
    cv2.putText(frame, texto_sup, (r[0] + 5, r[3] - 6),
                cv2.FONT_HERSHEY_SIMPLEX, esc, (255, 255, 255), gr)
    ocupados.append(r)
    if r[3] < y1 - 4:                       # une la etiqueta con su cuadro
        cv2.line(frame, (r[0] + 4, r[3]), (x1 + 4, y1), color, 1)

    if texto_inf and not compacto:
        r2 = _hueco(texto_inf, x1, y2 + 2, frame.shape[1], ocupados, 0.45, 1)
        cv2.rectangle(frame, (r2[0], r2[1]), (r2[2], r2[3]), color, -1)
        cv2.putText(frame, texto_inf, (r2[0] + 5, r2[3] - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        ocupados.append(r2)


def dibujar_hud(frame, filas, fps, n_frame):
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 30), (25, 25, 25), -1)
    cv2.putText(frame, f'frame {n_frame}  |  {fps:4.1f} FPS  |  '
                       f'personas: {len(filas)}', (10, 21),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1)

    leyenda = [('IDENTIFICADO (rostro)', config.COLOR_IDENT),
               ('DE ESPALDAS (fase 2)', GRIS),
               ('DESCONOCIDO', config.COLOR_DESCONOCIDO)]
    x = w - 430
    for texto, color in leyenda:
        cv2.rectangle(frame, (x, 9), (x + 14, 23), color, -1)
        cv2.putText(frame, texto, (x + 19, 21), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (230, 230, 230), 1)
        x += 24 + cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX,
                                  0.42, 1)[0][0]
    if not filas:
        return
    alto = 22 * len(filas) + 12
    sub = frame[36:36 + alto, 8:380]
    if sub.size:
        frame[36:36 + alto, 8:380] = cv2.addWeighted(
            sub, 0.35, np.zeros_like(sub), 0.65, 0)
    for i, (tid, nombre, score, color) in enumerate(filas):
        cv2.putText(frame, f'#{tid:<4}{nombre:<20}{score:.2f}',
                    (16, 54 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)


# --------------------------------------------------------------------------
# Nucleo
# --------------------------------------------------------------------------
def predecir(modelo, protos, vector):
    """Identidad de un rostro con los tres filtros de rechazo.

    El SVM es cerrado: reparte la probabilidad solo entre las personas que
    conoce, asi que a alguien ajeno le asignaria igual el nombre mas parecido.
    """
    probs = modelo.predict_proba([vector])[0]
    orden = np.argsort(-probs)
    score = float(probs[orden[0]])
    segundo = float(probs[orden[1]]) if len(orden) > 1 else 0.0
    nombre = modelo.classes_[orden[0]]
    if score < config.UMBRAL_IDENT or (score - segundo) < config.MARGEN_IDENT:
        return DESCONOCIDO, score
    if protos and similitud_prototipo(modelo, protos, vector,
                                      nombre) < config.UMBRAL_SIMILITUD_ROSTRO:
        return DESCONOCIDO, score
    return nombre, score


def procesar(frame, det, modelo, protos, gestor):
    filas, eventos, vivos, ocupados = [], [], [], []

    for (x1, y1, x2, y2, conf, tid) in det.personas_track(frame):
        if tid is None or (x2 - x1) * (y2 - y1) < config.AREA_MIN_PERSONA:
            continue
        x1, y1 = max(0, x1), max(0, y1)
        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            continue
        vivos.append(tid)
        gestor.marcar_caja(tid, y2 - y1, y2)

        caras = det.rostros(roi)
        r_vis = rostro_visible(caras, alto_persona=y2 - y1)
        r_ident = rostro_utilizable(caras, alto_persona=y2 - y1)

        caja_rostro = None
        if r_vis is not None:
            fx, fy, fw, fh = r_vis['caja']
            m = int(0.12 * max(fw, fh))
            caja_rostro = (max(0, x1 + fx - m), max(0, y1 + fy - m),
                           min(frame.shape[1], x1 + fx + fw + m),
                           min(frame.shape[0], y1 + fy + fh + m))
            gestor.marcar_rostro(tid, caja_rostro)
        else:
            caja_rostro = gestor.rostro_fresco(tid)

        if r_ident is not None:
            cara = alinear_rostro(roi, r_ident)
            if cara is not None and cara.size:
                nombre, score = predecir(modelo, protos,
                                         features_identificacion(cara))
                gestor.votar(tid, nombre, score)

        n_final, s_final, n_votos = gestor.identidad(tid)
        acercandose = gestor.se_acerca(tid)
        de_frente = caja_rostro is not None or acercandose

        if n_final != DESCONOCIDO:
            color = config.COLOR_IDENT
            etiqueta = 'IDENTIFICADO'
        elif de_frente:
            color = config.COLOR_DESCONOCIDO
            etiqueta = 'DESCONOCIDO'
        else:
            # Fase 1: de espaldas no hay nada que decir todavia
            color = GRIS
            etiqueta = 'DE ESPALDAS (fase 2)'

        # Si se le reconocio la cara, el recuadro va sobre el ROSTRO: es la
        # senal visual de que esto es identificacion facial, no re-identificacion.
        compacto = caja_rostro is not None and n_final != DESCONOCIDO
        caja = caja_rostro if compacto else (x1, y1, x2, y2)
        texto = (f'{n_final}  {s_final:.2f}' if n_final != DESCONOCIDO
                 else n_final)
        dibujar(frame, caja, texto, f'{etiqueta} | #{tid} | {n_votos} votos',
                color, ocupados, compacto)

        filas.append((tid, n_final, s_final, color))
        eventos.append((tid, n_final, s_final, (x1, y1, x2, y2), conf,
                        'frente' if de_frente else 'espaldas'))

    gestor.olvidar(vivos)
    gestor.envejecer()
    return filas, eventos


def main():
    ap = argparse.ArgumentParser(description='Identificacion sobre video.')
    fuente = ap.add_mutually_exclusive_group(required=True)
    fuente.add_argument('--video')
    fuente.add_argument('--camara', type=int)
    ap.add_argument('--guardar', help='mp4 anotado de salida')
    ap.add_argument('--csv', help='registro por persona y fotograma')
    ap.add_argument('--inicio', type=float, default=0)
    ap.add_argument('--fin', type=float, default=None)
    ap.add_argument('--paso', type=int, default=2,
                    help='analizar 1 de cada N fotogramas')
    ap.add_argument('--ventana', type=int, default=0,
                    help='ancho de la ventana (0 = ajustar a la pantalla)')
    ap.add_argument('--sin-ventana', action='store_true')
    args = ap.parse_args()

    if not os.path.exists(config.MODELO_IDENT):
        print('Falta el modelo. Ejecuta: python src/entrenar_desde_video.py')
        return
    d = joblib.load(config.MODELO_IDENT)
    modelo, protos = d['modelo'], d.get('prototipos')
    print(f'Modelo: {len(modelo.classes_)} identidades '
          f'(matricula: {d.get("origen", "?")})')

    cap = cv2.VideoCapture(args.video if args.video else args.camara)
    if not cap.isOpened():
        print('No se pudo abrir la fuente.')
        return
    if args.inicio:
        cap.set(cv2.CAP_PROP_POS_MSEC, args.inicio * 1000)
    fps_video = cap.get(cv2.CAP_PROP_FPS) or 30.0

    det = Detector()
    gestor = GestorIdentidades()
    escritor = registro = fcsv = None
    if args.csv:
        os.makedirs(os.path.dirname(os.path.abspath(args.csv)), exist_ok=True)
        fcsv = open(args.csv, 'w', newline='', encoding='utf-8')
        registro = csv.writer(fcsv)
        registro.writerow(['frame', 'tiempo_s', 'pista', 'identidad', 'score',
                           'orientacion', 'x1', 'y1', 'x2', 'y2', 'conf_yolo'])

    total = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    titulo = 'Identificacion de personas - Fase 1'
    n_frame = ancho_ventana = n_procesados = 0
    pausa, t0, fps = False, time.time(), 0.0
    print('Procesando...  [q] salir  [espacio] pausa  [s] captura', flush=True)

    while True:
        if not pausa:
            ok, frame = cap.read()
            if not ok:
                break
            n_frame += 1
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if args.fin is not None and t > args.fin:
                break
            if n_frame % args.paso:
                continue

            filas, eventos = procesar(frame, det, modelo, protos, gestor)
            if registro:
                for tid, nom, sc, (x1, y1, x2, y2), cf, ori in eventos:
                    registro.writerow([n_frame, f'{t:.3f}', tid, nom,
                                       f'{sc:.4f}', ori, x1, y1, x2, y2,
                                       f'{cf:.3f}'])
            fps = 0.9 * fps + 0.1 * (1.0 / max(1e-6, time.time() - t0))
            t0 = time.time()
            dibujar_hud(frame, filas, fps, n_frame)

            # Volcado periodico: si la ejecucion se corta a mitad, la traza ya
            # escrita sigue siendo utilizable.
            n_procesados += 1
            if n_procesados % 100 == 0:
                if fcsv:
                    fcsv.flush()
                pct = f'{100.0 * n_frame / total:5.1f}%' if total else ''
                nombrados = sum(1 for f in filas if f[1] != DESCONOCIDO)
                print(f'  frame {n_frame:>6} {pct}  t={t:7.1f}s  '
                      f'{fps:4.1f} FPS  personas={len(filas)}  '
                      f'identificadas={nombrados}', flush=True)

            if args.guardar:
                if escritor is None:
                    os.makedirs(os.path.dirname(os.path.abspath(args.guardar)),
                                exist_ok=True)
                    escritor = cv2.VideoWriter(
                        args.guardar, cv2.VideoWriter_fourcc(*'mp4v'),
                        fps_video / max(1, args.paso),
                        (frame.shape[1], frame.shape[0]))
                escritor.write(frame)

        if not args.sin_ventana:
            if ancho_ventana == 0:
                ancho_ventana = preparar_ventana(titulo, frame, args.ventana)
                print(f'Ventana ajustada a {ancho_ventana} px de ancho '
                      '(el analisis sigue en resolucion nativa)')
            cv2.imshow(titulo, para_mostrar(frame, ancho_ventana))
            k = cv2.waitKey(1) & 0xFF
            if k == ord('q'):
                break
            elif k == ord(' '):
                pausa = not pausa
            elif k == ord('s'):
                os.makedirs(config.DIR_SALIDAS, exist_ok=True)
                ruta = os.path.join(config.DIR_SALIDAS,
                                    f'captura_{n_frame:06d}.png')
                escribir_imagen(ruta, frame)
                print('captura ->', ruta)

    cap.release()
    if escritor:
        escritor.release()
        print('Video anotado ->', args.guardar)
    if fcsv:
        fcsv.close()
        print('Registro ->', args.csv)
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
