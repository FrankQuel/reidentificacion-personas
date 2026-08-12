# -*- coding: utf-8 -*-
"""SISTEMA COMPLETO - Identificacion por rostro + re-identificacion por torso.

Implementa las reglas de decision de la lamina 9 del Ing.:

    ¿rostro visible?
      SI -> HoG(rostro) -> SVM_ident  -> recuadro VERDE sobre el ROSTRO
      NO -> LBP+HSV(torso) -> SVM_reid -> recuadro AZUL sobre el TORSO
    ningun score supera el umbral      -> recuadro ROJO, Desconocido

Los dos recuadros nunca coinciden sobre la misma persona: de frente solo se ve
el de identificacion, de espaldas solo el de re-identificacion. Que el recuadro
se cierre sobre el rostro o sobre el torso es la senal visual de que metodo esta
actuando en cada momento.

Este archivo NO modifica la fase 1: importa `predecir`, `dibujar` y los gestores
tal como estan y solo los usa.

Uso:
    python src/ejecutar_completo.py --video ../Videos/3.mov
    python src/ejecutar_completo.py --video ../Videos/2.MOV --guardar salidas/completo_v2.mp4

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
from src import torso as tor
from src.dataset import similitud_prototipo
from src.detector import Detector
from src.ejecutar_video import (dibujar, para_mostrar, predecir,
                                preparar_ventana)
from src.features import features_identificacion
from src.features_torso import features_reid
from src.imagen_io import escribir as escribir_imagen
from src.orientation import (alinear_rostro, mira_al_frente,
                             rostro_utilizable, rostro_visible)
from src.tracker import DESCONOCIDO, GestorIdentidades
from src.tracker_reid import CorrectorSesgo, GestorReID

GRIS = (150, 150, 150)


def predecir_reid(modelo, protos, vector, corrector=None):
    """Identidad por torso, con los mismos tres filtros pero mas exigentes.

    La ropa discrimina mucho menos que una cara: dos personas con sudadera gris
    dan vectores casi identicos, asi que el margen sobre el segundo candidato
    importa aqui todavia mas que en el rostro.

    `corrector` reequilibra las probabilidades entre identidades sobre la
    marcha: sin el, unas clases absorben las predicciones de otras.
    """
    probs = modelo.predict_proba([vector])[0]
    if corrector is not None:
        probs = corrector(probs)
    orden = np.argsort(-probs)
    score = float(probs[orden[0]])
    segundo = float(probs[orden[1]]) if len(orden) > 1 else 0.0
    nombre = modelo.classes_[orden[0]]
    if score < config.UMBRAL_REID or (score - segundo) < config.MARGEN_REID:
        return DESCONOCIDO, score
    if protos and similitud_prototipo(
            modelo, protos, vector,
            nombre) < config.UMBRAL_SIMILITUD_TORSO:
        return DESCONOCIDO, score
    return nombre, score


def se_aleja(gestor, tid):
    """True si la caja de la persona ha MENGUADO respecto al inicio de su pista.

    Consulta el historial que `GestorIdentidades` ya lleva; no lo modifica.
    Quien se aleja ensena la espalda, y cualquier rostro que YuNet crea ver ahi
    es un falso positivo.
    """
    h = gestor.ultima_caja.get(tid)
    ini = gestor.inicio_caja.get(tid)
    if not h or ini is None or len(h) < config.MIN_MUESTRAS_AREA:
        return False
    alto_ahora = sum(d[0] for d in h) / len(h)
    return ini[0] > 0 and alto_ahora / ini[0] <= config.MENGUA_MIN


def rostro_para_conmutar(caras, alto_persona):
    """Rostro suficientemente creible como para elegir el ramal facial.

    Mas exigente que `rostro_visible()`, que se conforma con que YuNet dispare.
    Aqui se pide ademas score alto y que la nariz caiga entre los ojos, aunque
    con tolerancia amplia: la pregunta es "¿de verdad hay una cara?", no
    "¿sirve para reconocerla?".
    """
    for r in caras:
        x, y, w, h = r['caja']
        if r['score'] < config.CONF_ROSTRO_CONMUTADOR:
            continue
        if min(w, h) < config.MIN_LADO_ROSTRO:
            continue
        if alto_persona and h > 0.55 * alto_persona:
            continue
        if not mira_al_frente(r, config.TOLERANCIA_CONMUTADOR):
            continue
        return r
    return None


def dibujar_hud(frame, filas, fps, n_frame):
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 30), (25, 25, 25), -1)
    n_id = sum(1 for f in filas if f[3] == 'ROSTRO')
    n_re = sum(1 for f in filas if f[3] == 'TORSO')
    cv2.putText(frame, f'frame {n_frame}  |  {fps:4.1f} FPS  |  '
                       f'personas: {len(filas)}  |  por rostro: {n_id}  |  '
                       f'por torso: {n_re}', (10, 21),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1)

    leyenda = [('IDENTIFICADO (rostro)', config.COLOR_IDENT),
               ('RE-IDENTIFICADO (torso)', config.COLOR_REID),
               ('DESCONOCIDO', config.COLOR_DESCONOCIDO)]
    x = w - 470
    for texto, color in leyenda:
        cv2.rectangle(frame, (x, 9), (x + 14, 23), color, -1)
        cv2.putText(frame, texto, (x + 19, 21), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (230, 230, 230), 1)
        x += 24 + cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX,
                                  0.42, 1)[0][0]
    if not filas:
        return
    alto = 22 * len(filas) + 12
    sub = frame[36:36 + alto, 8:430]
    if sub.size:
        frame[36:36 + alto, 8:430] = cv2.addWeighted(
            sub, 0.35, np.zeros_like(sub), 0.65, 0)
    for i, (tid, nombre, score, via, color) in enumerate(filas):
        cv2.putText(frame, f'#{tid:<4}{nombre:<20}{score:.2f}  {via}',
                    (16, 54 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)


def procesar(frame, det, m_rostro, m_torso, gestor, gestor_r, corrector=None):
    modelo_i, protos_i = m_rostro
    # Los descriptores salen del MODELO, no de config: si alguien cambiara
    # config.DESCRIPTORES_REID sin reentrenar, el vector dejaria de tener la
    # dimension que el SVM espera. Es el mismo principio que ya rige en la
    # fase 1: la configuracion del descriptor debe ser identica en
    # entrenamiento e inferencia.
    modelo_r, protos_r, desc_r = m_torso
    # `trazos` describe QUE hay que dibujar, sin dibujarlo. Separar el calculo
    # del pintado permite reutilizar el ultimo resultado en los fotogramas que
    # no se analizan, que es lo que hace que el video se vea fluido.
    filas, eventos, vivos, trazos = [], [], [], []

    for (x1, y1, x2, y2, conf, tid) in det.personas_track(frame):
        if tid is None or (x2 - x1) * (y2 - y1) < config.AREA_MIN_PERSONA:
            continue
        x1, y1 = max(0, x1), max(0, y1)
        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            continue
        vivos.append(tid)
        gestor.marcar_caja(tid, y2 - y1, y2)

        # ---------------------------------------------------------- rostro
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
                nom, sc = predecir(modelo_i, protos_i,
                                   features_identificacion(cara))
                gestor.votar(tid, nom, sc)
        n_rostro, s_rostro, _ = gestor.identidad(tid)

        # ----------------------------------------------------------- torso
        caja_t = None
        if modelo_r is not None and tor.torso_utilizable((x1, y1, x2, y2),
                                                         frame.shape):
            caja_t = tor.caja_torso((x1, y1, x2, y2), frame.shape)
            recorte = tor.recortar(frame, (x1, y1, x2, y2))
            if recorte is not None:
                nom_t, sc_t = predecir_reid(modelo_r, protos_r,
                                            features_reid(recorte, desc_r),
                                            corrector)
                gestor_r.votar(tid, nom_t, sc_t)
        # Lo que el rostro ya confirmo se traslada al torso: la ropa no cambia
        # porque la persona se de la vuelta.
        if n_rostro != DESCONOCIDO:
            gestor_r.sembrar(tid, n_rostro)
        n_reid, s_reid, _ = gestor_r.identidad(tid)

        # -------------------------------------------- decision (lamina 9)
        # El conmutador NO puede ser solo "¿YuNet ve una cara?": en los videos
        # donde nadie ensena el rostro dispara igualmente en el 6-14 % de las
        # detecciones, y con la memoria de PERSISTENCIA_ROSTRO esos falsos
        # arrastraban a un tercio de la gente al ramal facial, donde se quedaban
        # en rojo sin llegar nunca al torso.
        #
        # Manda la direccion de marcha, que es una senal mucho mas limpia:
        #   se aleja  -> de espaldas -> TORSO, aunque YuNet crea ver una cara
        #   se acerca -> de frente   -> ROSTRO, aunque su cara aun este lejos
        #   ni una ni otra           -> decide el rostro, con criterio exigente
        if se_aleja(gestor, tid):
            de_frente = False
        elif gestor.se_acerca(tid):
            de_frente = True
        else:
            de_frente = (caja_rostro is not None
                         and rostro_para_conmutar(caras, y2 - y1) is not None)

        if de_frente:
            via, nombre, score = 'ROSTRO', n_rostro, s_rostro
            caja = caja_rostro if (caja_rostro is not None
                                   and nombre != DESCONOCIDO) else (x1, y1, x2, y2)
            color = (config.COLOR_IDENT if nombre != DESCONOCIDO
                     else config.COLOR_DESCONOCIDO)
            etiqueta = ('IDENTIFICADO por rostro' if nombre != DESCONOCIDO
                        else 'DESCONOCIDO')
        else:
            via, nombre, score = 'TORSO', n_reid, s_reid
            caja = caja_t if (caja_t is not None
                              and nombre != DESCONOCIDO) else (x1, y1, x2, y2)
            color = (config.COLOR_REID if nombre != DESCONOCIDO
                     else config.COLOR_DESCONOCIDO)
            etiqueta = ('RE-IDENTIFICADO por torso' if nombre != DESCONOCIDO
                        else 'DESCONOCIDO')

        compacto = caja is caja_rostro or caja is caja_t
        texto = (f'{nombre}  {score:.2f}' if nombre != DESCONOCIDO else nombre)
        trazos.append((caja, texto, f'{etiqueta} | #{tid}', color, compacto))

        filas.append((tid, nombre, score, via, color))
        eventos.append((tid, nombre, score, via,
                        'frente' if de_frente else 'espaldas',
                        (x1, y1, x2, y2), conf))

    gestor.olvidar(vivos)
    gestor.envejecer()
    gestor_r.olvidar(vivos)
    return filas, eventos, trazos


def pintar(frame, trazos):
    """Aplica sobre el fotograma los recuadros calculados."""
    ocupados = []
    for caja, texto, etiqueta, color, compacto in trazos:
        dibujar(frame, caja, texto, etiqueta, color, ocupados, compacto)


def main():
    ap = argparse.ArgumentParser(
        description='Identificacion por rostro + re-identificacion por torso.')
    ap.add_argument('--video', required=True)
    ap.add_argument('--guardar')
    ap.add_argument('--csv')
    ap.add_argument('--inicio', type=float, default=0)
    ap.add_argument('--fin', type=float, default=None)
    ap.add_argument('--paso', type=int, default=6)
    ap.add_argument('--ventana', type=int, default=0)
    ap.add_argument('--sin-ventana', action='store_true')
    ap.add_argument('--fluido', action='store_true',
                    help='muestra TODOS los fotogramas repintando el ultimo '
                         'analisis: se ve a velocidad real en vez de a tirones')
    ap.add_argument('--umbral-reid', type=float, default=0,
                    help='exigencia de la re-identificacion por torso. '
                         f'Por defecto {config.UMBRAL_REID} (13 pistas, 92.9 %% '
                         'de precision). Con 0.50 nombra 17 pistas pero baja al '
                         '89.5 %%. El margen y la similitud se ajustan solos.')
    ap.add_argument('--imgsz', type=int, default=0,
                    help=f'resolucion de YOLO (por defecto {config.IMGSZ}); '
                         '640 va casi al doble de rapido pero pierde personas '
                         'lejanas')
    args = ap.parse_args()

    if args.umbral_reid:
        # El margen y la similitud acompanan al umbral con la misma proporcion
        # con la que se calibraron, para no romper el equilibrio entre los tres
        # filtros al mover solo uno.
        u = args.umbral_reid
        config.UMBRAL_REID = u
        config.MARGEN_REID = round(0.18 * u / 0.55, 3)
        config.UMBRAL_SIMILITUD_TORSO = round(0.28 * u / 0.55, 3)
        print(f'Re-identificacion a {u:.2f} / {config.MARGEN_REID} / '
              f'{config.UMBRAL_SIMILITUD_TORSO}')

    if args.imgsz:
        # Cambia la resolucion de YOLO en caliente. No afecta a los modelos:
        # el rostro y el torso se recortan de la imagen original.
        config.IMGSZ = args.imgsz
        print(f'YOLO a {args.imgsz} px (por defecto 960)')

    if not os.path.exists(config.MODELO_IDENT):
        raise SystemExit('Falta el modelo facial (entrenar_desde_video.py).')
    d = joblib.load(config.MODELO_IDENT)
    m_rostro = (d['modelo'], d.get('prototipos'))
    print(f'Rostro: {len(d["modelo"].classes_)} identidades')

    m_torso = (None, None, None)
    if os.path.exists(config.MODELO_REID):
        r = joblib.load(config.MODELO_REID)
        m_torso = (r['modelo'], r.get('prototipos'), r['descriptores'])
        print(f'Torso : {len(r["modelo"].classes_)} identidades '
              f'({"+".join(r["descriptores"])}, galeria video {r["galeria"]})')
        if tuple(r['descriptores']) != tuple(config.DESCRIPTORES_REID):
            print(f'        (config dice {config.DESCRIPTORES_REID}; manda el '
                  'modelo. Reentrena si querias cambiarlo.)')
    else:
        print('Torso : SIN modelo -> solo identificacion facial '
              '(ejecuta entrenar_reid.py)')

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f'No se pudo abrir {args.video}')
    if args.inicio:
        cap.set(cv2.CAP_PROP_POS_MSEC, args.inicio * 1000)
    fps_video = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0

    det = Detector()
    gestor, gestor_r = GestorIdentidades(), GestorReID()
    corrector = None
    if m_torso[0] is not None and config.CORREGIR_SESGO_REID:
        corrector = CorrectorSesgo(len(m_torso[0].classes_))
        print('Correccion de sesgo entre identidades: activada')
    escritor = registro = fcsv = None
    if args.csv:
        os.makedirs(os.path.dirname(os.path.abspath(args.csv)), exist_ok=True)
        fcsv = open(args.csv, 'w', newline='', encoding='utf-8')
        registro = csv.writer(fcsv)
        registro.writerow(['frame', 'tiempo_s', 'pista', 'identidad', 'score',
                           'metodo', 'orientacion', 'x1', 'y1', 'x2', 'y2',
                           'conf_yolo'])

    titulo = 'Identificacion + Re-identificacion'
    n_frame = ancho_ventana = n_proc = 0
    pausa, t0, fps = False, time.time(), 0.0
    trazos, filas = [], []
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
                # Fotograma no analizado. En modo fluido se muestra igualmente,
                # repintando los recuadros del ultimo analisis: la persona se ha
                # movido pocos pixeles en 1/60 de segundo, asi que el desfase no
                # se aprecia, y en cambio el video pasa de ir a tirones a
                # reproducirse a velocidad real.
                if not args.fluido or args.sin_ventana:
                    continue
                pintar(frame, trazos)
                dibujar_hud(frame, filas, fps, n_frame)
            else:
                filas, eventos, trazos = procesar(frame, det, m_rostro,
                                                  m_torso, gestor, gestor_r,
                                                  corrector)
                pintar(frame, trazos)
                if registro:
                    for tid, nom, sc, via, ori, (x1, y1, x2, y2), cf in eventos:
                        registro.writerow([n_frame, f'{t:.3f}', tid, nom,
                                           f'{sc:.4f}', via, ori, x1, y1, x2,
                                           y2, f'{cf:.3f}'])
                fps = 0.9 * fps + 0.1 * (1.0 / max(1e-6, time.time() - t0))
                t0 = time.time()
                dibujar_hud(frame, filas, fps, n_frame)
                n_proc += 1

                if n_proc % 100 == 0:
                    if fcsv:
                        fcsv.flush()
                    pct = f'{100.0 * n_frame / total:5.1f}%' if total else ''
                    print(f'  frame {n_frame:>6} {pct}  t={t:7.1f}s  '
                          f'{fps:4.1f} FPS  personas={len(filas)}', flush=True)

                # Al guardar solo entran los fotogramas analizados, y el mp4 se
                # graba a fps/paso: asi el archivo se reproduce a velocidad real.
                if args.guardar:
                    if escritor is None:
                        os.makedirs(
                            os.path.dirname(os.path.abspath(args.guardar)),
                            exist_ok=True)
                        escritor = cv2.VideoWriter(
                            args.guardar, cv2.VideoWriter_fourcc(*'mp4v'),
                            fps_video / max(1, args.paso),
                            (frame.shape[1], frame.shape[0]))
                    escritor.write(frame)

        if not args.sin_ventana:
            if ancho_ventana == 0:
                ancho_ventana = preparar_ventana(titulo, frame, args.ventana)
            cv2.imshow(titulo, para_mostrar(frame, ancho_ventana))
            k = cv2.waitKey(1) & 0xFF
            if k == ord('q'):
                break
            elif k == ord(' '):
                pausa = not pausa
            elif k == ord('s'):
                os.makedirs(config.DIR_SALIDAS, exist_ok=True)
                ruta = os.path.join(config.DIR_SALIDAS,
                                    f'completo_{n_frame:06d}.png')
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
