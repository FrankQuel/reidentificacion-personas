# -*- coding: utf-8 -*-
"""Consolidacion temporal de la identidad y memoria de orientacion.

En un fotograma suelto el clasificador puede equivocarse; sostenidamente a lo
largo de quince, practicamente no. ByteTrack mantiene un track_id estable
mientras la persona sea visible, y esta clase acumula los votos de ese track.
"""
import os
import sys
from collections import defaultdict, deque

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

DESCONOCIDO = 'Desconocido'


class GestorIdentidades:
    def __init__(self, ventana=None, votos_min=None):
        self.ventana = ventana or config.VENTANA_VOTOS
        self.votos_min = votos_min or config.VOTOS_MIN
        self.historial = defaultdict(lambda: deque(maxlen=self.ventana))
        self.confirmados = {}   # track_id -> nombre ya consolidado (histeresis)
        self.frescura = {}      # track_id -> fotogramas que aun cuenta de frente
        self.caja_rostro = {}   # track_id -> ultima caja de rostro conocida
        self.inicio_caja = {}   # track_id -> (alto, y_pies) al aparecer
        self.ultima_caja = defaultdict(lambda: deque(maxlen=8))

    # ------------------------------------------------------------- identidad
    def votar(self, track_id, nombre, score):
        if track_id is not None:
            self.historial[track_id].append((nombre, score))

    def identidad(self, track_id):
        """(nombre, score, n_votos) consolidados por votacion, con histeresis.

        Ademas del recuento se exige CONSISTENCIA: que una fraccion minima de
        los votos respalde al ganador. Una persona registrada recibe casi
        siempre el mismo nombre; alguien ajeno salta entre clases parecidas.

        Poner un nombre y quitarlo no cuestan lo mismo. Confirmar exige
        CONSISTENCIA_MIN; una vez confirmado, el nombre solo se suelta si el
        respaldo cae por debajo de CONSISTENCIA_SUELTA. Es lo que evita que unos
        pocos fotogramas malos --al pasar pegado a la camara, donde el rostro se
        ve desde abajo-- borren varios segundos de acuerdo. A alguien ajeno no
        le beneficia: nunca llega a confirmarse.
        """
        votos = self.historial.get(track_id)
        if not votos or len(votos) < self.votos_min:
            return DESCONOCIDO, 0.0, len(votos or ())

        conocidos = [(n, s) for n, s in votos if n != DESCONOCIDO]
        if conocidos:
            puntajes = defaultdict(float)
            for n, s in conocidos:
                puntajes[n] += s
            nombre = max(puntajes, key=puntajes.get)
            apoyo = [s for n, s in conocidos if n == nombre]
            if len(apoyo) / len(votos) >= config.CONSISTENCIA_MIN:
                self.confirmados[track_id] = nombre
                return nombre, sum(apoyo) / len(apoyo), len(votos)

        # Sin respaldo suficiente para confirmar: solo sobrevive el nombre que
        # YA estaba confirmado, y mientras conserve un respaldo minimo.
        previo = self.confirmados.get(track_id)
        if previo is not None:
            apoyo = [s for n, s in conocidos if n == previo]
            if len(apoyo) / len(votos) >= config.CONSISTENCIA_SUELTA:
                return previo, sum(apoyo) / len(apoyo), len(votos)
            del self.confirmados[track_id]
        return DESCONOCIDO, 0.0, len(votos)

    # ----------------------------------------------------------- orientacion
    def marcar_rostro(self, track_id, caja):
        """Registra que a esta persona se le vio la cara en este fotograma."""
        if track_id is not None:
            self.frescura[track_id] = config.PERSISTENCIA_ROSTRO
            self.caja_rostro[track_id] = caja

    def rostro_fresco(self, track_id):
        """Ultima caja de rostro si se le vio hace pocos fotogramas.

        YuNet falla de forma intermitente: sin esta memoria el cuadro saltaria
        del rostro a la persona y de vuelta varias veces por segundo.
        """
        return (self.caja_rostro.get(track_id)
                if self.frescura.get(track_id, 0) > 0 else None)

    def marcar_caja(self, track_id, alto, y_pies):
        if track_id is None:
            return
        self.ultima_caja[track_id].append((float(alto), float(y_pies)))
        self.inicio_caja.setdefault(track_id, (float(alto), float(y_pies)))

    def se_acerca(self, track_id):
        """True si la persona viene hacia la camara.

        Se compara contra el INICIO de la pista, no contra una ventana corta:
        a veinte metros alguien caminando crece un 3 % por segundo y con
        ventanas cortas ese crecimiento se pierde entre el ruido del detector.
        """
        h = self.ultima_caja.get(track_id)
        ini = self.inicio_caja.get(track_id)
        if not h or ini is None or len(h) < config.MIN_MUESTRAS_AREA:
            return False
        alto_n = sum(d[0] for d in h) / len(h)
        pies_n = sum(d[1] for d in h) / len(h)
        alto_v, pies_v = ini
        crece = alto_v > 0 and alto_n / alto_v >= config.CRECIMIENTO_MIN
        baja = (pies_n - pies_v) >= config.BAJADA_MIN * max(alto_n, 1)
        return crece or baja

    # ------------------------------------------------------------ mantenimiento
    def envejecer(self):
        for tid in list(self.frescura):
            self.frescura[tid] -= 1
            if self.frescura[tid] <= 0:
                del self.frescura[tid]

    def olvidar(self, vivos):
        vivos = set(vivos)
        for tid in list(self.historial):
            if tid not in vivos:
                del self.historial[tid]
                self.confirmados.pop(tid, None)
                self.frescura.pop(tid, None)
                self.caja_rostro.pop(tid, None)
                self.inicio_caja.pop(tid, None)
                self.ultima_caja.pop(tid, None)
