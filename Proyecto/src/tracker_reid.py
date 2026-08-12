# -*- coding: utf-8 -*-
"""FASE 2 - Consolidacion temporal de la re-identificacion.

Clase propia y no una modificacion de `GestorIdentidades`: la fase 1 no se toca,
y ademas los dos problemas no piden lo mismo. La re-identificacion necesita una
ventana mas larga y mas votos porque la ropa es mucho menos discriminante que
una cara -dos sudaderas grises son casi el mismo vector-, pero no necesita nada
de la memoria de orientacion, que ahi la resuelve el rostro.
"""
import os
import sys
from collections import defaultdict, deque

import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

DESCONOCIDO = 'Desconocido'


class CorrectorSesgo:
    """Corrige el sesgo del SVM hacia unas identidades sobre otras.

    El problema, medido sobre el video 4: Persona 13 sale con precision 0.223
    y recall 0.850 -el modelo le adjudica casi todo lo dudoso- mientras Persona 14
    Persona 14 sale con precision 0.684 y recall 0.112: cuando el modelo lo elige
    acierta, pero casi nunca lo elige. No es falta de informacion, es que en un
    espacio saturado la frontera se coloca mal y unas clases absorben las
    predicciones de otras.

    La correccion es la Z-norm clasica de biometria, adaptada a que el vector
    siga siendo una distribucion de probabilidad para que los umbrales sigan
    significando lo mismo: cada clase se divide por su media acumulada y se
    renormaliza. Si una identidad se esta llevando mas probabilidad de la que le
    toca, se la penaliza sola.

    Es ONLINE y por tanto legitima: solo usa los fotogramas ya vistos, nunca el
    futuro ni las etiquetas. Ademas debe serlo, porque el sesgo resulto ser
    especifico de cada camara: calibrar con otro video empeoraba el resultado.

    Medido sobre el video 4 (galeria 1+2, camara nunca vista):
        sin correccion   accuracy 0.5075   macro-F1 0.5262   ajenos colados 5.5 %
        con correccion   accuracy 0.5669   macro-F1 0.5777   ajenos colados 1.6 %
    Mejora a las cinco identidades problematicas a la vez y ademas rechaza mejor
    a la gente ajena.
    """

    def __init__(self, n_clases, calentamiento=None):
        self.calentamiento = (config.CALENTAMIENTO_SESGO
                              if calentamiento is None else calentamiento)
        # Se arranca desde la distribucion uniforme con el peso del
        # calentamiento: hasta reunir suficientes observaciones la correccion
        # es casi neutra, en vez de disparatada por falta de datos.
        self.suma = np.full(n_clases, 1.0 / n_clases) * self.calentamiento
        self.n = float(self.calentamiento)

    def __call__(self, probs):
        media = self.suma / self.n
        self.suma += probs
        self.n += 1
        q = probs / np.maximum(media, 1e-6)
        s = q.sum()
        return q / s if s > 0 else probs


class GestorReID:
    def __init__(self, ventana=None, votos_min=None, consistencia=None):
        self.ventana = ventana or config.VENTANA_VOTOS_REID
        self.votos_min = votos_min or config.VOTOS_MIN_REID
        self.consistencia = (config.CONSISTENCIA_MIN_REID
                             if consistencia is None else consistencia)
        self.historial = defaultdict(lambda: deque(maxlen=self.ventana))
        self.confirmados = {}   # track_id -> nombre ya consolidado

    def votar(self, track_id, nombre, score):
        if track_id is not None:
            self.historial[track_id].append((nombre, score))

    def identidad(self, track_id):
        """(nombre, score, n_votos) por votacion, con histeresis.

        La consistencia se mide sobre los votos QUE DIERON NOMBRE, no sobre
        todos. Un "Desconocido" del torso significa "esta imagen es ambigua"
        -de perfil, lejos, a contraluz-, no "es un extrano"; con un acierto del
        28 % por fotograma, pedir el 60 % de todos los votos hace que el nombre
        parpadee sin parar. Lo que impide que unos pocos fotogramas afortunados
        bauticen a un desconocido es el minimo ABSOLUTO de votos con nombre.
        """
        votos = self.historial.get(track_id)
        if not votos or len(votos) < self.votos_min:
            return DESCONOCIDO, 0.0, len(votos or ())

        conocidos = [(n, s) for n, s in votos if n != DESCONOCIDO]
        nombre = None
        if conocidos:
            puntajes = defaultdict(float)
            for n, s in conocidos:
                puntajes[n] += s
            nombre = max(puntajes, key=puntajes.get)
            apoyo = [s for n, s in conocidos if n == nombre]
            if (len(apoyo) >= config.VOTOS_NOMBRADOS_MIN
                    and len(apoyo) / len(conocidos) >= self.consistencia):
                self.confirmados[track_id] = nombre
                return nombre, sum(apoyo) / len(apoyo), len(votos)

        # Ya confirmado antes: se conserva mientras conserve respaldo, PERO no
        # si otro nombre lo esta superando. Sin esa segunda condicion, un nombre
        # equivocado se sostenia varios segundos aunque el correcto ya fuese
        # mayoritario: medido sobre la pista 248 del video 4, Persona 05
        # aparecia como Persona 13 durante 4,2 s. Mas vale un hueco sin nombre
        # que un nombre que ya sabemos que va perdiendo.
        previo = self.confirmados.get(track_id)
        if previo is not None:
            apoyo = [s for n, s in conocidos if n == previo]
            lidera_otro = (nombre is not None and nombre != previo
                           and sum(1 for n, _ in conocidos if n == nombre)
                           > len(apoyo))
            if (conocidos and not lidera_otro
                    and len(apoyo) / len(conocidos)
                    >= config.CONSISTENCIA_SUELTA_REID):
                return previo, sum(apoyo) / len(apoyo), len(votos)
            if not conocidos:
                # Ventana entera sin evidencia: se conserva el nombre, porque
                # la ropa no cambia porque la persona se aleje o se cruce con
                # otra. Solo se suelta ante evidencia CONTRARIA.
                return previo, 0.0, len(votos)
            del self.confirmados[track_id]
        return DESCONOCIDO, 0.0, len(votos)

    def sembrar(self, track_id, nombre, score=1.0, n=None):
        """Siembra la ventana con la identidad que el ROSTRO ya confirmo.

        Cuando alguien identificado de frente se da la vuelta, su ropa no ha
        cambiado: seria absurdo empezar de cero. Sembrar los votos hace que el
        cambio de recuadro sea inmediato en lugar de pasar por unos segundos de
        'Desconocido' en mitad del giro.
        """
        if track_id is None:
            return
        h = self.historial[track_id]
        if any(n_ == nombre for n_, _ in h):
            return
        for _ in range(n or self.votos_min):
            h.append((nombre, score))

    def olvidar(self, vivos):
        vivos = set(vivos)
        for tid in list(self.historial):
            if tid not in vivos:
                del self.historial[tid]
                self.confirmados.pop(tid, None)
