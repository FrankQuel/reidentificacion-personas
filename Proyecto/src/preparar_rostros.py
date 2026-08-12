# -*- coding: utf-8 -*-
"""Convierte las fotos originales en recortes de rostro alineados y equilibrados.

Trabaja en dos etapas, para no reprocesar 2 000 fotos cada vez que se cambia el
numero de recortes por persona:

  1. EXTRAER   Dataset/<Persona>/*  ->  datos/rostros_todos/<Persona>/
     Recorta TODOS los rostros validos y anota la calidad de cada uno en
     calidad.csv: frontalidad, nitidez y tamano del rostro en la foto original.

  2. APLICAR EL TOPE  datos/rostros_todos/  ->  datos/rostros/
     Copia hasta MAX_IMGS_POR_PERSONA recortes de cada persona, elegidos AL
     AZAR con semilla fija. Quien tenga menos usa todos los que tenga.

Por que un tope y no un numero igual para todas: se midio y mas datos siempre
ayuda, aunque la curva se aplana. Igualar a todas por el minimo (9 recortes)
tira el 89 % del dataset y hunde el accuracy de 0,97 a 0,41.

Por que al azar y no los mejores: entrenar solo con los rostros mas frontales y
nitidos es la PEOR opcion medida (0,411 frente a 0,650 eligiendo al azar). El
modelo nunca aprende a manejar la variacion que si encontrara en el video.

Uso:
    python src/preparar_rostros.py                      # extrae y equilibra
    python src/preparar_rostros.py --solo-equilibrar --por-persona 30
    python src/preparar_rostros.py --revisar            # mosaico de control
"""
import argparse
import csv
import glob
import os
import shutil
import sys

import cv2
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.detector import Detector
from src.imagen_io import escribir as escribir_imagen
from src.imagen_io import leer as leer_imagen
from src.orientation import alinear_rostro, rostro_utilizable

EXTS = ('*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG')
ESCALAS = (1280, 1920)          # se prueba a 1280 y, si no hay rostro, a 1920
DIR_TODOS = os.path.join(config.DIR_DATOS, 'rostros_todos')
CSV_CALIDAD = os.path.join(DIR_TODOS, 'calidad.csv')

# Peso de cada criterio en la nota. La frontalidad pesa mas porque es lo que
# mas afecta al descriptor: un perfil cerrado no distingue a nadie.
PESOS = {'frontalidad': 0.40, 'nitidez': 0.35, 'tamano': 0.25}


def listar(carpeta):
    rutas = []
    for e in EXTS:
        rutas.extend(glob.glob(os.path.join(carpeta, e)))
    return sorted(set(rutas))


# --------------------------------------------------------------------------
# Etapa 1: extraccion
# --------------------------------------------------------------------------
def desvio_frontal(rostro):
    """Cuanto se aparta la nariz del centro entre los ojos, en anchos de ojos."""
    p = rostro.get('puntos')
    if p is None:
        return 0.0
    ojo_d, ojo_i, nariz = p[0], p[1], p[2]
    ancho = abs(ojo_i[0] - ojo_d[0])
    if ancho < 4:
        return 9.9
    return abs(nariz[0] - (ojo_d[0] + ojo_i[0]) / 2.0) / ancho


def nitidez(gris):
    """Varianza del Laplaciano: alta = enfocado, baja = movido o desenfocado."""
    return float(cv2.Laplacian(gris, cv2.CV_64F).var())


def extraer_persona(det, origen, persona):
    """Recorta todos los rostros validos y devuelve sus medidas de calidad."""
    destino = os.path.join(DIR_TODOS, persona)
    os.makedirs(destino, exist_ok=True)
    filas, n = [], 0

    for ruta in listar(origen):
        original = leer_imagen(ruta)
        if original is None:
            continue

        # Dos escalas: 1280 va rapido y basta casi siempre; si el rostro sale
        # pequeno en la foto, se reintenta a 1920.
        r = img = None
        for lado in ESCALAS:
            escala = original
            h, w = original.shape[:2]
            if max(h, w) > lado:
                f = lado / max(h, w)
                escala = cv2.resize(original, None, fx=f, fy=f,
                                    interpolation=cv2.INTER_AREA)
            r = rostro_utilizable(
                det.rostros(escala),
                tolerancia=config.TOLERANCIA_FRONTAL_DATASET)
            img = escala
            if r is not None:
                break
        if r is None:
            continue

        recorte = alinear_rostro(img, r)
        if recorte is None or recorte.size == 0:
            continue
        recorte = cv2.resize(recorte, config.TAM_ROSTRO,
                             interpolation=cv2.INTER_AREA)

        nombre = f'{persona.replace(" ", "_")}_{n:04d}.jpg'
        escribir_imagen(os.path.join(destino, nombre), recorte)
        filas.append({
            'persona': persona,
            'archivo': nombre,
            'desvio': round(desvio_frontal(r), 4),
            'nitidez': round(nitidez(cv2.cvtColor(recorte, cv2.COLOR_BGR2GRAY)), 1),
            'lado_original': int(r['caja'][2]),
            'score_yunet': round(r['score'], 4),
        })
        n += 1

    return filas


def extraer_todo(persona_unica=None):
    det = Detector()
    carpetas = sorted(d for d in os.listdir(config.DIR_FOTOS)
                      if os.path.isdir(os.path.join(config.DIR_FOTOS, d)))
    if persona_unica:
        carpetas = [c for c in carpetas if c == persona_unica]

    os.makedirs(DIR_TODOS, exist_ok=True)
    todas = []
    print(f'{"persona":<24}{"fotos":>8}{"recortes":>10}{"sin rostro":>12}')
    print('-' * 54)
    for carpeta in carpetas:
        persona = config.ALIAS_PERSONAS.get(carpeta, carpeta)
        origen = os.path.join(config.DIR_FOTOS, carpeta)
        filas = extraer_persona(det, origen, persona)
        crudas = len(listar(origen))
        print(f'{persona:<24}{crudas:>8}{len(filas):>10}'
              f'{crudas - len(filas):>12}', flush=True)
        todas.extend(filas)
    print('-' * 54)
    print(f'Total extraido: {len(todas)} recortes  ->  {DIR_TODOS}')

    if todas:
        with open(CSV_CALIDAD, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(todas[0].keys()))
            w.writeheader()
            w.writerows(todas)
    return todas


# --------------------------------------------------------------------------
# Etapa 2: equilibrado
# --------------------------------------------------------------------------
def nota_calidad(filas):
    """Nota 0-1 por recorte, normalizando DENTRO de cada persona.

    Se normaliza por persona y no globalmente porque el objetivo es ordenar los
    recortes de cada una entre si. Penalizar a alguien por haber usado un
    telefono peor no ayuda: igual hay que elegir sus mejores fotos.
    """
    por_persona = {}
    for f in filas:
        por_persona.setdefault(f['persona'], []).append(f)

    for grupo in por_persona.values():
        nit = np.array([f['nitidez'] for f in grupo], dtype=float)
        lado = np.array([f['lado_original'] for f in grupo], dtype=float)
        des = np.array([f['desvio'] for f in grupo], dtype=float)

        def escalar(v):
            lo, hi = np.percentile(v, 5), np.percentile(v, 95)
            return np.clip((v - lo) / (hi - lo), 0, 1) if hi > lo \
                else np.ones_like(v)

        frontalidad = 1.0 - np.clip(des / config.TOLERANCIA_FRONTAL_DATASET, 0, 1)
        notas = (PESOS['frontalidad'] * frontalidad
                 + PESOS['nitidez'] * escalar(nit)
                 + PESOS['tamano'] * escalar(lado))
        for f, nota in zip(grupo, notas):
            f['calidad'] = float(nota)
    return por_persona


def equilibrar(por_persona, por_persona_n=None):
    """Aplica el tope de recortes por persona y copia a datos/rostros/.

    Quien tenga menos del tope usa todos los que tenga.

    La seleccion es ALEATORIA con semilla fija, no por calidad. Medido sobre un
    test comun que incluye casos faciles y dificiles:
        6 mejores por persona  -> accuracy 0,411
        6 al azar por persona  -> accuracy 0,650
    Quedarse con los rostros mas frontales y nitidos es la PEOR opcion: el
    modelo nunca aprende a manejar la variacion que si encontrara en el video.
    Peor aun, si el conjunto de prueba tambien se compone de recortes faciles,
    el accuracy sale 1,0000 y oculta que sobre el resto acierta el 33 %.

    La nota de calidad se conserva porque sirve para el informe y para elegir
    los ejemplos del mosaico de control, pero NO decide que entra al modelo.
    """
    disponibles = {p: len(g) for p, g in por_persona.items()}
    n = por_persona_n or config.MAX_IMGS_POR_PERSONA
    limita = [p for p, c in disponibles.items() if c < n]

    if os.path.isdir(config.DIR_ROSTROS):
        shutil.rmtree(config.DIR_ROSTROS)

    rng = np.random.default_rng(42)
    total = 0
    print(f'\n{"persona":<24}{"disponibles":>13}{"elegidos":>10}'
          f'{"calidad media":>15}')
    print('-' * 64)
    for persona, grupo in sorted(por_persona.items()):
        if len(grupo) <= n:
            elegidos = list(grupo)
        else:
            elegidos = [grupo[i] for i in rng.permutation(len(grupo))[:n]]
        destino = os.path.join(config.DIR_ROSTROS, persona)
        os.makedirs(destino, exist_ok=True)
        for i, f in enumerate(elegidos):
            shutil.copy2(
                os.path.join(DIR_TODOS, persona, f['archivo']),
                os.path.join(destino,
                             f'{persona.replace(" ", "_")}_{i:04d}.jpg'))
        media = float(np.mean([f['calidad'] for f in elegidos]))
        aviso = '  <-- por debajo del tope' if persona in limita else ''
        total += len(elegidos)
        print(f'{persona:<24}{len(grupo):>13}{len(elegidos):>10}'
              f'{media:>15.3f}{aviso}')
    print('-' * 64)
    print(f'{len(por_persona)} personas, tope {n} por persona = '
          f'{total} imagenes  ->  {config.DIR_ROSTROS}')
    return n


def leer_csv():
    if not os.path.exists(CSV_CALIDAD):
        return None
    with open(CSV_CALIDAD, encoding='utf-8') as f:
        filas = list(csv.DictReader(f))
    for x in filas:
        x['desvio'] = float(x['desvio'])
        x['nitidez'] = float(x['nitidez'])
        x['lado_original'] = int(x['lado_original'])
    return filas


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description='Extrae y equilibra los recortes de rostro del dataset.')
    ap.add_argument('--persona', help='extraer solo esta carpeta')
    ap.add_argument('--por-persona', type=int,
                    help='recortes por persona (por defecto, el minimo del grupo)')
    ap.add_argument('--solo-equilibrar', action='store_true',
                    help='no vuelve a extraer, reutiliza datos/rostros_todos')
    ap.add_argument('--revisar', action='store_true',
                    help='mosaico de control de lo elegido')
    args = ap.parse_args()

    if not os.path.isdir(config.DIR_FOTOS):
        print('No existe', config.DIR_FOTOS)
        return

    if args.solo_equilibrar:
        filas = leer_csv()
        if not filas:
            print('No hay extraccion previa. Ejecuta sin --solo-equilibrar.')
            return
        print(f'Reutilizando {len(filas)} recortes ya extraidos.')
    else:
        filas = extraer_todo(args.persona)
        if not filas:
            print('No se extrajo ningun rostro.')
            return

    equilibrar(nota_calidad(filas), args.por_persona)

    if args.revisar:
        mostrar_mosaico()


def mostrar_mosaico(por_persona=10):
    """Hoja de contactos para verificar los recortes elegidos."""
    filas = []
    for persona in sorted(os.listdir(config.DIR_ROSTROS)):
        carpeta = os.path.join(config.DIR_ROSTROS, persona)
        if not os.path.isdir(carpeta):
            continue
        imgs = [leer_imagen(p) for p in listar(carpeta)[:por_persona]]
        imgs = [cv2.resize(i, (96, 96)) for i in imgs if i is not None]
        if not imgs:
            continue
        while len(imgs) < por_persona:
            imgs.append(np.zeros((96, 96, 3), np.uint8))
        etiqueta = np.zeros((96, 200, 3), np.uint8)
        cv2.putText(etiqueta, persona[:24], (5, 52),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        filas.append(cv2.hconcat([etiqueta] + imgs))
    if filas:
        ruta = os.path.join(config.DIR_SALIDAS, 'rostros_dataset.png')
        os.makedirs(config.DIR_SALIDAS, exist_ok=True)
        escribir_imagen(ruta, cv2.vconcat(filas))
        print('Mosaico de control ->', ruta)


if __name__ == '__main__':
    main()
