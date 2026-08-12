# -*- coding: utf-8 -*-
"""FASE 2 - Vuelca las etiquetas manuales sobre el torsos.csv de un video.

Lee `datos/etiquetas_torso_<video>.csv` -la plantilla que genero
etiquetar_torsos.py y que rellena una persona- y escribe la identidad en la
columna correspondiente de `datos/torsos/<video>/torsos.csv`, que es lo que
consume entrenar_reid.py.

Es un paso aparte y no destructivo: si manana se corrige una etiqueta, basta
editar la plantilla y volver a ejecutar esto. La cosecha de torsos, que cuesta
veinte minutos de video, no hay que repetirla.

Uso:
    python src/aplicar_etiquetas_torso.py --video 2
"""
import argparse
import collections
import csv
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.tracker import DESCONOCIDO


def nombres_validos():
    """Nombres tal como aparecen en el Dataset, para detectar erratas."""
    if not os.path.isdir(config.DIR_FOTOS):
        return set()
    return {d for d in os.listdir(config.DIR_FOTOS)
            if os.path.isdir(os.path.join(config.DIR_FOTOS, d))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video', required=True)
    args = ap.parse_args()

    plantilla = os.path.join(config.DIR_DATOS,
                             f'etiquetas_torso_{args.video}.csv')
    if not os.path.exists(plantilla):
        raise SystemExit(f'Falta {plantilla}. Ejecuta etiquetar_torsos.py.')
    with open(plantilla, encoding='utf-8') as f:
        etiquetas = {}
        for r in csv.DictReader(f):
            nombre = r['identidad'].strip()
            if nombre:
                etiquetas[int(r['pista'])] = (
                    DESCONOCIDO if nombre.upper() == 'DESCONOCIDO' else nombre)
    if not etiquetas:
        raise SystemExit('La plantilla no tiene ninguna identidad rellenada.')

    validos = nombres_validos()
    raros = {n for n in etiquetas.values()
             if n != DESCONOCIDO and validos and n not in validos}
    if raros:
        print('AVISO: estos nombres no coinciden con ninguna carpeta del '
              'Dataset. Una errata aqui crea una identidad fantasma que el '
              'SVM aprende como si fuera otra persona:')
        for n in sorted(raros):
            print(f'    "{n}"')
        print()

    ruta = os.path.join(config.DIR_TORSOS, str(args.video), 'torsos.csv')
    with open(ruta, encoding='utf-8') as f:
        lector = csv.DictReader(f)
        campos = lector.fieldnames
        filas = list(lector)

    cambios = collections.Counter()
    for r in filas:
        t = int(r['pista'])
        if t in etiquetas:
            r['identidad'] = etiquetas[t]
            cambios[etiquetas[t]] += 1

    with open(ruta, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        w.writerows(filas)

    print(f'{len(etiquetas)} pistas etiquetadas -> {ruta}\n')
    print(f'{"identidad":<24}{"torsos":>8}')
    print('-' * 32)
    for n, k in sorted(cambios.items(), key=lambda x: (x[0] == DESCONOCIDO,
                                                       -x[1])):
        print(f'{n:<24}{k:>8}')


if __name__ == '__main__':
    main()
