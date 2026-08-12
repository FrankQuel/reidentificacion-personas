# -*- coding: utf-8 -*-
"""Contrasta la traza de ejecutar_video.py con las etiquetas verificadas a mano.

Solo es valido si ejecutar_video.py corrio con el MISMO --paso que uso
evaluar_identificacion.py (6 por defecto): los identificadores de ByteTrack
dependen de la secuencia de fotogramas analizada, asi que con otro muestreo las
pistas dejan de ser comparables.

Aun con el mismo paso los numeros pueden estar DESPLAZADOS: el contador de
ByteTrack no se reinicia entre videos, asi que una pasada que analizo antes
otros videos empieza el video 3 con el contador adelantado. La secuencia es la
misma, solo corrida. El desplazamiento se detecta solo (--offset auto).

Se mide sobre la PISTA, no sobre el fotograma, porque es lo que ve el usuario:
un nombre estable sobre una persona mientras cruza el encuadre.

Uso:
    python src/verificar_traza.py --csv salidas/traza_v3.csv --video 3
"""
import argparse
import collections
import csv
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

DESCONOCIDO = 'Desconocido'


def cargar_etiquetas(video):
    """Pista -> identidad verificada a mano.

    En el CSV la gente ajena se anoto como 'DESCONOCIDO'; se normaliza al valor
    que usa el sistema para que la comparacion no falle por las mayusculas.
    """
    ruta = os.path.join(config.DIR_DATOS, 'etiquetas.csv')
    with open(ruta, encoding='utf-8') as f:
        return {int(x['pista']):
                (DESCONOCIDO if x['identidad'].strip().upper() == 'DESCONOCIDO'
                 else x['identidad'])
                for x in csv.DictReader(f) if x['video'] == str(video)}


def detectar_offset(pistas_traza, pistas_verdad):
    """Desplazamiento constante entre ambas numeraciones de pista.

    Se prueba cada diferencia posible y se elige la que hace coincidir mas
    pistas. Como la secuencia es la misma y solo cambia el origen del contador,
    el desplazamiento correcto destaca con mucha diferencia sobre el resto.
    """
    if not pistas_traza or not pistas_verdad:
        return 0, 0
    conteo = collections.Counter(v - t for t in pistas_traza
                                 for v in pistas_verdad)
    off, apoyo = conteo.most_common(1)[0]
    return (off, apoyo) if apoyo >= 3 else (0, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', required=True)
    ap.add_argument('--video', required=True)
    ap.add_argument('--offset', default='auto',
                    help='desplazamiento de numeracion; "auto" lo deduce')
    args = ap.parse_args()

    verdad = cargar_etiquetas(args.video)
    with open(args.csv, encoding='utf-8') as f:
        filas = list(csv.DictReader(f))

    if args.offset == 'auto':
        off, apoyo = detectar_offset({int(r['pista']) for r in filas},
                                     set(verdad))
        if off:
            print(f'Desplazamiento de numeracion detectado: +{off} '
                  f'({apoyo} pistas coinciden)\n')
    else:
        off = int(args.offset)
    if off:
        for r in filas:
            r['pista'] = str(int(r['pista']) + off)

    # Nombre dominante de cada pista y cuantos fotogramas lleva etiqueta
    nombres = collections.defaultdict(collections.Counter)
    frentes = collections.Counter()
    total = collections.Counter()
    for r in filas:
        t = int(r['pista'])
        nombres[t][r['identidad']] += 1
        total[t] += 1
        if r['orientacion'] == 'frente':
            frentes[t] += 1

    print(f'traza: {len(filas)} detecciones | '
          f'{len(total)} pistas | {len(verdad)} etiquetadas\n')

    aciertos = fallos = mudos = colados = rechazados = 0
    print(f'{"pista":>7}{"esperado":>22}{"mostrado":>22}'
          f'{"frames":>8}{"cobertura":>11}')
    print('-' * 72)
    for t in sorted(verdad):
        esperado = verdad[t]
        if t not in nombres:
            print(f'{t:>7}{esperado:>22}{"(no aparece)":>22}')
            continue
        c = nombres[t]
        conocidos = [(n, k) for n, k in c.items() if n != DESCONOCIDO]
        mostrado = (max(conocidos, key=lambda x: x[1])[0] if conocidos
                    else DESCONOCIDO)
        # Cobertura: fraccion de los fotogramas de la pista en los que la
        # persona lleva su nombre puesto. El resto son fotogramas en los que
        # aun no hay votos suficientes o el rostro no era utilizable.
        cob = sum(k for _, k in conocidos) / max(1, total[t])

        if esperado == DESCONOCIDO:
            ok = mostrado == DESCONOCIDO
            rechazados += ok
            colados += not ok
        else:
            ok = mostrado == esperado
            if mostrado == DESCONOCIDO:
                mudos += 1
            elif ok:
                aciertos += 1
            else:
                fallos += 1
        print(f'{t:>7}{esperado:>22}{mostrado:>22}{total[t]:>8}'
              f'{cob:>10.0%}  {"OK " if ok else "<- "}')

    n_con = aciertos + fallos + mudos
    n_des = rechazados + colados
    print('-' * 72)
    print(f'CONOCIDOS ({n_con} pistas)')
    print(f'  con su nombre correcto : {aciertos}/{n_con}')
    print(f'  con nombre equivocado  : {fallos}/{n_con}')
    print(f'  sin nombre             : {mudos}/{n_con}')
    print(f'AJENOS AL GRUPO ({n_des} pistas)')
    print(f'  rechazados             : {rechazados}/{n_des}')
    print(f'  colados con un nombre  : {colados}/{n_des}')

    # Pistas que NO estaban etiquetadas y aun asi recibieron nombre:
    # son personas ajenas al grupo, no deberian tener ninguno.
    intrusos = [(t, c.most_common(1)[0][0]) for t, c in nombres.items()
                if t not in verdad
                and any(n != DESCONOCIDO for n in c)
                and c.most_common(1)[0][0] != DESCONOCIDO]
    print(f'\npistas no etiquetadas que reciben nombre: {len(intrusos)}')
    for t, n_ in intrusos[:20]:
        print(f'    pista {t}: {n_}')


if __name__ == '__main__':
    main()
