# -*- coding: utf-8 -*-
"""FASE 2 - Entrenamiento y ablacion del SVM de re-identificacion.

Protocolo de particion por camara, el mismo que se valido en la fase 1 y el
estandar de Market-1501 / DukeMTMC:

    galeria  ->  video 1   (torsos matriculados por el rostro)
    consulta ->  video 3   (otra camara, otro angulo, nunca vista)

Reconocer a alguien visto por otra camara ES la tarea, asi que esto no es fuga.
Lo que si seria fuga: construir la galeria con el mismo video que se mide.

Ablacion obligatoria (lamina 25 del Ing.): solo LBP, solo HoG, solo HSV y las
fusiones. La lamina autoriza explicitamente la "seleccion de caracteristicas",
asi que la combinacion final la decide la medicion, no la costumbre.

Metricas: accuracy y macro-F1 del clasificador, mas Rank-1, Rank-5 y mAP por
recuperacion sobre la galeria, que es lo que se reporta en re-identificacion.
Ademas se evalua POR SEPARADO la vista de frente y la de espaldas, que es lo
que exige la lamina de evaluacion.

Uso:
    python src/entrenar_reid.py                       # ablacion completa
    python src/entrenar_reid.py --galeria 1 --consulta 3
    python src/entrenar_reid.py --solo lbp,hsv        # entrena y guarda
"""
import argparse
import csv
import os
import sys

import joblib
import numpy as np
from sklearn.metrics import f1_score

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src import dataset
from src.features_torso import features_reid
from src.imagen_io import leer as leer_imagen
from src.tracker import DESCONOCIDO

COMBINACIONES = [('lbp',), ('hog',), ('hsv',),
                 ('lbp', 'hsv'), ('hog', 'hsv'), ('lbp', 'hog'),
                 ('lbp', 'hog', 'hsv')]


def cargar(video, cuales, grupos=None):
    """(X, y, pistas, vistas) de los torsos con identidad confirmada.

    `grupos` filtra por 'con_cara' (los que el rostro avalo en ese mismo
    fotograma, o sea la galeria) y 'sin_cara' (aquellos en los que el rostro no
    pudo, que son los que la re-identificacion tiene que resolver).
    """
    base = os.path.join(config.DIR_TORSOS, str(video))
    ruta = os.path.join(base, 'torsos.csv')
    if not os.path.exists(ruta):
        raise SystemExit(f'Falta {ruta}. Ejecuta preparar_torsos.py --video ...')
    X, y, pistas, vistas = [], [], [], []
    with open(ruta, encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if r['identidad'] == DESCONOCIDO:
                continue
            if grupos and r['grupo'] not in grupos:
                continue
            im = leer_imagen(os.path.join(
                base, f'pista_{int(r["pista"]):04d}', r['archivo']))
            if im is None:
                continue
            X.append(features_reid(im, cuales))
            y.append(r['identidad'])
            pistas.append(int(r['pista']))
            vistas.append(r['vista'])
    return (np.array(X), np.array(y), np.array(pistas), np.array(vistas))


def recuperacion(modelo, Xg, yg, Xq, yq, rangos=(1, 5)):
    """Rank-k y mAP por recuperacion, al estilo Market-1501.

    Cada consulta ordena TODA la galeria por similitud coseno en el espacio del
    SVM (escalado + PCA). Rank-k mira si el primer acierto cae en el top-k; mAP
    promedia la precision media de cada consulta sobre toda la lista, asi que
    penaliza que los aciertos aparezcan tarde aunque el primero sea correcto.
    """
    Zg = modelo[:-1].transform(Xg)
    Zq = modelo[:-1].transform(Xq)
    Zg /= np.maximum(np.linalg.norm(Zg, axis=1, keepdims=True), 1e-9)
    Zq /= np.maximum(np.linalg.norm(Zq, axis=1, keepdims=True), 1e-9)

    sim = Zq @ Zg.T
    orden = np.argsort(-sim, axis=1)
    aciertos = (yg[orden] == yq[:, None])

    ranks = []
    for k in rangos:
        ranks.append(float(np.mean(aciertos[:, :k].any(axis=1))))

    aps = []
    for fila in aciertos:
        rel = np.flatnonzero(fila)
        if not len(rel):
            aps.append(0.0)
            continue
        precisiones = (np.arange(1, len(rel) + 1) / (rel + 1))
        aps.append(float(precisiones.mean()))
    return ranks, float(np.mean(aps))


def pistas_ajenas_verificadas(video):
    """Pistas que una persona marco explicitamente como DESCONOCIDO.

    Sin esto se colarian las pistas cortas que nunca se llegaron a revisar, y
    algunas son fragmentos de los propios 15: contarlas como ajenas infla el
    numero de coladas y hace la medicion mas pesimista de lo que es.
    """
    ruta = os.path.join(config.DIR_DATOS, f'etiquetas_torso_{video}.csv')
    if not os.path.exists(ruta):
        return None
    with open(ruta, encoding='utf-8') as f:
        return {int(r['pista']) for r in csv.DictReader(f)
                if r['identidad'].strip().upper() == 'DESCONOCIDO'}


def cargar_ajenos(video, cuales, grupos=('sin_cara',), maximo=1200):
    """Torsos de gente que no pertenece al grupo.

    El SVM es cerrado: sin filtros les pondria igualmente el nombre mas
    parecido. Medir cuantos se cuelan es tan importante como medir el acierto, y
    en el intento anterior del proyecto fue justo el fallo grave.
    """
    base = os.path.join(config.DIR_TORSOS, str(video))
    verificadas = pistas_ajenas_verificadas(video)
    X = []
    with open(os.path.join(base, 'torsos.csv'), encoding='utf-8') as f:
        filas = [r for r in csv.DictReader(f)
                 if r['identidad'] == DESCONOCIDO and r['grupo'] in grupos
                 and (verificadas is None or int(r['pista']) in verificadas)]
    rng = np.random.default_rng(42)
    if len(filas) > maximo:
        filas = [filas[i] for i in sorted(rng.choice(len(filas), maximo,
                                                     replace=False))]
    for r in filas:
        im = leer_imagen(os.path.join(
            base, f'pista_{int(r["pista"]):04d}', r['archivo']))
        if im is not None:
            X.append(features_reid(im, cuales))
    return np.array(X)


def decidir(modelo, protos, X, umbral, margen, umbral_sim):
    """Aplica los tres filtros. Devuelve (nombres, aceptado)."""
    probs = modelo.predict_proba(X)
    orden = np.argsort(-probs, axis=1)
    mejor = probs[np.arange(len(X)), orden[:, 0]]
    segundo = probs[np.arange(len(X)), orden[:, 1]]
    nombres = modelo.classes_[orden[:, 0]]
    sims = (np.array([dataset.similitud_prototipo(modelo, protos, x, n)
                      for x, n in zip(X, nombres)])
            if protos else np.ones(len(X)))
    ok = (mejor >= umbral) & ((mejor - segundo) >= margen) & (sims >= umbral_sim)
    return nombres, ok


def cargar_galeria(videos, cuales):
    """Galeria a partir de uno o varios videos.

    Por video se prefieren los torsos avalados por el rostro; si ese video no
    tiene ninguno -porque nadie ensena la cara, como en el 2 y el 4- se usan
    todos, que ahi la etiqueta viene de la revision manual.

    Combinar un video frontal con uno dorsal es lo que permite que el sistema
    reconozca a alguien tanto de frente como de espaldas: la prenda no es el
    mismo objeto por delante que por detras, asi que la galeria necesita las dos
    caras de cada persona.
    """
    Xs, ys, gs = [], [], []
    for v in videos:
        X, y, g, _ = cargar(v, cuales, grupos=('con_cara',))
        if not len(X):
            X, y, g, _ = cargar(v, cuales)
        if len(X):
            Xs.append(X)
            ys.append(y)
            # Los track_id se repiten entre videos: se prefijan para que no
            # se confundan dos pistas distintas como si fueran la misma.
            gs.append(np.array([f'{v}_{t}' for t in g]))
    if not Xs:
        return np.array([]), np.array([]), np.array([])
    return np.vstack(Xs), np.concatenate(ys), np.concatenate(gs)


def recuperacion_cruda(Xg, yg, Xq, yq, rangos=(1, 5)):
    """Lo mismo pero SIN SVM: coseno directo sobre el vector de caracteristicas.

    Separa dos preguntas que es facil confundir. Si el Rank-1 crudo es alto y el
    del SVM bajo, el descriptor SI lleva la informacion y el problema esta en el
    clasificador (escalado, PCA, hiperparametros). Si el crudo tambien es bajo,
    el descriptor no sirve para esta tarea y no hay ajuste que lo salve.
    """
    Zg = Xg / np.maximum(np.linalg.norm(Xg, axis=1, keepdims=True), 1e-9)
    Zq = Xq / np.maximum(np.linalg.norm(Xq, axis=1, keepdims=True), 1e-9)
    aciertos = (yg[np.argsort(-(Zq @ Zg.T), axis=1)] == yq[:, None])
    return [float(np.mean(aciertos[:, :k].any(axis=1))) for k in rangos]


def evaluar(cuales, Xg, yg, gg, Xq, yq, oq, C=10.0, verboso=False):
    modelo = dataset.construir_svm(C=C, pca=dataset.pca_efectivo(Xg))
    modelo.fit(Xg, yg)
    pred = modelo.predict(Xq)
    acc = float(np.mean(pred == yq))
    macro = float(np.mean([f1_score(yq == c, pred == c, zero_division=0)
                           for c in sorted(set(yq))]))
    (r1, r5), mapa = recuperacion(modelo, Xg, yg, Xq, yq)

    por_vista = {}
    for vista in ('frente', 'espaldas'):
        m = oq == vista
        if m.sum():
            por_vista[vista] = (int(m.sum()), float(np.mean(pred[m] == yq[m])))

    c1, c5 = recuperacion_cruda(Xg, yg, Xq, yq)

    if verboso:
        from sklearn.metrics import classification_report
        print(classification_report(yq, pred, zero_division=0))
    return modelo, dict(acc=acc, macro=macro, r1=r1, r5=r5, mapa=mapa,
                        c1=c1, c5=c5, dim=Xg.shape[1], por_vista=por_vista)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--galeria', default='1',
                    help='uno o varios videos separados por coma, p. ej. 1,2')
    ap.add_argument('--consulta', default='3')
    ap.add_argument('--solo', help='p. ej. lbp,hsv : entrena solo esa fusion')
    ap.add_argument('--C', type=float, default=10.0)
    args = ap.parse_args()

    combos = ([tuple(args.solo.split(','))] if args.solo else COMBINACIONES)
    videos_galeria = [v.strip() for v in str(args.galeria).split(',')]
    print(f'galeria: video(s) {", ".join(videos_galeria)}   '
          f'consulta: video {args.consulta}\n')

    resultados = {}
    for cuales in combos:
        # Consulta: siempre torsos en los que el rostro NO pudo identificar, que
        # es el caso que la re-identificacion existe para resolver. Medir sobre
        # torsos con cara visible seria hacerse trampas: ahi ya responde la
        # fase 1, y con mejor acierto.
        Xg, yg, gg = cargar_galeria(videos_galeria, cuales)
        Xq, yq, _, oq = cargar(args.consulta, cuales, grupos=('sin_cara',))
        if not len(Xg) or not len(Xq):
            raise SystemExit('No hay torsos con identidad confirmada.')
        comunes = sorted(set(yg) & set(yq))
        mq = np.isin(yq, comunes)
        Xq, yq, oq = Xq[mq], yq[mq], oq[mq]

        modelo, m = evaluar(cuales, Xg, yg, gg, Xq, yq, oq, C=args.C)
        resultados['+'.join(cuales)] = (modelo, m, (Xg, yg, Xq, yq))
        print(f'  {"+".join(cuales):<16} listo '
              f'({len(Xg)} galeria / {len(Xq)} consulta / '
              f'{len(comunes)} personas)')

    print('\n--- Ablacion (lamina 25: seleccion de caracteristicas) ---')
    print(f'{"descriptor":<16}{"dim":>7}{"accuracy":>10}{"macro-F1":>10}'
          f'{"Rank-1":>9}{"Rank-5":>9}{"mAP":>8}'
          f'{"R-1 crudo":>11}{"R-5 crudo":>11}')
    print('-' * 92)
    for nombre, (_, m, _) in resultados.items():
        print(f'{nombre:<16}{m["dim"]:>7}{m["acc"]:>10.4f}{m["macro"]:>10.4f}'
              f'{m["r1"]:>9.4f}{m["r5"]:>9.4f}{m["mapa"]:>8.4f}'
              f'{m["c1"]:>11.4f}{m["c5"]:>11.4f}')
    print('  "crudo" = coseno directo sobre el descriptor, sin SVM: mide lo que\n'
          '  el descriptor lleva dentro, al margen de como lo explote el modelo.')

    print('\n--- Evaluacion separada por vista ---')
    print(f'{"descriptor":<18}{"de frente":>22}{"de espaldas":>22}')
    print('-' * 62)
    for nombre, (_, m, _) in resultados.items():
        cel = []
        for vista in ('frente', 'espaldas'):
            if vista in m['por_vista']:
                n, a = m['por_vista'][vista]
                cel.append(f'{a:.4f}  ({n} torsos)')
            else:
                cel.append('sin datos')
        print(f'{nombre:<18}{cel[0]:>22}{cel[1]:>22}')

    mejor = max(resultados, key=lambda k: resultados[k][1]['macro'])
    modelo, m, (Xg, yg, Xq, yq) = resultados[mejor]
    print(f'\nMejor combinacion: {mejor}  (macro-F1 {m["macro"]:.4f})')
    if len(combos) > 1 and mejor != '+'.join(config.DESCRIPTORES_REID):
        print(f'  Ojo: config.DESCRIPTORES_REID vale '
              f'{config.DESCRIPTORES_REID}. Actualizalo a {tuple(mejor.split("+"))}.')

    protos = dataset.construir_prototipos(modelo, Xg, yg)

    # ------------------------------------------- rechazo de gente ajena
    Xneg = cargar_ajenos(args.consulta, tuple(mejor.split('+')))
    print(f'\n--- Punto de operacion ({mejor}) ---')
    print(f'conocidos: {len(Xq)} torsos   ajenos al grupo: {len(Xneg)} torsos')
    print(f'{"umbral":>8}{"margen":>8}{"simil":>8}'
          f'{"conocidos OK":>15}{"ajenos colados":>17}')
    print('-' * 56)
    for u, g, s in ((0.40, 0.10, 0.20), (0.50, 0.15, 0.25),
                    (0.60, 0.20, 0.35), (0.70, 0.25, 0.40),
                    (0.80, 0.30, 0.45), (0.85, 0.35, 0.45),
                    (0.90, 0.40, 0.50)):
        n2, ok2 = decidir(modelo, protos, Xq, u, g, s)
        bien = float(np.mean(ok2 & (n2 == yq)))
        col = 0.0
        if len(Xneg):
            _, okn = decidir(modelo, protos, Xneg, u, g, s)
            col = float(okn.mean())
        marca = ('  <- config' if (u == config.UMBRAL_REID
                                   and g == config.MARGEN_REID) else '')
        print(f'{u:>8.2f}{g:>8.2f}{s:>8.2f}{bien:>14.1%}{col:>17.1%}{marca}')

    os.makedirs(config.DIR_MODELOS, exist_ok=True)
    joblib.dump({'modelo': modelo, 'prototipos': protos,
                 'descriptores': tuple(mejor.split('+')),
                 'galeria': '+'.join(videos_galeria),
                 'consulta': args.consulta,
                 'tam_torso': config.TAM_TORSO,
                 'franjas': config.FRANJAS_TORSO, 'metricas': m},
                config.MODELO_REID)
    print(f'Modelo guardado en: {config.MODELO_REID}')

    from sklearn.metrics import confusion_matrix
    pred = modelo.predict(Xq)
    clases = sorted(set(yq))
    dataset.guardar_matriz(
        {'matriz': confusion_matrix(yq, pred, labels=clases), 'clases': clases,
         'accuracy': m['acc'], 'rank1': m['r1'], 'rank5': m['r5']},
        f'Re-ID {mejor}: galeria video {args.galeria}, consulta video {args.consulta}',
        os.path.join(config.DIR_SALIDAS, 'matriz_reid.png'))


if __name__ == '__main__':
    main()
