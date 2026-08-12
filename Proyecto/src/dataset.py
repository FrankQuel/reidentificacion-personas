# -*- coding: utf-8 -*-
"""Carga de datos etiquetados, aumento, pipeline SVM y metricas.

Reune todo lo que comparten el entrenamiento y la evaluacion.
"""
import collections
import glob
import os
import sys

import cv2
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.imagen_io import leer as leer_imagen

EXTS = ('*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG')


# --------------------------------------------------------------------------
# Aumento de datos
# --------------------------------------------------------------------------
def degradar(img, lado):
    """Reduce y vuelve a ampliar: simula la baja resolucion del video."""
    h, w = img.shape[:2]
    f = lado / max(h, w)
    if f >= 1.0:
        return img
    chica = cv2.resize(img, (max(1, int(w * f)), max(1, int(h * f))),
                       interpolation=cv2.INTER_AREA)
    return cv2.resize(chica, (w, h), interpolation=cv2.INTER_LINEAR)


def comprimir(img, calidad=35):
    """Artefactos de compresion H.264/JPEG propios del video de vigilancia."""
    ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, calidad])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else img


def como_video(img, lado, alfa=1.0, beta=0):
    """Cadena completa de degradacion: resolucion, compresion, desenfoque, luz.

    Una foto de celular nitida y un fotograma de vigilancia no se parecen en
    nada. Sin imitar TODA la cadena, el SVM aprende un dominio que en el video
    no existe. Se comprobo que solo bajar la resolucion no basta.
    """
    x = cv2.GaussianBlur(comprimir(degradar(img, lado)), (3, 3), 0)
    return cv2.convertScaleAbs(x, alpha=alfa, beta=beta)


def transformaciones_aumento(lados=None):
    """Original y espejo, mas copias que imitan las condiciones del video."""
    lados = config.LADOS_AUMENTO if lados is None else lados
    trs = [lambda im: im, lambda im: cv2.flip(im, 1)]
    for lado in lados:
        for esp in (False, True):
            for alfa, beta in ((1.0, 0), (0.75, -15)):
                trs.append(lambda im, l=lado, e=esp, a=alfa, b=beta:
                           como_video(cv2.flip(im, 1) if e else im, l, a, b))
    return trs


# --------------------------------------------------------------------------
# Carga
# --------------------------------------------------------------------------
def cargar(dir_base, extractor, min_por_clase=None, max_por_clase=None,
           transformaciones=None):
    """Lee dir_base/<persona>/*.jpg y devuelve (X, y, grupos, descartadas).

    `grupos` identifica la imagen de ORIGEN de cada vector. Es imprescindible
    para particionar sin fuga: si las variantes aumentadas de una misma foto se
    reparten entre entrenamiento y prueba, el modelo evalua imagenes que ya vio.
    """
    transformaciones = transformaciones or [lambda im: im]
    min_por_clase = min_por_clase or config.MIN_IMGS_POR_PERSONA
    max_por_clase = max_por_clase or config.MAX_IMGS_POR_PERSONA

    X, y, grupos, descartadas = [], [], [], []
    if not os.path.isdir(dir_base):
        return np.empty((0, 0)), np.empty(0), np.empty(0), descartadas

    # Se agrupan las carpetas por identidad real antes de nada, para que dos
    # variantes ortograficas del mismo nombre no generen dos clases distintas.
    por_identidad = collections.defaultdict(list)
    for carpeta in sorted(os.listdir(dir_base)):
        ruta = os.path.join(dir_base, carpeta)
        if not os.path.isdir(ruta):
            continue
        persona = config.ALIAS_PERSONAS.get(carpeta, carpeta)
        if persona in config.CLASES_IGNORADAS:
            continue
        for e in EXTS:
            por_identidad[persona].extend(glob.glob(os.path.join(ruta, e)))

    rng = np.random.default_rng(42)
    n_origen = 0
    for persona, rutas in sorted(por_identidad.items()):
        rutas = sorted(set(rutas))
        if len(rutas) < min_por_clase:
            descartadas.append((persona, len(rutas)))
            continue
        # Muestreo aleatorio con semilla fija al recortar: cortar el orden
        # alfabetico sesgaria hacia las fotos de una sola sesion.
        if len(rutas) > max_por_clase:
            rutas = sorted(rng.choice(rutas, max_por_clase, replace=False))
        for ruta in rutas:
            img = leer_imagen(ruta)
            if img is None:
                continue
            for tr in transformaciones:
                X.append(extractor(tr(img)))
                y.append(persona)
                grupos.append(n_origen)
            n_origen += 1

    return (np.asarray(X, dtype=np.float32), np.asarray(y),
            np.asarray(grupos), descartadas)


def resumen(X, y, descartadas, titulo):
    print(f'\n=== {titulo} ===')
    if len(X) == 0:
        print('  conjunto vacio')
        return False
    print(f'  {len(X)} muestras | {X.shape[1]} caracteristicas | '
          f'{len(set(y))} personas')
    for p in sorted(set(y)):
        print(f'    {p:<24}{int(np.sum(y == p)):>6}')
    if descartadas:
        print('  descartadas por tener pocas imagenes:')
        for p, n in descartadas:
            print(f'    {p:<24}{n:>6}')
    return True


# --------------------------------------------------------------------------
# Clasificador
# --------------------------------------------------------------------------
def pca_efectivo(X, pca=None):
    """Componentes que PCA puede calcular realmente con estos datos.

    PCA falla si se le piden mas componentes que muestras o caracteristicas.
    """
    pca = config.PCA_COMPONENTES if pca is None else pca
    if not pca:
        return 0
    n = min(int(pca), int(X.shape[1]), max(1, len(X) - 1))
    return n if n >= 2 else 0


def construir_svm(C=10.0, gamma='scale', pca=None):
    """SVM RBF multiclase con normalizacion, PCA opcional y probabilidades.

    - StandardScaler: obligatorio, el kernel RBF es sensible a la escala.
    - PCA: reduce las 1764 dimensiones de HoG, acelera y quita ruido. Es el
      'StandardScaler/PCA' que menciona el pipeline del Ing.
    - class_weight='balanced': hay personas con 20 fotos y otras con 465.
    - probability=True: necesario para aplicar umbrales de decision.
    """
    pasos = [StandardScaler()]
    if pca:
        pasos.append(PCA(n_components=pca, random_state=42))
    pasos.append(SVC(kernel='rbf', C=C, gamma=gamma, probability=True,
                     class_weight='balanced', random_state=42))
    return make_pipeline(*pasos)


def entrenar_y_evaluar(X, y, nombre, grupos=None, test_size=0.2, C=10.0):
    """Entrena, imprime metricas y devuelve (modelo, metricas).

    La particion respeta los grupos: ninguna variante aumentada de una foto
    puede caer a la vez en entrenamiento y prueba. Sin esto el accuracy sale
    inflado (se midio 1.0000 con particion aleatoria frente a 0.9880 agrupada).
    """
    if grupos is not None and len(set(grupos)) > len(set(y)):
        n_splits = max(2, int(round(1 / test_size)))
        gkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True,
                                   random_state=42)
        i_tr, i_te = next(gkf.split(X, y, groups=grupos))
        Xtr, Xte, ytr, yte = X[i_tr], X[i_te], y[i_tr], y[i_te]
    else:
        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y)

    modelo = construir_svm(C=C, pca=pca_efectivo(Xtr))
    modelo.fit(Xtr, ytr)

    ypred = modelo.predict(Xte)
    probs = modelo.predict_proba(Xte)
    clases = list(modelo.classes_)

    print(f'\n--- Evaluacion: {nombre} ---')
    print(classification_report(yte, ypred, zero_division=0))
    r1, r5 = cmc(probs, yte, clases, (1, 5))
    acc = float(np.mean(ypred == yte))
    print(f'Accuracy: {acc:.4f}   CMC Rank-1: {r1:.4f}   CMC Rank-5: {r5:.4f}')

    return modelo, {'accuracy': acc, 'rank1': r1, 'rank5': r5,
                    'clases': clases,
                    'matriz': confusion_matrix(yte, ypred, labels=clases),
                    'particion': (Xtr, ytr, Xte, yte)}


def cmc(probs, y_true, clases, rangos=(1, 5)):
    """Curva CMC: fraccion de casos con la identidad correcta en el top-k."""
    idx = {c: i for i, c in enumerate(clases)}
    orden = np.argsort(-probs, axis=1)
    res = []
    for k in rangos:
        k = min(k, probs.shape[1])
        res.append(float(np.mean([idx[t] in orden[i, :k]
                                  for i, t in enumerate(y_true)])))
    return res


# --------------------------------------------------------------------------
# Rechazo de desconocidos
# --------------------------------------------------------------------------
def construir_prototipos(modelo, X, y, max_por_clase=None):
    """Ejemplares de entrenamiento por identidad, en el espacio del SVM.

    El SVM es un clasificador CERRADO: reparte la probabilidad entre las clases
    que conoce, asi que ante alguien ajeno al dataset devuelve igual el nombre
    mas parecido. Con los prototipos se puede hacer una pregunta distinta y
    abierta: "¿de verdad se parece a alguien?".
    """
    max_por_clase = max_por_clase or config.MAX_PROTOTIPOS
    Z = modelo[:-1].transform(X)                 # escalado (+PCA), sin el SVC
    Z /= np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-9)
    protos, rng = {}, np.random.default_rng(42)
    for clase in sorted(set(y)):
        idx = np.where(y == clase)[0]
        if len(idx) > max_por_clase:
            idx = rng.choice(idx, max_por_clase, replace=False)
        protos[clase] = Z[idx].astype(np.float32)
    return protos


def similitud_prototipo(modelo, protos, vector, clase):
    """Similitud coseno con el ejemplar mas parecido de esa identidad."""
    if not protos or clase not in protos:
        return 1.0
    z = modelo[:-1].transform([vector])[0]
    z /= max(np.linalg.norm(z), 1e-9)
    return float(np.max(protos[clase] @ z))


def calibrar_umbral_similitud(modelo, protos, Xte, yte):
    """Tabla para elegir UMBRAL_SIMILITUD_ROSTRO con datos, no a ojo."""
    pred = modelo.predict(Xte)
    sims = np.array([similitud_prototipo(modelo, protos, x, p)
                     for x, p in zip(Xte, pred)])
    ok = pred == yte
    print('\nCalibracion del rechazo por prototipo')
    print(f'{"umbral":>8}{"aciertos que quedan":>22}{"errores que quedan":>21}')
    print('-' * 51)
    for u in np.arange(0.20, 0.91, 0.10):
        q_ok = float(np.mean(sims[ok] >= u)) if ok.any() else 0.0
        q_mal = float(np.mean(sims[~ok] >= u)) if (~ok).any() else 0.0
        print(f'{u:>8.2f}{q_ok:>21.1%}{q_mal:>21.1%}')
    return sims


# --------------------------------------------------------------------------
# Salidas
# --------------------------------------------------------------------------
def guardar_matriz(metricas, titulo, ruta_png):
    """Matriz de confusion como imagen para el informe."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f'  (matplotlib no disponible: {e})')
        return

    m, clases = metricas['matriz'], metricas['clases']
    fig, ax = plt.subplots(figsize=(1 + 0.6 * len(clases),) * 2)
    ax.imshow(m, cmap='Blues')
    ax.set_xticks(range(len(clases)), clases, rotation=90, fontsize=7)
    ax.set_yticks(range(len(clases)), clases, fontsize=7)
    ax.set_xlabel('Prediccion')
    ax.set_ylabel('Real')
    ax.set_title(f'{titulo}\nacc={metricas["accuracy"]:.3f}  '
                 f'R1={metricas["rank1"]:.3f}  R5={metricas["rank5"]:.3f}')
    for i in range(len(clases)):
        for j in range(len(clases)):
            if m[i, j]:
                ax.text(j, i, m[i, j], ha='center', va='center', fontsize=6,
                        color='white' if m[i, j] > m.max() / 2 else 'black')
    os.makedirs(os.path.dirname(ruta_png), exist_ok=True)
    fig.tight_layout()
    fig.savefig(ruta_png, dpi=150)
    plt.close(fig)
    print('  Matriz de confusion:', ruta_png)
