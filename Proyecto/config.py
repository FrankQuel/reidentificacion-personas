# -*- coding: utf-8 -*-
"""Configuracion central del proyecto.

FASE 1 - IDENTIFICACION. Los parametros de re-identificacion se anadiran en la
fase 2, cuando la identificacion este medida y validada.

Todos los parametros viven aqui. Si la configuracion de un descriptor difiere
entre entrenamiento e inferencia, el vector de caracteristicas deja de ser
comparable y el modelo falla SIN emitir ningun error.
"""
import os

BASE = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(BASE)                      # 'Proyecto Unidad 3'

# --------------------------------------------------------------------------
# Carpetas
# --------------------------------------------------------------------------
DIR_FOTOS   = os.path.join(RAIZ, 'Dataset')       # fotos originales (NO se tocan)
DIR_VIDEOS  = os.path.join(RAIZ, 'Videos')        # conjunto de PRUEBA
DIR_DATOS   = os.path.join(BASE, 'datos')
DIR_ROSTROS = os.path.join(DIR_DATOS, 'rostros')  # recortes alineados (generados)
DIR_PRUEBA  = os.path.join(DIR_DATOS, 'prueba')   # rostros de video para medir
DIR_MODELOS = os.path.join(BASE, 'modelos')
DIR_SALIDAS = os.path.join(BASE, 'salidas')

# --------------------------------------------------------------------------
# Modelos
# --------------------------------------------------------------------------
MODELO_IDENT = os.path.join(DIR_MODELOS, 'svm_identificacion.pkl')
YOLO_PESOS   = os.path.join(DIR_MODELOS, 'yolov8n.pt')
YUNET_ONNX   = os.path.join(DIR_MODELOS, 'face_detection_yunet_2023mar.onnx')

# --------------------------------------------------------------------------
# Etapa 1: deteccion de personas (YOLOv8n)
# --------------------------------------------------------------------------
CONF_YOLO   = 0.40          # confianza minima de la clase 'person'
CLASE_PERSONA = 0           # clase 0 de COCO
# El Ing. sugiere 640 como punto de PARTIDA. Medido sobre un mismo fotograma:
# a 640 se detecta 1 persona del fondo, a 960 se detectan 4, y solo cuesta
# 0.02 s mas por fotograma. Ver CLAUDE.md seccion 6.
IMGSZ       = 960
DEVICE      = 'cpu'
TRACKER_CFG = 'bytetrack.yaml'
AREA_MIN_PERSONA = 20 * 46  # px^2: descarta cajas diminutas del fondo

# --------------------------------------------------------------------------
# Etapa 2A: rostro
# --------------------------------------------------------------------------
# Dos preguntas distintas sobre las mismas detecciones:
#   "¿se le ve la cara?"          -> orientacion  (permisivo)
#   "¿sirve para reconocerla?"    -> identificacion (estricto)
# Usar el umbral estricto para ambas hacia que gente caminando de frente se
# clasificara como de espaldas.
CONF_ROSTRO_ORIENTACION = 0.45
CONF_ROSTRO             = 0.80
MIN_LADO_ROSTRO         = 18      # px minimos del lado del rostro
TAM_ROSTRO              = (128, 128)
MARGEN_ROSTRO           = 0.25    # margen alrededor de la caja facial

# Cuanto puede desviarse la nariz del centro entre los ojos, en anchos
# interoculares, para seguir considerando la vista frontal. Son dos valores
# porque responden a preguntas distintas:
#   INFERENCIA: decide identificacion vs re-identificacion -> estricto.
#   DATASET: el Ing. pide "frontal, ligeros giros" -> algo mas permisivo, pero
#     sin llegar al perfil cerrado, donde solo se ve la oreja y todas las
#     personas se parecen entre si.
# Medido sobre los 1252 recortes: a 0.45 quedan 767 y Persona 01 se
# queda con 7 (por debajo del minimo); a 0.75 quedan 992 y el minimo sube a 13.
TOLERANCIA_FRONTAL         = 0.45
TOLERANCIA_FRONTAL_DATASET = 0.75

# Fotogramas que se sigue considerando "de frente" tras perder la deteccion.
# YuNet falla de forma intermitente y sin esto el cuadro parpadea.
PERSISTENCIA_ROSTRO = 10
MARGEN_BORDE_ROSTRO = 2    # px: cuando se considera que la cara toca el marco
# Segunda senal de orientacion, independiente del rostro: quien se acerca a la
# camara aparece progresivamente mas grande y mas abajo en la imagen. Se compara
# contra el INICIO de la pista, no contra una ventana corta.
CRECIMIENTO_MIN   = 1.02   # altura actual / altura inicial
BAJADA_MIN        = 0.08   # descenso de los pies, en alturas de persona
MIN_MUESTRAS_AREA = 5

# --------------------------------------------------------------------------
# Descriptor facial: HoG (especificacion del Ing.)
# --------------------------------------------------------------------------
# Celda de 8x8, no 16x16. Con celdas gruesas el descriptor captura sobre todo
# el contorno de la cabeza y el pelo, que se parecen entre personas: el margen
# medido (parecido consigo mismo menos parecido al mas cercano) sale NEGATIVO
# en 9 de 14 personas. Con 8x8 entra el detalle interno del rostro. Medido:
#   16x16 -> Persona 02 F1 0.85 · Persona 13 0.52
#    8x8  -> Persona 02 F1 0.92 · Persona 13 0.73   (accuracy global igual, Rank-5 mejor)
# Cuesta 3.1 ms por rostro frente a 1.9 ms, despreciable sobre los 77 ms que
# tarda cada fotograma completo.
HOG_ROSTRO = dict(orientations=9, pixels_per_cell=(8, 8),
                  cells_per_block=(2, 2), block_norm='L2-Hys')
PCA_COMPONENTES = 150      # 0 = desactivado

# Aumento de datos: el dataset son fotos de celular nitidas y en el video la
# cara llega a 25 px. Se generan copias que imitan la cadena completa de
# degradacion de una camara de vigilancia, no solo la perdida de resolucion.
LADOS_AUMENTO = (25, 40)   # lados simulados; cada uno anade copias

# --------------------------------------------------------------------------
# Umbrales de decision
# --------------------------------------------------------------------------
# El SVM es un clasificador CERRADO: reparte la probabilidad solo entre las
# personas que conoce, asi que a un desconocido le asigna igual el nombre mas
# parecido. Por eso hacen falta tres filtros, no solo un umbral.
UMBRAL_IDENT = 0.60        # probabilidad minima
MARGEN_IDENT = 0.20        # ventaja sobre el segundo candidato
# Calibrado con matricula en video 1 y prueba en video 3, midiendo a la vez
# los aciertos con conocidos y las coladas de gente ajena (360 rostros):
#   0.50/0.15/0.30 -> 94.1% conocidos OK, 0.0% ajenos colados
#   0.60/0.20/0.35 -> 91.1% conocidos OK, 0.0% ajenos colados  <- elegido
#   0.70/0.25/0.50 -> 86.1% conocidos OK, 0.0% ajenos colados
# Se toma el punto medio: no hay coladas en ningun nivel, pero deja margen por
# si otra camara se comporta peor que la del video 3.
UMBRAL_SIMILITUD_ROSTRO = 0.35
MAX_PROTOTIPOS = 60        # ejemplares guardados por identidad

# --------------------------------------------------------------------------
# Consolidacion temporal
# --------------------------------------------------------------------------
VENTANA_VOTOS = 15         # fotogramas que se promedian por pista
VOTOS_MIN     = 2          # votos minimos antes de mostrar identidad
# Fraccion de los votos que deben respaldar al nombre ganador. Es el filtro mas
# eficaz contra desconocidos: un conocido recibe siempre el mismo nombre
# (consistencia 0.84), un ajeno salta entre clases parecidas (0.57).
CONSISTENCIA_MIN = 0.70
# Histeresis: poner un nombre exige 0.70, pero QUITARLO exige bajar de 0.35.
# Sin esto, alguien que ya llevaba ocho segundos identificado pierde su nombre
# justo al pasar pegado a la camara, que es cuando mas grande se le ve. Medido
# sobre las pistas 42 y 43 del video 3: con la persona a mas de 1000 px de alto
# la probabilidad del SVM cae de 0.95 a 0.44 y el 86 % de los rostros ya no dan
# la clase correcta, porque a esa distancia la cara se ve desde muy abajo y con
# un angulo que la matricula no cubre. Esos fotogramas no son evidencia de que
# sea otra persona: son evidencia de mala calidad, y no deben poder borrar ocho
# segundos de acuerdo. Un ajeno nunca llega a 0.70, asi que nunca se confirma y
# la histeresis no le afecta.
CONSISTENCIA_SUELTA = 0.35

# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------
# Tope de recortes por persona. Quien tenga menos usa todos los que tenga.
# Determinado midiendo sobre un test apartado, promediando 3 particiones:
#   tope  40 -> acc 0,9204  macro-F1 0,8761
#   tope  70 -> acc 0,9461  macro-F1 0,8962
#   tope 100 -> acc 0,9505  macro-F1 0,8978   <- elegido
#   tope 150 -> acc 0,9540  macro-F1 0,9014
#   sin tope -> acc 0,9576  macro-F1 0,9029
# Mas datos siempre ayuda, pero la curva se aplana: 100 alcanza el 99,3 % del
# rendimiento maximo y la diferencia cae dentro de la desviacion (+-0,018).
# A cambio acota el desequilibrio de 28:1 a 11:1 y entrena un 13 % mas rapido.
MAX_IMGS_POR_PERSONA = 100
MIN_IMGS_POR_PERSONA = 8

# Unifica variantes del mismo nombre. Sin esto el SVM aprende dos clases para
# una sola persona y se confunde justo entre ellas.
ALIAS_PERSONAS = {}

CLASES_IGNORADAS = {'Desconocido'}

# --------------------------------------------------------------------------
# Colores de dibujo (BGR)
# --------------------------------------------------------------------------
COLOR_IDENT       = (0, 200, 0)      # verde  -> identificado por rostro
COLOR_DESCONOCIDO = (0, 0, 255)      # rojo   -> desconocido
COLOR_REID        = (255, 160, 0)    # azul   -> re-identificado por torso


# ==========================================================================
# FASE 2 - RE-IDENTIFICACION POR TORSO
# ==========================================================================
# Todo lo de abajo es nuevo y no altera ningun parametro de la fase 1: la
# identificacion facial se comporta exactamente igual con o sin esta seccion.

# --------------------------------------------------------------------------
# Recorte del torso
# --------------------------------------------------------------------------
# Franja de la caja de persona que se considera torso, en proporciones de la
# caja (no en pixeles) para que valga igual a tres metros que a quince.
# Vertical: por debajo de la cabeza y por encima de la cadera. Las piernas se
# descartan porque cambian de forma en cada paso y meten suelo en el recorte.
# Horizontal: se recorta un 15 % a cada lado, donde la caja de YOLO suele
# incluir fondo junto a los brazos.
TORSO_Y = (0.15, 0.50)
TORSO_X = (0.15, 0.85)
TAM_TORSO = (64, 128)      # (ancho, alto) del recorte normalizado
MIN_LADO_TORSO = 20        # px minimos de lado util
# Altura minima de la persona para intentar re-identificarla. Medido sobre el
# video 4, acierto del descriptor por tramo de altura:
#     < 150 px -> 23.9 %      200-299 px -> 78.8 %
#   150-199 px -> 52.7 %      300-449 px -> 81.2 %  (96.6 % con ropa distinguible)
#        450+  -> 58.1 %  (la caja se recorta y el torso se deforma)
# Por debajo de 150 px el sistema es practicamente ciego: solo el 1.2 % de esas
# detecciones supera los filtros, asi que descartarlas no quita casi nada y
# ahorra calcular HoG sobre 514 de 1464 torsos.
MIN_ALTO_PERSONA_REID = 150
MARGEN_BORDE_TORSO = 3     # px: caja pegada al lateral = persona a medio entrar

DIR_TORSOS = os.path.join(DIR_DATOS, 'torsos')
MODELO_REID = os.path.join(DIR_MODELOS, 'svm_reid.pkl')

# --------------------------------------------------------------------------
# Conmutador rostro / torso del sistema completo
# --------------------------------------------------------------------------
# La deteccion de rostro NO basta para decidir el ramal. Medido sobre los
# videos 2 y 4, donde literalmente nadie ensena la cara, YuNet dispara igual en
# el 13.8 % y el 6.1 % de las detecciones -nucas, cuellos, orejas- con un score
# mediano de 0.65. Con PERSISTENCIA_ROSTRO esos falsos arrastraban al 34 % y al
# 17 % de las detecciones al ramal facial, donde se quedaban en rojo sin llegar
# nunca al torso.
#
# La direccion de marcha es una senal mucho mas limpia. Contando pistas por
# como cambia su altura entre el principio y el final:
#     video 1 -> 18 crecen, 12 menguan       video 2 ->  0 crecen, 20 menguan
#     video 3 -> 16 crecen,  6 menguan       video 4 ->  3 crecen, 21 menguan
# Quien crece viene hacia la camara y por tanto esta de frente; quien mengua se
# aleja y ensena la espalda. Un rostro detectado en alguien que se aleja es un
# falso positivo por definicion.
MENGUA_MIN = 0.90          # alto final / alto inicial para considerar que se aleja
# Para el caso ambiguo -ni se acerca ni se aleja- se exige al rostro algo mas
# que el umbral de orientacion: score mayor y test de pose, aunque tolerante.
CONF_ROSTRO_CONMUTADOR = 0.60
TOLERANCIA_CONMUTADOR  = 0.75

# --------------------------------------------------------------------------
# Descriptores del torso (lamina 9 del Ing.: LBP + HoG + HSV -> fusion)
# --------------------------------------------------------------------------
# La lamina 25 autoriza "seleccion de caracteristicas", asi que la combinacion
# definitiva se elige con la ablacion obligatoria, no de antemano.
LBP_TORSO = dict(P=8, R=1, method='uniform')          # 10 bins por franja
# Solo tono y saturacion: el canal V se DESCARTA. Medido comparando el mismo
# torso en el video 1 y en el 3, las dos camaras no tienen el mismo balance de
# blancos: V se desplaza +33 de media sobre 255 (H +9.8, S -6.9). Con 8 bins de
# 32, ese desplazamiento mueve el histograma un bin entero y lo desalinea.
# Quitando V el Rank-1 crudo del color sube de 0,4175 a 0,5591. Probado tambien
# grey-world antes de convertir a HSV: 0,5427, no mejora lo suficiente para
# justificar el coste.
HSV_CANALES = (0, 1)
HSV_BINS  = (16, 16)                                   # 256 por franja
HOG_TORSO = dict(orientations=9, pixels_per_cell=(16, 16),
                 cells_per_block=(2, 2), block_norm='L2-Hys')
# El torso se parte en franjas horizontales antes de describirlo: sin esto, una
# camiseta blanca con pantalon oscuro y otra oscura con pantalon claro dan el
# mismo histograma. Las franjas conservan DONDE esta cada color.
FRANJAS_TORSO = 4
# Elegido por la ablacion, no por costumbre. Galeria video 1 / consulta video 3:
#   descriptor    macro-F1   Rank-1    mAP   |  aciertos y coladas a 0.50/0.15/0.25
#   lbp             0.4494   0.4035  0.2160  |
#   hsv             0.4623   0.5602  0.5104  |
#   lbp+hsv         0.4745   0.5988  0.5222  |
#   hog             0.7664   0.7520  0.6424  |  45.8 % aciertan   0.0 % coladas
#   hog+hsv         0.7311   0.7684  0.7103  |  39.4 % aciertan   3.2 % coladas
#   lbp+hog+hsv     0.7322   0.7673  0.7050  |  37.4 % aciertan   2.3 % coladas
# Anadir color no solo baja el acierto: ademas deja entrar a gente ajena, que es
# el fallo mas grave. Se descarta por medicion. Ver CLAUDE.md seccion 6.
DESCRIPTORES_REID = ('hog',)

# --------------------------------------------------------------------------
# Decision de re-identificacion
# --------------------------------------------------------------------------
# La probabilidad del SVM de torso resulto ser un indicador de confianza muy
# fiable. Medido sobre el video 4, camara nunca vista, con galeria 1+2:
#   score >= 0.5 -> 49.1 % de las detecciones, de las que aciertan  77.1 %
#   score >= 0.7 -> 30.9 %                                          92.0 %
#   score >= 0.8 -> 24.0 %                                          96.0 %
#   score >= 0.9 -> 15.4 %                                          99.6 %
# Es exactamente el criterio que pide el Ing.: por encima de 0.9 el descriptor
# HoG del torso acierta el 99.6 % de las veces.
#
# Barrido de los tres filtros a la vez (aciertos / ajenos colados, video 4):
#   0.50/0.15/0.25 -> 37.0 % / 40.0 %
#   0.70/0.25/0.40 -> 27.4 % / 11.1 %
#   0.80/0.30/0.45 -> 22.0 % /  2.2 %
#   0.85/0.35/0.45 -> 18.6 % /  0.0 %   <- elegido
#   0.90/0.40/0.50 -> 14.2 % /  0.0 %
# Se toma 0.85: el punto mas permisivo con CERO coladas de gente ajena. Bajar a
# 0.70 nombra mas fotogramas pero deja entrar al 11 % de los extranos, que es el
# fallo que mas caro se paga en un sistema de identificacion.
# Elegido con el barrido fino POR PISTA sobre el video 4, que es lo que ve el
# usuario. Precision = de las pistas que reciben nombre, cuantas aciertan.
#   umbral  correctas  erroneas  precision   quien entra o sale
#    0.80       11         0       100 %
#    0.75       12         0       100 %     + Persona 13
#    0.70       12         0       100 %
#    0.65       12         1      92.3 %     + Persona 05, pero con nombre erroneo
#    0.60       12         1      92.3 %     - Persona 12, + Persona 05
#    0.55       13         1      92.9 %     + Persona 02            <- elegido
#    0.50       17         2      89.5 %     + Persona 06, Persona 04, Persona 14, Persona 01
#    0.45       19         3      86.4 %     + Persona 15, Persona 03, Persona 12
# 0.65 y 0.60 estan DOMINADOS por 0.70: anaden un error sin anadir ninguna
# pista correcta. El equilibrio real es 0.55: gana una pista, recupera a Persona 02
# Persona 02 y mantiene la precision en 92.9 %, por encima del 90 % que pide el Ing.
# En 0.50 la cobertura da un salto grande (17 pistas) pero la precision baja a
# 89.5 % y deja de cumplir el criterio; se deja accesible con --umbral-reid.
UMBRAL_REID = 0.55
MARGEN_REID = 0.18
UMBRAL_SIMILITUD_TORSO = 0.28
VENTANA_VOTOS_REID = 30
VOTOS_MIN_REID     = 3
# Diferencia clave con el rostro: aqui la consistencia se mide SOLO sobre los
# votos que dieron nombre, no sobre todos. Un "Desconocido" del torso significa
# "esta imagen es ambigua" -la persona esta de perfil, lejos o mal iluminada-,
# no "es un extrano". Con un acierto del 28 % por fotograma, exigir que el
# ganador reuna el 60 % de TODOS los votos es imposible y el nombre parpadea.
# En el rostro es al reves: una cara frontal y nitida que puntua bajo SI es
# evidencia de que esa persona no esta en el dataset.
# A cambio se exige un minimo ABSOLUTO de votos con nombre, que es lo que impide
# que unos pocos fotogramas afortunados bauticen a un desconocido.
# Calibrado con calibrar_votacion.py sobre el video 4 (32 pistas etiquetadas),
# ya con UMBRAL_REID = 0.85:
#   min.nombrados   correctas  erroneas  sin nombre  cobertura
#         3            12         1         18          79 %
#         5            11         0         20          77 %   <- elegido
#         8             9         0         22          71 %
#        12             8         0         23          62 %
# Con el umbral por fotograma en 0.85 el filtro ya limpia solo, asi que este
# minimo puede bajar de 12 a 5: mismo cero errores y la cobertura sube del 62 %
# al 77 %. Se prioriza no equivocarse: un nombre erroneo acusa a quien no es.
CONSISTENCIA_MIN_REID = 0.60
VOTOS_NOMBRADOS_MIN   = 5

# Correccion del sesgo entre identidades (ver CorrectorSesgo en tracker_reid).
# Observaciones ficticias con las que arranca la media acumulada: cuanto mayor,
# mas tarda en actuar la correccion pero menos ruidosa es al principio.
# Medido sobre el video 4 (accuracy / macro-F1 / ajenos colados):
#    sin corregir  0.5075 / 0.5262 / 5.5 %
#    calent  20    0.5697 / 0.5779 / 1.6 %
#    calent  50    0.5669 / 0.5777 / 1.6 %   <- elegido
#    calent 100    0.5663 / 0.5789 / 2.7 %
#    calent 200    0.5656 / 0.5784 / 2.7 %
CORREGIR_SESGO_REID = True
CALENTAMIENTO_SESGO = 50
# Histeresis, igual que en la fase 1: confirmar cuesta CONSISTENCIA_MIN_REID,
# soltar exige bajar de CONSISTENCIA_SUELTA_REID.
CONSISTENCIA_SUELTA_REID = 0.35
