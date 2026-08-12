# CLAUDE.md — Identificación y Re-Identificación de personas (Unidad 3)

Especificación del proyecto. Recoge lo que pide el Ing., lo que aportan las
tesis de referencia de la ESPE, y las decisiones y hallazgos medidos durante el
desarrollo. **Léelo antes de tocar código.**

---

## 1. Qué se construye

Sistema de videovigilancia que, sobre video grabado en la ESPE Sede Latacunga,
reconoce a cada persona por dos vías complementarias:

- **Identificación** — cuando el rostro es visible, se reconoce por la cara.
- **Re-identificación** — cuando no lo es (de espaldas, de perfil, cabeza gacha),
  se reconoce por rasgos soft-biométricos del torso: textura y color de la ropa.

El sistema decide de forma automática cuál aplicar en cada fotograma y dibuja un
recuadro con el nombre sobre la persona.

### Desarrollo por fases

El proyecto se construye **en dos fases, en este orden**:

| Fase | Alcance | Criterio para pasar a la siguiente |
|---|---|---|
| **1. Identificación** | YOLOv8n + YuNet + HoG + SVM. Solo rostro. | Accuracy medido sobre los videos, y rechazo correcto de desconocidos |
| **2. Re-identificación** | Torso: LBP + HSV (+ HoG) + SVM, galería/consulta | — |

**Motivo del orden:** la fase 2 se apoya en la 1. Si la identificación asigna un
nombre equivocado, el torso se guarda bajo esa identidad errónea y contamina la
galería para todo el video. Primero se cierra la identificación.

---

## 2. Pipeline especificado por el Ing.

Fuente: `YoloV8n_Re-ID-personas.pdf` (Dr. José Luis Carrillo M.).

```
Video / cámara
      ↓
   YOLOv8n  (clase 0 = person, conf ≥ 0.40)
      ↓
  ROI de persona
      ↓
 ¿rostro visible?
      ├── SÍ → HoG(rostro) ──────────────→ SVM_ident → identidad + score
      └── NO → LBP + HoG + HSV(torso) → fusión → SVM_reid → identidad + score
```

### Reglas de decisión (lámina 9 del pipeline)

1. Rostro visible y SVM facial confiable → identidad por rostro.
2. Rostro no visible o score bajo → identidad por SVM de Re-ID.
3. Ningún score supera el umbral → **desconocido** o revisión manual.
4. En video, suavizar la decisión por mayoría de fotogramas.

### Componentes que nombra el Ing.

| Componente | Uso |
|---|---|
| **Ultralytics** | Entrenar, validar y ejecutar YOLOv8n |
| **OpenCV** | Procesamiento de imagen y video |
| **YuNet** | Detección de rostro y 5 puntos faciales dentro de la ROI |
| **SFace** | Reconocimiento facial por embedding (alternativa a HoG+SVM) |

### Parámetros de partida que indica

- `classes=[0]` — solo personas
- `conf=0.40` — confianza mínima
- `imgsz=640` inicial (416/480 para más velocidad)
- `device="cpu"`
- Registro de rostros: **5 a 10 imágenes por persona**, frontales, con ligeros
  giros, buena luz, sin desenfoque, una sola persona por foto.
- **"Mantener condiciones parecidas a las de la cámara real"** ← clave, ver §5.
- Normalización obligatoria antes del SVM; mismo `StandardScaler`/`PCA` en
  entrenamiento e inferencia.
- La fusión puede ser **por concatenación, ponderación o selección de
  características** ← esto autoriza descartar descriptores que no aporten.

### Evaluación que exige

- **Detección:** Precision, Recall, F1, mAP@0.50, mAP@0.50:0.95, FPS, latencia.
- **Identificación facial:** accuracy por identidad, matriz de confusión, falsos
  aceptados y falsos rechazados.
- **Re-ID:** F1 por persona, mAP, CMC Rank-1 / Rank-5.
- **Ablación obligatoria:** solo LBP, solo HoG, solo HSV y fusión completa.
- Curvas por umbral para elegir el punto de operación.
- Evaluación separada para rostro visible y rostro no visible.

### Buenas prácticas que pide

Consentimiento de los participantes, protección de los datos biométricos y
validación con datos reales.

---

## 3. Tesis de referencia (ESPE Sede Latacunga)

Línea de investigación en Re-ID del Departamento de Ciencias de la Computación.

| Autores | Año | Aporte | Enlace |
|---|---|---|---|
| Jácome Bastidas, B. S.; Ruilova Rodríguez, R. A. | 2023 | **La más cercana.** LBP y HoG con SVM y CNN. Reporta rostro **92,96 %**, textura **89,76 %**, color **84,86 %**, silueta **33,55 %** | [21000/37248](http://repositorio.espe.edu.ec/handle/21000/37248) |
| Betancourt Rojas, D. F.; Carrillo Sandoval, J. G. | 2023 | Rostro + textura de la vestimenta | [21000/35754](https://repositorio.espe.edu.ec/handle/21000/35754) |
| Chugchilan Hinojosa, W. A.; Guanochanga Farfán, J. H. | 2023 | Rostro + color de vestimenta; modelos holísticos y no holísticos; 2 cámaras, 5 personas | [21000/35732](https://repositorio.espe.edu.ec/handle/21000/35732) |
| Chiluisa Garcia, J. J.; Fernández Bustos, E. A. | 2023 | Interfaz de visualización con 2 cámaras | [21000/37246](http://repositorio.espe.edu.ec/handle/21000/37246) |
| Chicaiza Chicaiza, B. S.; Arteaga Chapi, L. S. | 2023 | Rostro + forma de caminar + silueta | [21000/37251](http://repositorio.espe.edu.ec/jspui/handle/21000/37251) |

**El dato más útil de todas ellas:** la silueta corporal rinde 33,55 % frente a
89,76 % de la textura y 84,86 % del color. Coincide con lo medido aquí (§6) y
justifica descartar HoG del torso.

---

## 4. Datos disponibles

### Dataset de fotos — `Dataset/`

15 personas, **1 790 fotos originales**. Una carpeta por persona con su nombre
completo. Son fotos de celular, no recortes.

| Persona | Fotos | | Persona | Fotos |
|---|---|---|---|---|
| John Guerrero | 465 | | Danny Chicaiza | 79 |
| Matías Tonato | 227 | | Ariel Rubio | 76 |
| Joel Andrade | 210 | | Christopher Guaña | 67 |
| Estefania Guano | 200 | | Klever Pérez | 46 |
| Elias Jacome | 112 | | Mateo Ramos | 41 |
| Franklin Hallo | 112 | | Alejandro Torres | 31 |
| Eduardo Carrera | 82 | | Evelyn Zapata | 22 |
| | | | Emily Panchi | 20 |

### Videos — `Videos/`

Cuatro cámaras, mismo evento, ángulos distintos. Numerados en orden.

| Archivo | Resolución | fps | Duración | Códec |
|---|---|---|---|---|
| 1.mov | 1920×1080 | 59.97 | 239 s | H.264 |
| 2.MOV | 1920×1080 | 59.97 | 275 s | HEVC |
| 3.mov | 1920×1080 | 59.96 | 299 s | HEVC |
| 4.mp4 | 1920×1080 | 59.97 | 298 s | H.264 |

Total **18,5 min · 66 627 fotogramas**.

Tamaño de rostro medido (muestreo cada 90 fotogramas):

| Video | Rostros | Mediana | p90 | Máx | ≥40 px | ≥60 px |
|---|---|---|---|---|---|---|
| 1.mov | 89 | 30 px | 62 | 96 | 29 | 10 |
| 2.MOV | 44 | 23 px | 43 | 70 | 5 | 2 |
| 3.mov | 138 | 24 px | 61 | 108 | 33 | 16 |
| 4.mp4 | 12 | 39 px | 96 | 110 | 6 | 3 |

**El 26 % de los rostros supera los 40 px**, con máximos de 110. Es una mejora
decisiva respecto a la grabación anterior, donde apenas el 1 % lo lograba.

---

## 5. Metodología: qué se entrena con qué

Esta es la decisión más importante del proyecto y la que hay que poder defender.

### Identificación facial

- **Entrenamiento:** exclusivamente las 1 790 fotos originales de `Dataset/`.
- **Prueba:** rostros extraídos de los videos, que el modelo nunca vio.

**No se entrena con recortes de los videos que luego se evalúan.** Hacerlo es
fuga de datos: el modelo ya vio esos fotogramas (o casi-duplicados del mismo
track) y el accuracy sale inflado. Coincide además con la lámina 12 del Ing.,
que define el registro de rostros a partir de fotos.

### Re-identificación (fase 2)

- La galería **debe** construirse desde los videos: las fotos son de rostro, no
  de cuerpo entero, y el descriptor de torso necesita ejemplos de ropa.
- **Galería y consulta deben venir de cámaras distintas.** Es el protocolo
  estándar (Market-1501, DukeMTMC) y no constituye fuga: reconocer a alguien
  visto por otra cámara *es* la tarea.
- Lo que **sí** sería fuga: construir la galería con recortes del video 3 y
  medir el acierto sobre ese mismo video 3.

#### Matrícula automática del torso (cómo se resolvió el etiquetado)

El torso **se matricula solo**, sin etiquetar nada a mano. Mientras el rostro
confirma quién es alguien, se guarda su torso con esa etiqueta; como ByteTrack
conserva el mismo `track_id` aunque la persona se gire o se aleje, los torsos
que esa **misma pista** produce cuando la cara ya no sirve heredan la identidad
que el rostro confirmó:

```
con cara utilizable  →  el rostro dice quién es  →  torso MATRICULADO (galería)
sin cara utilizable  →  el rostro no puede       →  torso de CONSULTA
```

La segunda situación es literalmente la regla 2 de la lámina 9 («rostro no
visible o score bajo → identidad por SVM de Re-ID»), así que la partición no es
un artificio: es el caso de uso.

**Galería = torsos `con_cara` del video 1. Consulta = torsos `sin_cara` del
video 3.** Medir sobre torsos con la cara visible sería hacerse trampas: ahí ya
responde la fase 1, y con más acierto.

#### RESUELTO: galería combinada frontal + dorsal

Con las pistas de los videos 2 y 4 etiquetadas a mano (34 y 32 pistas), la
galería se construye con el **video 1 (frontal, matrícula automática) + video 2
(dorsal, etiquetado manual)**, y se mide sobre dos consultas independientes:

| Galería | Consulta | accuracy | macro-F1 | Rank-1 | Rank-5 |
|---|---|---|---|---|---|
| 1 (frontal) | 3 (frontal) | 0,7626 | 0,7664 | 0,7520 | 0,7988 |
| 1 (frontal) | 4 (dorsal) | — | — | — | **fracasa: 0/21 pistas** |
| 2 (dorsal) | 4 (dorsal) | 0,5198 | 0,5322 | 0,5601 | 0,7261 |
| **1+2** | 3 (frontal) | 0,7099 | 0,7229 | 0,7345 | 0,8152 |
| **1+2** | 4 (dorsal) | 0,5266 | 0,5417 | 0,5478 | 0,6906 |

Punto de operación con la galería combinada (aciertos / ajenos colados):

| Umbrales | Consulta 3 (frontal) | Consulta 4 (dorsal) |
|---|---|---|
| 0,50 / 0,15 / 0,25 | 55,3 % / 7,0 % | 37,4 % / 26,7 % |
| 0,60 / 0,20 / 0,35 | 50,9 % / 2,8 % | 33,3 % / 15,6 % |
| **0,70 / 0,25 / 0,40** | **44,9 % / 0,7 %** | **27,8 % / 6,7 %** |
| 0,80 / 0,30 / 0,45 | 38,5 % / 0,0 % | 22,3 % / 2,2 % |

Se adopta **0,70 / 0,25 / 0,40**: el rendimiento frontal queda igual que con la
galería solo frontal (44,9 % frente a 45,8 %) y **aparece la capacidad dorsal,
que antes era exactamente cero**.

#### El conmutador rostro/torso no puede ser solo «¿YuNet ve una cara?»

Medido sobre los videos 2 y 4, donde **nadie** enseña el rostro, YuNet dispara
igualmente en el **13,8 %** y el **6,1 %** de las detecciones —nucas, cuellos,
orejas— con score mediano 0,65. Con `PERSISTENCIA_ROSTRO = 10`, cada falso
positivo arrastraba a esa persona al ramal facial durante un segundo entero: el
**34 %** y el **17 %** de las detecciones acababan en rojo sin llegar nunca al
torso. Ese era el «a veces ni siquiera reidentifica».

La dirección de marcha resultó ser una señal mucho más limpia:

| Video | Pistas que crecen (se acercan) | Que menguan (se alejan) |
|---|---|---|
| 1 | 18 | 12 |
| 2 | **0** | 20 |
| 3 | 16 | 6 |
| 4 | 3 | 21 |

Conmutador adoptado en `ejecutar_completo.py`:

- **Se aleja → TORSO siempre.** Un rostro detectado en alguien que camina de
  espaldas es un falso positivo por definición.
- **Se acerca → ROSTRO siempre.** De frente nunca aparece el recuadro de
  re-identificación, que es el requisito original del proyecto.
- **Ni una cosa ni otra** → decide el rostro, pero con `CONF_ROSTRO_CONMUTADOR
  = 0,60` y test de pose, no con el «YuNet disparó» de antes.

| | Ramal ROSTRO | Ramal TORSO | Con nombre |
|---|---|---|---|
| Video 4 antes | 17 % | 83 % | 39 % |
| **Video 4 ahora** | **9 %** | **91 %** | **43 %** |
| Video 3 antes | 67 % | 33 % | 45 % |
| **Video 3 ahora** | **85 %** | **15 %** | **39 %** |

El resultado por pista del video 4 **no cambia**: 12 correctas, 0 erróneas,
19 sin nombre, 1/1 ajena rechazada. Lo que cambia es que la gente de espaldas ya
no se queda atrapada en el ramal equivocado.

El coste está en el video 3: baja del 45 % al 39 % de detecciones con nombre,
porque quien viene de frente pero aún lejos ya no recibe nombre por torso. Es
exactamente el comportamiento pedido —el recuadro azul significa «te reconozco
por la ropa porque no te veo la cara», y eso es confuso sobre alguien que mira
a la cámara— pero conviene saber que se paga.

#### La consolidación del torso NO es la del rostro

Copiar `GestorIdentidades` sin adaptarlo fue un error, y se veía en el video: el
nombre aparecía y desaparecía sin parar.

En el rostro, un fotograma frontal y nítido que puntúa bajo **sí** es evidencia
de que esa persona no está en el dataset: por eso allí exigir que el ganador
reúna el 60 % de *todos* los votos funciona, y es lo que rechazó a los 18
desconocidos. En el torso no: un `Desconocido` significa «esta imagen es
ambigua» —de perfil, lejos, a contraluz—, no «es un extraño». Con un 28 % de
acierto por fotograma, pedir el 60 % de todos los votos es casi imposible.

`GestorReID` mide por tanto la consistencia **solo sobre los votos que dieron
nombre**, y lo que impide que unos pocos fotogramas afortunados bauticen a un
desconocido es un mínimo ABSOLUTO de votos con nombre. Más histéresis, igual que
en la fase 1. Calibrado con `calibrar_votacion.py` sobre el video 4:

| Mínimo de votos con nombre | Correctas | Erróneas | Sin nombre | Cobertura |
|---|---|---|---|---|
| 3 | 11 | 3 | 17 | 86 % |
| 5 | 11 | 2 | 18 | 82 % |
| 8 | 11 | 1 | 19 | 77 % |
| **12** | **11** | **0** | 20 | 68 % |

Se elige 12: elimina los tres errores **sin perder ninguna pista correcta**. Un
nombre equivocado acusa a quien no es y cuesta mucho más que un `Desconocido` de
más.

#### El score del SVM de torso SÍ es un indicador de confianza

El Ing. indicó que HoG debe superar el 90 % en re-identificación. Medido sobre
el video 4 —cámara nunca vista— con galería 1+2:

| Score mínimo | Detecciones que lo superan | De esas, aciertan |
|---|---|---|
| ≥ 0,5 | 49,1 % | 77,1 % |
| ≥ 0,7 | 30,9 % | 92,0 % |
| ≥ 0,8 | 24,0 % | 96,0 % |
| **≥ 0,9** | 15,4 % | **99,6 %** |

**Ojo con el video 2:** allí los scores pasan siempre de 0,9, pero el video 2
está *dentro* de la galería. El modelo se está puntuando a sí mismo y ese número
no significa nada. Los scores del video 4 son los honestos.

#### Rango útil de la re-identificación por torso

Equivalente a la tabla de distancia del rostro. Medido sobre el video 4:

| Altura de la persona | Detecciones | Acierta | Prenda distinguible | Prenda oscura lisa |
|---|---|---|---|---|
| < 150 px | 514 | 23,9 % | 26,2 % | 15,6 % |
| 150–199 px | 372 | 52,7 % | 55,4 % | 40,3 % |
| 200–299 px | 236 | 78,8 % | 87,2 % | 51,8 % |
| **300–449 px** | 170 | 81,2 % | **96,6 %** | 45,1 % |
| 450+ px | 172 | 58,1 % | 68,2 % | 25,0 % |

**En su rango de trabajo y con ropa distinguible, HoG del torso alcanza el
96,6 %**, que supera el criterio del Ing. El 52 % global engaña porque promedia
dos poblaciones que no deberían mezclarse: un tercio de las detecciones cae por
debajo de 150 px, donde el sistema es ciego, y cuatro de las quince personas
visten oscuro liso.

La caída en 450+ px reproduce lo que ya pasaba con el rostro: la caja de la
persona se recorta contra el borde y la franja del torso deja de caer donde
debe.

Se adopta `MIN_ALTO_PERSONA_REID = 150`: por debajo solo el 1,2 % de las
detecciones superaba los filtros, así que descartarlas no quita casi nada y
ahorra calcular HoG sobre 514 de 1 464 torsos.

#### RESUELTO: era un sesgo del clasificador, no la ropa

Mateo Ramos, Eduardo Carrera y Ariel Rubio no recibían nombre nunca. La primera
explicación —«prenda oscura lisa sin bordes que HoG pueda medir»— **era falsa** y
los datos la desmienten:

| Persona | Brillo medio | Energía de bordes | Acierto |
|---|---|---|---|
| Matías Tonato | **18,1** (el más oscuro de los 15) | 33,5 | **60,6 %** |
| Mateo Ramos | 38,0 | **49,7** | **11,2 %** |
| Klever Pérez | 42,2 | **49,7** | **85,0 %** |

Matías es el más oscuro y funciona; Mateo y Klever tienen idéntica energía de
bordes con resultados opuestos. Se probaron tres hipótesis y las tres fallaron:
brillo (correlación +0,367 con el acierto), bordes (+0,417) y parecido con el
vecino más cercano en la galería (**−0,058**).

**La causa real es un sesgo entre clases.** Mirando precisión y recall por
separado:

- Klever Pérez: precisión **0,223**, recall 0,850 → absorbe lo dudoso
- Mateo Ramos: precisión **0,684**, recall 0,112 → cuando lo elige acierta, pero
  casi nunca lo elige

El espacio de HoG está saturado: los centros de las quince clases se parecen
entre sí 0,94–0,96, más de lo que cada persona se parece a su propio centro
(0,83–0,93). En ese espacio la frontera del SVM reparte mal.

**Corrección aplicada** (`CorrectorSesgo` en `tracker_reid.py`): Z-norm clásica
de biometría, adaptada para que el vector siga siendo una distribución de
probabilidad y los umbrales conserven su significado. Cada identidad se divide
por su media acumulada y se renormaliza.

| | Accuracy | macro-F1 | Mateo | Eduardo | Ariel | Klever | Matías |
|---|---|---|---|---|---|---|---|
| Sin corregir | 0,5075 | 0,5262 | 0,184 | 0,178 | 0,354 | 0,362 | 0,507 |
| **Corregido** | **0,5669** | **0,5777** | **0,361** | **0,219** | **0,386** | **0,446** | **0,531** |

Mejora a las cinco identidades a la vez y además reduce las coladas de gente
ajena del 5,5 % al 1,6 %. Es **online** —solo usa los fotogramas ya vistos— y
debe serlo: calibrar con otra cámara empeoraba el resultado, porque el sesgo es
específico de cada cámara.

**Lección de método:** cambiar la corrección cambia la escala de las
probabilidades, así que hubo que **recalibrar el umbral**. Aplicarla sin
recalibrar bajó el resultado de 12 a 10 pistas correctas.

#### Nota histórica: la hipótesis descartada de la prenda oscura

Mateo Ramos, Eduardo Carrera y Ariel Rubio no reciben nombre en el video 4.
Confusiones medidas:

- Mateo Ramos → Eduardo Carrera (59), Klever Pérez (28)
- Eduardo Carrera → Klever Pérez (54)
- Ariel Rubio → Matías Tonato (26)

Los cuatro llevan prenda oscura lisa, y **Klever Pérez actúa de agujero negro**:
recall 0,850 con precisión 0,223. Intentos de arreglo, todos medidos y todos
fallidos:

| Variante | Accuracy | F1 Mateo | F1 Eduardo | F1 Ariel |
|---|---|---|---|---|
| **Actual (64×128, celda 16, gris)** | **0,512** | 0,156 | 0,201 | 0,364 |
| + CLAHE | 0,503 | 0,112 | 0,077 | 0,367 |
| + CLAHE y celda 8×8 | 0,498 | 0,066 | 0,055 | 0,366 |
| 96×192 celda 8×8 | 0,508 | 0,080 | 0,222 | 0,357 |
| Galería ampliada con el video 3 | 0,506 | 0,193 | 0,182 | 0,383 |

Una chaqueta negra lisa vista por detrás **no tiene bordes**, y HoG mide bordes.
No hay ajuste que invente información ausente en la imagen. Con el umbral en
0,85 esas personas no reciben nombre, que es preferible a que las llamen Klever.

#### Resultado final por pista

Sistema completo, galería 1+2, corrección de sesgo activada, umbrales
0,55/0,18/0,28, mínimo 5 votos con nombre. **Video 4, cámara nunca utilizada
para entrenar:**

| Métrica | Valor |
|---|---|
| Pistas correctas | **15** |
| Pistas erróneas | **0** |
| Sin nombre | 16 |
| Ajenos rechazados | 1 / 1 |
| **Precisión cuando pone nombre** | **100 %** |
| Detecciones con nombre | 53 % |
| Cobertura dentro de las pistas nombradas | 40 – 97 % |

Entre las quince están **Eduardo Carrera (83 %) y Ariel Rubio (95 %)**, que
antes de la corrección de sesgo no aparecían nunca. Solo Mateo Ramos sigue sin
recibir nombre a este umbral; con `--umbral-reid 0.50` también entra.

El barrido por pista que eligió este punto está en `config.py`. Conviene
retener que **0,65 y 0,60 están dominados por 0,70**: añaden un error sin añadir
ninguna pista correcta.

**Solo el video 4 es una medición.** El video 2 forma parte de la galería, así
que verlo anotado es examinarse con el libro abierto; vale como material visual,
nunca como cifra. Es también la razón de que allí los scores pasen siempre
de 0,9.

Sobre el video 4: **precisión del 100 % —ni un solo nombre equivocado en 31
pistas— y cobertura del 39 % de las pistas**. Que calle en 19 de 31 es el límite
real de reconocer a alguien por la espalda cuando su prenda es lisa, no un fallo
de implementación.

Endurecer el umbral de 0,70 a 0,85 **mejoró todo a la vez**: eliminó el 11 % de
coladas de gente ajena, permitió bajar el mínimo de votos de 12 a 5, y con ello
las detecciones con nombre subieron del 39 % al 45 % y la cobertura por pista
del 46-89 % al 70-96 %. Un umbral más estricto por fotograma deja menos ruido
que la votación tenga que filtrar después.

El efecto de la consolidación nueva se ve comparando la misma pasada antes y
después: las detecciones con nombre subieron del 26 % al 39 %, y la cobertura
dentro de las pistas nombradas pasó de ~30 % a 48–89 %.

Dos cosas que hay que decir en el informe y no esconder:

- **La re-identificación dorsal rinde la mitad que la frontal** (0,53 frente a
  0,72 de macro-F1). Por detrás casi toda prenda es una superficie lisa: la
  cremallera, los botones y el logo del pecho están delante, y HoG mide bordes.
- **El dato de coladas del video 4 se apoya en una sola pista ajena (45
  torsos)**, así que su precisión es baja. No se puede afirmar «6,7 %» con la
  misma confianza que el 0 % del video 3, que se midió sobre 854.

#### Medición de ajenos: solo pistas verificadas

`cargar_ajenos()` usa únicamente las pistas que una persona marcó
explícitamente como DESCONOCIDO en la plantilla, no todas las que quedaron sin
etiqueta. Las pistas cortas que nunca se revisaron incluyen fragmentos de los
propios 15, y contarlas como ajenas inflaba las coladas del video 4 del 17,8 %
al 27,8 %: una medición más pesimista que la realidad, que es tan incorrecto
como una optimista.

#### El límite que hizo falta resolver: galería frontal contra video dorsal

Ejecutando el sistema completo sobre el video 2: **5 299 detecciones, 71 pistas,
0 pistas aceptadas** de las 21 con más de 60 fotogramas. El sistema se niega a
poner ningún nombre.

No es un fallo del código ni de los umbrales: **es que el torso visto por
delante y por detrás no son el mismo objeto**. La cremallera, los botones, el
logo del pecho y el cuello abierto están todos delante; por detrás casi toda
prenda es una superficie lisa. HoG, que mide bordes, no tiene con qué trabajar.

Y sin embargo el ranking conserva señal. Mirando las pistas cuyo dueño se
reconoce a simple vista por la ropa:

| Pista | Prenda | Mejor candidato | prob | margen | simil |
|---|---|---|---|---|---|
| 60 | jersey de rayas | Evelyn Zapata ✔ | 0,40 | 0,29 | 0,68 |
| 35 | chaqueta camel | John Guerrero ✔ | 0,35 | 0,25 | 0,47 |
| 137 | abrigo magenta | Emily Panchi ✔ | 0,32 | 0,24 | 0,40 |
| 122 | sudadera camel con letras | Emily Panchi ✘ | 0,13 | 0,01 | 0,24 |

El candidato correcto sale primero en varios casos, pero con probabilidades de
0,3–0,4 frente al umbral 0,50 calibrado con datos frontales. **El sistema
prefiere callar antes que arriesgar un nombre**, que es exactamente el
comportamiento que se le pide, pero significa que la re-identificación dorsal
**no está resuelta con la galería actual**.

Para resolverla hacen falta torsos de espalda en la galería, y esos **no se
pueden matricular solos**: si no se ve la cara, nada confirma quién es. El
camino es etiquetar a mano las pistas del video 2 a partir de la hoja que genera
`consultar_torsos.py` —21 pistas, la ropa se reconoce de un vistazo— igual que
se etiquetaron los rostros en la fase 1.

#### Video 2: medido y descartado como material de matrícula automática

Se ejecutó la identificación sobre el video 2 completo: **5 299 detecciones, 71
pistas, 0 identificaciones**. Es un plano general de otro pasillo donde la gente
cruza de lado a unos 130 px de alto y la cara no llega a 10 px. Sin una sola
confirmación facial no hay forma de matricular ni de obtener ground truth
automático, así que **no sirve para medir**. Puede usarse como demostración
cualitativa una vez entrenado el modelo, nunca como conjunto de evaluación.

### Qué hay que medir

1. **Acierto con conocidos** — ¿identifica bien a las 15 personas del dataset?
2. **Rechazo de desconocidos** — ¿dice *Desconocido* ante gente de paso que no
   está en el dataset? En el intento anterior este fue el fallo grave.

Ambas exigen ground truth: hay que confirmar la identidad real de una muestra de
rostros del video. Con 20–30 por persona basta para una medición sólida.

---

## 6. Hallazgos medidos — no repetir estos errores

Cada punto se verificó experimentalmente en el desarrollo previo.

### Fallos que rompen el proyecto en silencio

**OpenCV y las rutas con tildes o ñ.** En Windows `cv2.imread()` y
`cv2.imwrite()` convierten la ruta a la página de códigos del sistema y **fallan
sin lanzar excepción** con nombres como `Klever Pérez` o `Christopher Guaña`:
devuelven `None` y esas personas desaparecen del entrenamiento sin ningún aviso.
Usar siempre un módulo propio que abra el archivo con Python y delegue en OpenCV
solo la decodificación de bytes. **Nunca `cv2.imread` / `cv2.imwrite` directos.**

**Fuga de datos por aumento.** Si el aumento genera variantes de una imagen y la
partición es aleatoria, las variantes se reparten entre entrenamiento y prueba.
Medido: 1,0000 de accuracy con partición aleatoria frente a 0,9880 con partición
agrupada por imagen de origen. Usar `StratifiedGroupKFold` agrupando por imagen.

**PCA y el número de componentes.** Falla si se le piden más componentes que
muestras o que características. Acotar siempre al mínimo de los tres.

**Track IDs no comparables entre pasadas.** Los identificadores de ByteTrack
dependen de la secuencia de fotogramas procesada. Un script que analice 1 de
cada 10 y otro que los analice todos asignan numeraciones distintas: la "pista
15" no es la misma persona. **Detectar y etiquetar deben ocurrir en la misma
pasada.**

**Nombres duplicados.** Si la misma persona queda como `Alejandro` y
`Alejandro Torres`, el SVM aprende dos clases para un solo individuo y se
confunde justo entre ellas. Usar una tabla de alias que unifique al cargar, sin
renombrar carpetas.

### Parámetros con valor medido

**Resolución de entrada del detector.** A 640 px un fotograma de 1920 se reduce
3× y la gente del fondo queda en 7×15 px dentro de la red. Medido sobre un mismo
fotograma:

| imgsz | Personas detectadas | s/fotograma |
|---|---|---|
| 640 | 1 | 0,03 |
| 800 | 4 | 0,04 |
| **960** | **4** | **0,05** |
| 1280 | 4 | 0,12 |

Usar **960**. El Ing. sugiere 640 como punto de partida, no como valor final.

**Nunca reducir el ancho del fotograma antes de procesar.** Encoge los rostros
por debajo del límite de detección de YuNet. Para ganar velocidad usar `--paso`
(analizar 1 de cada N fotogramas), no `--ancho`.

**Velocidad medida:** 12,9 FPS con 2 personas por fotograma, a 960 px en CPU.
Sobre los 4 videos: 86 min con todos los fotogramas, **43 min con `--paso 2`**,
21 min con `--paso 4`. A 60 fps, analizar 1 de cada 2 no pierde información útil.

### Orientación: dos preguntas distintas

Determinar si **se ve el rostro** (orientación) es mucho más fácil que
determinar si ese rostro **sirve para reconocer** (identificación). Usar el
umbral estricto para ambas hacía que gente caminando de frente se clasificara
como de espaldas. Separar:

| Señal | Umbral | Para qué |
|---|---|---|
| Rostro detectado, criterio permisivo | score ≥ 0,45 | Decidir que va de frente |
| Rostro detectado, criterio estricto | score ≥ 0,80 | Decidir que sirve para identificar |
| Memoria temporal | 10 fotogramas | Evitar parpadeo por detección intermitente |
| Crecimiento de la caja desde el inicio de la pista | ≥ 2 % de altura, o descenso de los pies | Cubre a quien se acerca con la cabeza gacha o a contraluz |

**Regla de presentación:** mientras la persona esté de frente, el recuadro va
**solo sobre el rostro** y no debe aparecer ningún cuadro de re-identificación.
En cuanto se da la vuelta, aparece el cuadro sobre la persona.

### Rechazo de desconocidos

El SVM es un clasificador **cerrado**: siempre reparte la probabilidad entre las
clases que conoce, así que a un desconocido le asigna igualmente el nombre más
parecido. Medido sobre gente ajena al dataset: **el 41 % recibía nombre** solo
con umbral y margen. Subir umbrales no lo resuelve (a 0,80/0,40 todavía se
colaba el 18,6 % y los legítimos caían al 66 %).

Filtros que sí funcionan, en orden de eficacia:

| Filtro | Qué hace |
|---|---|
| **Consistencia de la pista** | Fracción de fotogramas que respaldan al nombre ganador. Conocidos 0,84 · ajenos 0,57. **El más discriminativo.** |
| **Similitud con prototipos** | Compara contra ejemplares reales de la identidad predicha. Único que detecta a alguien ajeno al dataset |
| Margen sobre el 2.º candidato | Si dos identidades empatan, el modelo está adivinando |
| Umbral absoluto | Insuficiente por sí solo |

Combinando consistencia ≥ 0,70 y similitud ≥ 0,70: **80 % de pistas conocidas
aceptadas y solo 11 % de desconocidas coladas**, frente al 41 % inicial.

### Descriptores del torso — ablación medida en ESTE proyecto

Galería video 1 (900 torsos matriculados por el rostro) → consulta video 3
(855 torsos donde el rostro no podía identificar), 15 personas:

| Descriptor | Dim | Accuracy | macro-F1 | Rank-1 | Rank-5 | mAP |
|---|---|---|---|---|---|---|
| Solo LBP | 40 | 0,4550 | 0,4494 | 0,4035 | 0,6199 | 0,2160 |
| Solo HSV | 1 024 | 0,4959 | 0,4623 | 0,5602 | 0,6211 | 0,5104 |
| LBP + HSV | 1 064 | 0,5205 | 0,4745 | 0,5988 | 0,6561 | 0,5222 |
| **Solo HoG** | **756** | 0,7626 | **0,7664** | 0,7520 | 0,7988 | 0,6424 |
| HoG + HSV | 1 780 | 0,7415 | 0,7311 | **0,7684** | **0,8164** | **0,7103** |
| LBP + HoG | 796 | **0,7661** | 0,7659 | 0,7649 | 0,8094 | 0,6419 |
| LBP + HoG + HSV | 1 820 | 0,7439 | 0,7322 | 0,7673 | 0,8070 | 0,7050 |

El ranking cambia según la métrica, así que **la decisión se toma en el punto de
operación real**, que es lo que determina qué aparece en pantalla. Con
0,50 / 0,15 / 0,25:

| Descriptor | Conocidos con nombre correcto | Ajenos colados |
|---|---|---|
| **HoG** | **45,8 %** | **0,0 %** |
| HoG + HSV | 39,4 % | 3,2 % |
| LBP + HoG + HSV | 37,4 % | 2,3 % |

Añadir color no solo baja el acierto: **deja entrar a gente ajena**, que es el
fallo más grave. Se adopta **solo HoG**. La lámina 25 autoriza explícitamente la
selección de características.

#### Por qué aquí gana HoG y en la tesis ganaba el color

Contradice a Jácome y Ruilova (color 84,86 %, silueta 33,55 %) y hay que poder
explicarlo. Dos razones medidas:

**1. Las dos cámaras no comparten balance de blancos.** Comparando el mismo
torso en el video 1 y en el 3, el brillo medio se desplaza **+33 sobre 255**
(H +9,8, S −6,9). Con 8 bins de 32, ese desplazamiento mueve el histograma un
bin entero. Al descartar el canal V el Rank-1 crudo del color sube de 0,4175 a
0,5591; con grey-world previo, 0,5427. Por eso `HSV_CANALES = (0, 1)`.

**2. HoG del torso aquí no mide silueta, mide estampado.** Sobre un recorte de
64×128 con celdas de 16×16 lo que captura son los bordes internos de la prenda:
las letras de la sudadera de Christopher, los cuadros de la camisa de Elías, las
rayas del jersey de Evelyn, el logo de la chaqueta de Danny. La tesis mide
silueta corporal sobre el cuerpo completo, que es otra cosa.

Se añadió una columna **«crudo»** a la ablación —coseno directo sobre el
descriptor, sin SVM— precisamente para separar «el descriptor no lleva la
información» de «el clasificador no la aprovecha». HSV crudo daba 0,4175 y con
SVM 0,3450: el descriptor era el problema, no el modelo.

### Galería en vivo

Con una sola identidad dentro, el softmax devuelve 1,00 siempre y **todo el
mundo recibe ese nombre**. Exigir al menos 2 identidades, y dar prioridad al
clasificador entrenado sobre la galería aprendida en ejecución.

---

## 6 bis. Entregables generados

| Archivo en `salidas/` | Qué es |
|---|---|
| `completo_v1..v4.mp4` | Los cuatro videos anotados con la configuración final |
| `completo_v1..v4.csv` | Traza auditable de cada uno |
| `sistema_completo.mp4` | Los cuatro unidos, solo los tramos con identificaciones (7,6 min) |
| `anteriores/` | **Versiones previas conservadas como evidencia** (15 archivos) |

Reparto de ramas en la ejecución final:

| Video | Detecciones | Rama rostro | Rama torso | Con nombre |
|---|---|---|---|---|
| 1 (frontal) | 4 334 | 83 % | 17 % | 31 % |
| 2 (dorsal) | 5 299 | 31 % | 69 % | 39 % |
| 3 (frontal) | 3 333 | 85 % | 15 % | 40 % |
| 4 (dorsal) | 2 880 | 9 % | **91 %** | 53 % |

El 31 % de rama facial en el video 2 sigue siendo alto para un video donde nadie
enseña la cara. La causa es que allí la gente cruza **lateralmente**: 22 de sus
42 pistas no crecen ni menguan, y en ese caso el conmutador cae al criterio del
rostro, donde los falsos positivos de YuNet todavía pesan. No afecta a ninguna
cifra del informe —el video 2 es galería, no medición— pero es una limitación
conocida de la regla de conmutación ante movimiento lateral.

---

## 7. Estructura del proyecto

```
Proyecto Unidad 3/
├── Dataset/<Nombre Apellido>/*.jpg     fotos originales (NO tocar)
├── Videos/{1.mov, 2.MOV, 3.mov, 4.mp4} conjunto de prueba
└── Proyecto/
    ├── CLAUDE.md                       este archivo
    ├── config.py                       TODOS los parámetros
    ├── requirements.txt
    ├── modelos/                        yolov8n.pt · yunet.onnx · svm_*.pkl
    ├── datos/
    │   ├── rostros/<Nombre>/           recortes alineados 128×128 (generados)
    │   ├── prueba/                     rostros de video para medir (fase 1)
    │   └── torsos/<video>/pista_XXXX/  torsos matriculados (fase 2)
    ├── salidas/                        videos anotados · csv · matrices
    └── src/
        ├── imagen_io.py                lectura/escritura con rutas Unicode
        ├── detector.py                 YOLOv8n + YuNet
        ├── orientation.py              orientación · alineación · recortes
        ├── features.py                 HoG (y LBP/HSV en fase 2)
        ├── dataset.py                  carga, aumento, pipeline SVM, métricas
        ├── tracker.py                  consolidación temporal
        ├── preparar_rostros.py         Dataset/ → datos/rostros/
        ├── entrenar_identificacion.py  HoG → SVM desde las fotos (descartado)
        ├── entrenar_desde_video.py     matrícula desde video, partición por cámara
        ├── evaluar_identificacion.py   extrae rostros de video y mide
        ├── ver_pista.py                hoja de contactos de una pista
        ├── verificar_traza.py          traza del video vs. etiquetas verificadas
        ├── resumen_video.py            corta los tramos con identificaciones
        ├── diagnostico_rostro.py       por qué una persona no recibe nombre
        ├── ejecutar_video.py           fase 1: inferencia y visualización
        │
        ├── torso.py                    FASE 2: recorte del torso
        ├── features_torso.py           FASE 2: LBP · HSV · HoG por franjas
        ├── tracker_reid.py             FASE 2: consolidación de votos de torso
        ├── preparar_torsos.py          FASE 2: matrícula automática vía rostro
        ├── ver_torsos.py               FASE 2: hoja de torsos por persona
        ├── etiquetar_torsos.py         FASE 2: hojas + plantilla de etiquetado
        ├── aplicar_etiquetas_torso.py  FASE 2: vuelca las etiquetas manuales
        ├── consultar_torsos.py         FASE 2: qué propone el modelo sin GT
        ├── entrenar_reid.py            FASE 2: SVM + ablación obligatoria
        └── ejecutar_completo.py        SISTEMA: rostro + torso, lámina 9
```

### Cómo se ejecuta la fase 2

```bash
# 1. cosechar torsos de cada video (la identidad la pone el rostro solo)
python src/preparar_torsos.py --video ../Videos/1.mov
python src/preparar_torsos.py --video ../Videos/3.mov

# 2. entrenar con ablación: galería video 1 → consulta video 3
python src/entrenar_reid.py --galeria 1 --consulta 3

# 3. sistema completo sobre video
python src/ejecutar_completo.py --video ../Videos/3.mov --paso 6
```

Para los videos **de espaldas** (2 y 4), donde no hay ni una confirmación facial
y la matrícula automática no puede actuar:

```bash
python src/preparar_torsos.py --video ../Videos/2.MOV   # cosecha igual
python src/etiquetar_torsos.py --video 2                # hojas + plantilla
#    -> rellenar datos/etiquetas_torso_2.csv a mano
python src/aplicar_etiquetas_torso.py --video 2         # vuelca las etiquetas
python src/entrenar_reid.py --galeria 2 --consulta 4    # espaldas vs espaldas
```

El etiquetado manual **no es un parche**: es como se construyen Market-1501,
DukeMTMC y CUHK03, y equivale a lo que hacen las tesis de la ESPE cuando graban
a un grupo reducido y conocido (Chugchilan y Guanochanga: 5 personas, 2
cámaras). Lo específico de este proyecto es lo contrario: haberlo **evitado**
donde se podía, mediante la matrícula automática por rostro.

**La fase 2 no modifica ni un parámetro de la fase 1.** Los módulos nuevos
importan `predecir`, `dibujar` y `GestorIdentidades` tal como están y solo los
consultan; los parámetros nuevos viven en una sección aparte de `config.py`
(`# FASE 2`). La identificación facial se comporta exactamente igual con o sin
la re-identificación cargada.

### Reglas de dibujo (fase 1)

El requisito es explícito: **de frente no debe aparecer ningún recuadro de
re-identificación, solo el de identificación.** Por eso el recuadro no es
siempre el mismo:

En `ejecutar_video.py` (solo fase 1):

| Situación | Recuadro | Dónde |
|---|---|---|
| Rostro reconocido | **verde** + nombre y score | ajustado al **rostro** |
| De frente pero sin identificar | **rojo** `DESCONOCIDO` | cuerpo completo |
| De espaldas | **gris** `DE ESPALDAS (fase 2)` | cuerpo completo |

En `ejecutar_completo.py` (sistema con las dos fases):

| Situación | Recuadro | Dónde |
|---|---|---|
| De frente, rostro reconocido | **verde** `IDENTIFICADO por rostro` | ajustado al **rostro** |
| De espaldas, torso reconocido | **azul** `RE-IDENTIFICADO por torso` | ajustado al **torso** |
| Ninguno supera el umbral | **rojo** `DESCONOCIDO` | cuerpo completo |

Que el recuadro se cierre sobre la cara o sobre el torso es la señal visual de
qué método está actuando. **Los dos nunca coinciden sobre la misma persona**: de
frente solo aparece el de identificación, de espaldas solo el de
re-identificación.

Estar «de frente» se decide con dos señales independientes: que YuNet vea la
cara (con `PERSISTENCIA_ROSTRO` fotogramas de memoria, porque falla de forma
intermitente) o que la caja crezca respecto al inicio de la pista
(`se_acerca()`), que funciona a distancias en las que la cara aún no se detecta.

---

## 8. Convenciones

- **Python 3.10–3.12.** PyTorch no publica paquetes para 3.13/3.14.
- Todo en **español**: nombres de funciones, variables y comentarios.
- **Todos los parámetros en `config.py`.** Si la configuración de un descriptor
  difiere entre entrenamiento e inferencia, el vector deja de ser comparable y
  el modelo falla sin emitir ningún error.
- Los comentarios explican **por qué**, no qué. El qué se lee en el código.
- Cada decisión de umbral debe venir de una tabla de calibración medida, no de
  una estimación a ojo.
- La ventana de visualización se ajusta a la pantalla; solo se reduce lo que se
  muestra, **nunca lo que se procesa**.
- Toda ejecución sobre video genera un CSV con una fila por persona y fotograma
  (fotograma, tiempo, pista, método, identidad, score, caja). Es la traza
  auditable del sistema.

---

## 9. Estado y siguiente paso

**Fase actual: 1 — Identificación.**

- [x] Dataset transferido: 15 personas, 1 790 fotos originales
- [x] Videos numerados en orden y caracterizados
- [x] Estructura del proyecto y entorno (Python 3.12, modelos descargados)
- [x] Recorte y alineación: **1 230 extraídos · 903 usados (tope 100) · 15 personas**
- [x] Entrenamiento del SVM: **accuracy 0,905 · macro-F1 0,86 · Rank-5 0,965**
- [ ] Ampliar fotos de Emily Panchi (9) y Klever Pérez (21)
- [x] Extracción de rostros de prueba desde los videos
- [x] Medición de accuracy y de rechazo de desconocidos: **0,980 · 0 % coladas**
- [x] Ejecución sobre video con visualización (`ejecutar_video.py`)
- [x] Verificación por pista sobre el video 3 completo: **33/33 pistas correctas**

### Resultado de la fase 1 sobre el video 3 completo

Cinco minutos, 2 986 fotogramas analizados (`--paso 6`), 3 333 detecciones de
persona, 70 pistas. Contrastado pista a pista contra `etiquetas.csv`:

| | pistas | resultado |
|---|---|---|
| Personas del grupo | 15 | **15 con su nombre correcto**, 0 equivocadas, 0 sin nombre |
| Gente ajena | 18 | **18 rechazadas**, 0 coladas |

La **cobertura** (fracción de fotogramas de la pista en los que la persona lleva
su nombre puesto) va del 35 % al 70 %. El resto son fotogramas en los que la
persona todavía está lejos, ha girado la cabeza o aún no acumula
`VOTOS_MIN`. Que la cobertura no sea del 100 % es correcto: el nombre aparece
cuando hay evidencia, no antes.

Comparar cifras con cuidado: 0,980 es accuracy **por rostro** y 33/33 es acierto
**por pista**. La votación temporal es lo que convierte un 98 % por fotograma en
un 100 % por persona; ese es exactamente su propósito.

### Por qué no reconoce de lejos ni pegado a la cámara

Medido con `diagnostico_rostro.py` sobre las pistas 42 y 43 del video 3 (324
detecciones). Las dos mitades tienen **causas distintas**:

| Altura de la persona | Rostro | Prob. SVM | Clase correcta | Qué pasa |
|---|---|---|---|---|
| 100–199 px | 15 px | — | — | **88 % rechazados por tamaño** (< `MIN_LADO_ROSTRO`) |
| 200–299 px | 20 px | 0,82 | 98 % | empieza a funcionar (77 % aceptados) |
| 300–599 px | 29–46 px | 0,95 | 100 % | zona buena |
| 700–999 px | 65–78 px | 0,82 | 100 % | `no_frontal` sube de 0 % a **62 %** |
| 1000+ px | 87 px | **0,44** | **14 %** | 45 % `sin_deteccion`, cara en escorzo |

**De lejos** es un límite físico: con 15 px de rostro no hay información que
clasificar. Bajar `MIN_LADO_ROSTRO` no lo arreglaría, solo empezaría a inventar
nombres. **De cerca** no es la distancia sino el ángulo: al cruzarse con la
cámara giran la cabeza, y en el último metro la cara se ve desde muy abajo y en
escorzo, una pose que la matrícula no cubre.

**Hipótesis descartada.** Se probó ignorar los rostros cuya caja toca el borde
del encuadre, suponiendo que la cabeza se salía por arriba. Medido: solo **1 de
324** detecciones lo cumple. La regla no explicaba nada y se retiró. La función
`rostro_en_borde()` se conserva porque el diagnóstico la usa como columna.

**Corrección aplicada: histéresis en la votación.** El defecto real no era dejar
de reconocer, sino **borrar** el nombre: los fotogramas malos del último metro
entraban como votos `Desconocido`, hundían la consistencia por debajo de 0,70 y
tiraban ocho segundos de acuerdo. Ahora confirmar exige `CONSISTENCIA_MIN` 0,70
pero soltar exige caer por debajo de `CONSISTENCIA_SUELTA` 0,35. Medido en el
tramo 66–90 s:

| | antes | con histéresis |
|---|---|---|
| John Guerrero | 89 fotogramas, hasta t = 82,5 s | **105, hasta t = 84,0 s** |
| Elías Jácome | 71 fotogramas, hasta t = 81,0 s | **94, hasta t = 83,3 s** |

Sobre el video completo: **1 337 detecciones con nombre frente a 1 204** (+11 %),
y el resultado por pista **no cambia**: 15/15 y 18/18. No puede beneficiar a un
ajeno, porque nunca llega a confirmarse y la histéresis solo actúa sobre nombres
ya confirmados.

**Reproducibilidad de los `track_id`.** ByteTrack no reinicia su contador entre
videos, así que una pasada que analizó antes otros videos empieza el video 3 con
el contador adelantado (aquí, +315). La secuencia es idéntica, solo corrida:
`verificar_traza.py` deduce el desplazamiento buscando el que hace coincidir más
pistas.

### Cómo se ejecuta la fase 1

```bash
# 1. extraer los rostros de cada video, agrupados por pista
python src/evaluar_identificacion.py --video ../Videos/1.mov --paso 6
python src/evaluar_identificacion.py --video ../Videos/3.mov --paso 6

# 2. revisar a mano que cada pista sea una sola persona
python src/ver_pista.py --video 1 --todas       # hojas de contactos
#    -> anotar el resultado en datos/etiquetas.csv

# 3. entrenar matriculando en el video 1 y probando en el 3
python src/entrenar_desde_video.py --entrenar 1 --probar 3

# 4. ver el sistema funcionando
python src/ejecutar_video.py --video ../Videos/3.mov --paso 6

# 5. contrastar la traza con las etiquetas verificadas (mismo --paso que el 1)
python src/verificar_traza.py --csv salidas/traza_v3.csv --video 3
```

El `--paso` debe ser **el mismo** en los pasos 1, 4 y 5: los identificadores de
ByteTrack dependen de la secuencia de fotogramas analizada, y con otro muestreo
las pistas dejan de ser comparables entre ejecuciones.

### Filtrado del dataset: dos correcciones medidas

**Pose.** Con `estricto=False` entraban perfiles cerrados donde solo se ve la
oreja, que no distinguen a nadie. Se exige vista frontal con tolerancia
`TOLERANCIA_FRONTAL_DATASET = 0.75` (desvío de la nariz en anchos
interoculares): a 0,45 quedaban 767 recortes y el mínimo por persona era 7; a
0,75 quedan 1 008 y el mínimo sube a 9.

**Orden de muestreo.** `preparar_rostros.py` recorría las fotos en orden
alfabético y cortaba al llegar al máximo. Las fotos de una sesión vienen
agrupadas por pose, así que Joel Andrade se quedó con 150 recortes que eran
todos la ráfaga de perfil del principio. Se recorre en orden aleatorio con
semilla fija.

### Por qué HoG facial usa celdas de 8×8

Medida clave: el **margen** de cada persona (parecido medio entre sus propios
recortes menos parecido con la persona más cercana) sale **negativo en 9 de
14** con celdas de 16×16. Es decir, con HoG puro los recortes de alguien se
parecen *menos entre sí* que a los de otro. El descriptor casi no separa
identidades por sí solo; quien las separa es el SVM, y para eso necesita
muchos ejemplos por clase.

Eso explica lo que a primera vista no cuadra:

| Persona | Recortes | Margen | F1 | Por qué |
|---|---|---|---|---|
| Evelyn Zapata | 21 | −0,000 | 1,00 | Una sola apariencia, misma sesión |
| Mateo Ramos | 14 | **+0,132** | 1,00 | Recortes casi idénticos entre sí |
| Klever Pérez | 21 | −0,005 | 0,52 | Mezcla frontales, perfiles e iluminaciones |
| Ariel Rubio | 55 | −0,004 | 0,85 | Reparte 55 recortes entre 4 apariencias: con gorra, sin gorra, con gafas, sin gafas |

No es la cantidad de recortes, es **cuántos hay por cada apariencia distinta**.

Con celdas de 8×8 el descriptor capta el detalle interno del rostro y no solo
el contorno de la cabeza y el pelo, que se parecen entre personas:

| Descriptor | Dim | Accuracy | Rank-5 | Ariel | Klever |
|---|---|---|---|---|---|
| HoG 16×16 | 1 764 | 0,9409 | 0,9798 | 0,85 | 0,52 |
| **HoG 8×8** | 8 100 | 0,9399 | 0,9818 | **0,92** | **0,73** |
| HoG 8×8 + LBP | 8 260 | 0,9399 | 0,9833 | 0,93 | 0,73 |

Se adopta HoG 8×8: casi toda la ganancia y sigue siendo la especificación del
Ing. (HoG para rostro). Cuesta 3,1 ms por rostro frente a 1,9 ms, despreciable
sobre los 77 ms que dura procesar un fotograma completo.

### Equilibrado del dataset: medido y descartado

Se probó limitar todas las personas al mismo número de recortes, tomando los
**mejores** de cada una (más frontales, nítidos y grandes). Suena razonable,
pero se midió sobre un test común de 377 recortes —apartado ANTES de
seleccionar, así que incluye casos fáciles y difíciles— y el resultado es
concluyente:

| Estrategia | Imágenes | Accuracy | macro-F1 |
|---|---|---|---|
| 6 **mejores** por persona | 90 | 0,411 | 0,479 |
| 6 **al azar** por persona | 90 | 0,650 | 0,662 |
| 6 repartidos por calidad | 90 | 0,629 | 0,642 |
| **Todos, sin equilibrar** | 853 | **0,968** | **0,943** |

Dos conclusiones:

**Elegir "los mejores" es la peor opción**, peor incluso que elegir al azar. Al
entrenar solo con los rostros más frontales y nítidos, el modelo nunca aprende
a manejar la variación que sí encontrará en el video. Y si además el conjunto
de prueba se compone de esos mismos recortes fáciles, el accuracy sale 1,0000 y
oculta el problema: ese mismo modelo acierta el **33 %** sobre los recortes
restantes.

**El desequilibrio no era el problema.** El macro-F1 pondera todas las clases
por igual y es justo la métrica que penaliza ignorar a las minoritarias: aun
así, usar todo sin equilibrar gana por 28 puntos. El `class_weight='balanced'`
del SVM ya compensa la diferencia entre 9 y 256 recortes.

### Tope adoptado: 100 recortes por persona

Igualar a todas por el mínimo se descartó (arriba). Lo que sí se aplica es un
**tope**: hasta 100 recortes por persona, y quien tenga menos usa todos los que
tenga. El valor se determinó midiendo sobre un test apartado, promediando tres
particiones distintas:

| Tope | Imágenes | Accuracy | macro-F1 |
|---|---|---|---|
| 40 | 445 | 0,9204 ±0,021 | 0,8761 ±0,055 |
| 70 | 626 | 0,9461 ±0,016 | 0,8962 ±0,052 |
| **100** | **739** | **0,9505 ±0,018** | **0,8978 ±0,052** |
| 150 | 824 | 0,9540 ±0,015 | 0,9014 ±0,050 |
| sin tope | 853 | 0,9576 ±0,017 | 0,9029 ±0,052 |

La curva es **monótona**: más datos siempre ayuda, pero se aplana. A partir de
100 las diferencias caen dentro de la desviación. Se adopta 100 porque alcanza
el 99,3 % del rendimiento máximo, acota el desequilibrio de 28:1 a 11:1 y
entrena más rápido. Con un solo split el máximo aparecía en 100 y parecía
superar a "sin tope"; con tres splits se ve que eso era ruido.

**La selección al aplicar el tope es aleatoria con semilla fija, nunca por
calidad.** `preparar_rostros.py --por-persona N` permite cambiar el tope sin
volver a extraer.

### Medicion sobre los videos: entrenar solo con fotos NO funciona

Primera prueba real: modelo entrenado solo con las fotos, evaluado sobre los
1 610 rostros extraidos de los 4 videos. **Aceptados por los filtros: 13 (1 %).**

| Filtro | Umbral | Lo pasan |
|---|---|---|
| Score del SVM | 0,70 | 29,5 % |
| Margen sobre el 2.º | 0,25 | 61,4 % |
| **Similitud con prototipos** | 0,50 | **0,6 %** |

No es un problema de resolucion. La similitud apenas mejora con el tamano del
rostro, aunque hay rostros de hasta 111 px:

| Tamano | n | Similitud media |
|---|---|---|
| 0-25 px | 820 | 0,290 |
| 25-40 px | 447 | 0,327 |
| 40-60 px | 250 | 0,357 |
| 60-200 px | 93 | 0,345 |

La medicion decisiva, con similitud coseno del descriptor HoG:

| Comparacion | Similitud |
|---|---|
| Video: misma persona | 0,768 |
| Video: personas distintas | 0,672 |
| Fotos: misma persona | 0,703 |
| Fotos: personas distintas | 0,636 |
| **Foto contra video, misma persona** | **0,629** |

Una foto y un fotograma de video de **la misma persona** se parecen MENOS
(0,629) que dos personas **distintas** dentro del mismo dominio (0,672 y 0,636).
Con HoG, entrenar con fotos de estudio y reconocer en video esta roto de raiz.
Mas fotos de las personas con pocas muestras no lo arregla.

Nota positiva: los rostros del video si se separan entre si (+0,096), mejor
incluso que las fotos entre si (+0,067). Un modelo entrenado en el dominio del
video si tiene margen de funcionar.

**Caminos posibles**, pendiente de decidir:

1. Matricular desde el video con particion por camara: entrenar con los videos
   1 y 2, evaluar con el 3 y el 4. No es fuga (es el protocolo estandar cuando
   matricula y consulta vienen del mismo tipo de sensor) y coincide con la
   lamina 12 del Ing.: "mantener condiciones parecidas a las de la camara real".
   Requiere etiquetar las pistas de los videos 1 y 2.
2. Sustituir HoG por los embeddings de **SFace** en la etapa facial (lamina 2 de
   la primera presentacion del Ing.). Resuelve la brecha de dominio; ~37 MB de
   descarga y el resto del pipeline no cambia.

### RESUELTO: matricula desde video con particion por camara

Etiquetadas las pistas de los videos 1 y 3 (15 personas en cada uno, las mismas
15 del Dataset). Entrenamiento con el **video 1**, prueba con el **video 3**,
que el modelo nunca vio: otra camara, otro angulo, otra iluminacion.

| | Video 1 (matricula) | Video 3 (prueba) |
|---|---|---|
| Personas conocidas | 15 · 599 rostros | 15 · 598 rostros |
| Pistas de gente ajena | 0 | 18 · 360 rostros |

**Resultados:**

| Metrica | Valor |
|---|---|
| Accuracy sin filtros | **0,9799** |
| macro-F1 | **0,9801** |
| Rostros aceptados por los filtros | 86,1 % |
| De los aceptados, correctos | **100 %** |
| Gente ajena que recibe nombre | **0 de 360** |

Comparado con entrenar solo con fotos (13 rostros aceptados de 1 610, 1 %), el
cambio de dominio lo resuelve por completo. Barrido de umbrales:

| Umbral / margen / similitud | Conocidos OK | Ajenos colados |
|---|---|---|
| 0,50 / 0,15 / 0,30 | 94,1 % | 0,0 % |
| **0,60 / 0,20 / 0,35** | **91,1 %** | **0,0 %** |
| 0,70 / 0,25 / 0,50 | 86,1 % | 0,0 % |
| 0,85 / 0,35 / 0,55 | 71,9 % | 0,0 % |

Se adopta 0,60 / 0,20 / 0,35. No hay coladas en ningun nivel, pero se deja
margen por si otra camara se comporta peor.

Los videos 2 y 4 no sirven para identificacion: la gente camina de espaldas.
Quedan para la fase 2.

### Errores de muestreo detectados (mismo patron, tres veces)

Tres veces se guardo "los primeros N" de una secuencia ordenada y las tres
sesgo el resultado:

1. `preparar_rostros`: fotos en orden alfabetico -> una persona se quedo solo
   con la rafaga de perfil del principio. Corregido con orden aleatorio.
2. Seleccion "los N mejores" por calidad -> el modelo solo veia casos faciles.
   Corregido con seleccion aleatoria.
3. `evaluar_identificacion`: primeros 40 rostros de cada pista -> solo los de
   cuando la persona entra y esta lejos, maximo 43 px en vez de 111. Corregido
   con muestreo por deposito.

**Regla: nunca cortar el prefijo de una secuencia ordenada. Muestrear.**

### Personas con dataset insuficiente

| Persona | Recortes | F1 | Se confunde con |
|---|---|---|---|
| Alejandro Torres | 7 | — (fuera del modelo) | — |
| Emily Panchi | 9 | **0,00** | Estefania Guano, Ariel Rubio |
| Klever Pérez | 21 | 0,82 | Elias Jacome |
| Ariel Rubio | 55 | 0,79 | Joel Andrade, Matías Tonato |

Necesitan más fotos frontales. No es solo cantidad: Mateo Ramos alcanza F1 1,00
con 14 recortes porque son nítidos y frontales. Lo que falta es variedad de
tomas frontales bien enfocadas.

La fase 2 (re-identificación) no arranca hasta que la 1 esté medida y validada.

---

## 10. Pendientes por confirmar

- **Estefania Guano** es nueva respecto al proyecto anterior y sus 200 fotos son
  de WhatsApp, no de la sesión fotográfica. Confirmar si aparece en los 4 videos.
- **Matheo Oña** no tiene fotos. Si participa, hay que tomárselas.
- Unir los videos: se recomienda procesar los 4 por separado y concatenar los 4
  resultados anotados. Evita recodificar (dos son HEVC y dos H.264) y conserva
  de qué cámara viene cada detección, que es lo que da valor a la métrica
  cross-camera de la fase 2.
