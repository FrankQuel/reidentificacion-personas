# Identificación y Re-Identificación de personas en video

Sistema de videovigilancia que reconoce a cada persona en video grabado en la
**ESPE Sede Latacunga** por dos vías complementarias, eligiendo automáticamente
cuál aplicar en cada fotograma:

- **Identificación** — cuando el rostro es visible, se reconoce por la cara.
- **Re-identificación** — cuando no lo es (de espaldas, de perfil, cabeza gacha),
  se reconoce por rasgos soft-biométricos del torso: textura y color de la ropa.

Proyecto de la Unidad 3. Toda la especificación técnica, las decisiones de diseño
y los hallazgos medidos durante el desarrollo están en
[`Proyecto/CLAUDE.md`](Proyecto/CLAUDE.md).

---

## Pipeline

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
      ↓
 Consolidación temporal por votación de fotogramas
```

Ningún score supera el umbral → **desconocido**. La votación temporal es lo que
convierte un acierto por fotograma en un acierto por persona.

---

## Resultados medidos

**Fase 1 — identificación facial**, video 3 completo (5 min, 2 986 fotogramas
analizados, 3 333 detecciones, 70 pistas), contrastado pista a pista:

| | pistas | resultado |
|---|---|---|
| Personas del grupo | 15 | **15 con su nombre correcto**, 0 equivocadas |
| Gente ajena | 18 | **18 rechazadas**, 0 coladas |

SVM facial: accuracy 0,905 · macro-F1 0,86 · Rank-5 0,965. Accuracy por rostro
sobre video: 0,980 con 0 % de desconocidos colados.

**Fase 2 — re-identificación por torso**, video 4 (cámara nunca vista, galería de
los videos 1+2): 13 pistas nombradas, 12 correctas → **precisión 92,9 %**. La
ablación de descriptores descartó el color: HoG solo rinde mejor que HoG+HSV y no
deja entrar a gente ajena.

---

## Requisitos

**Python 3.10 – 3.12** (PyTorch no publica ruedas para 3.13/3.14).

```bash
python -m venv env
env\Scripts\activate          # Windows;  source env/bin/activate en Linux/Mac
pip install -r Proyecto/requirements.txt
python Proyecto/src/descargar_modelos.py
```

Dependencias principales: `ultralytics`, `opencv-python`, `scikit-image`,
`scikit-learn`, `lap` (requerido por ByteTrack).

---

## Datos: no están en el repositorio

Este repositorio contiene **solo el código**. El dataset (1 790 fotos de 15
personas), los videos de prueba y los modelos entrenados **no se publican**:
son datos biométricos de personas reales identificables.

Para ejecutar el sistema necesitas reponer localmente esta estructura, que el
`.gitignore` mantiene fuera del repositorio:

```
Proyecto Unidad 3/
├── Dataset/<Nombre Apellido>/*.jpg      fotos originales
├── Videos/{1.mov, 2.MOV, 3.mov, 4.mp4}  conjunto de prueba
└── Proyecto/
    ├── modelos/     yolov8n.pt · yunet.onnx · svm_*.pkl
    ├── datos/       recortes de rostros y torsos (generados)
    └── salidas/     videos anotados · csv · matrices (generados)
```

Las rutas se configuran en [`Proyecto/config.py`](Proyecto/config.py), que
concentra **todos** los parámetros del sistema — cada uno documentado con la
medición que justifica su valor.

---

## Cómo se ejecuta

Desde la carpeta `Proyecto/`. En Windows,
[`ejecutar_todo.ps1`](Proyecto/ejecutar_todo.ps1) envuelve los comandos más
frecuentes:

```powershell
.\ejecutar_todo.ps1 ver 3          # video 3 en ventana
.\ejecutar_todo.ps1 demo 4         # umbral de re-ID más permisivo
.\ejecutar_todo.ps1 guardar        # procesa y guarda los cuatro (~45 min)
.\ejecutar_todo.ps1 unir           # une los cuatro resultados
```

### Fase 1 — identificación

```bash
python src/evaluar_identificacion.py --video ../Videos/1.mov --paso 6
python src/ver_pista.py --video 1 --todas          # revisar pistas a mano
python src/entrenar_desde_video.py --entrenar 1 --probar 3
python src/ejecutar_video.py --video ../Videos/3.mov --paso 6
python src/verificar_traza.py --csv salidas/traza_v3.csv --video 3
```

> El `--paso` debe ser **el mismo** en todos los comandos: los identificadores de
> ByteTrack dependen de la secuencia de fotogramas analizada, y con otro muestreo
> las pistas dejan de ser comparables entre ejecuciones.

### Fase 2 — re-identificación

```bash
python src/preparar_torsos.py --video ../Videos/1.mov
python src/entrenar_reid.py --galeria 1 --consulta 3
python src/ejecutar_completo.py --video ../Videos/3.mov --paso 6
```

Para los videos de espaldas (2 y 4), donde no hay confirmación facial y la
matrícula automática no puede actuar, hay que etiquetar a mano:

```bash
python src/preparar_torsos.py --video ../Videos/2.MOV
python src/etiquetar_torsos.py --video 2        # genera hojas + plantilla csv
python src/aplicar_etiquetas_torso.py --video 2
python src/entrenar_reid.py --galeria 2 --consulta 4
```

---

## Estructura del código

```
Proyecto/
├── config.py                       TODOS los parámetros, con su medición
├── requirements.txt
├── ejecutar_todo.ps1               atajos de ejecución (Windows)
└── src/
    ├── imagen_io.py                lectura/escritura con rutas Unicode
    ├── detector.py                 YOLOv8n + YuNet
    ├── orientation.py              orientación · alineación · recortes
    ├── features.py                 HoG facial
    ├── dataset.py                  carga, aumento, pipeline SVM, métricas
    ├── tracker.py                  consolidación temporal
    │
    ├── preparar_rostros.py         Dataset/ → datos/rostros/
    ├── entrenar_desde_video.py     matrícula desde video, partición por cámara
    ├── evaluar_identificacion.py   extrae rostros de video y mide
    ├── ver_pista.py                hoja de contactos de una pista
    ├── verificar_traza.py          traza del video vs. etiquetas verificadas
    ├── diagnostico_rostro.py       por qué una persona no recibe nombre
    ├── ejecutar_video.py           FASE 1: inferencia y visualización
    │
    ├── torso.py                    FASE 2: recorte del torso
    ├── features_torso.py           FASE 2: LBP · HSV · HoG por franjas
    ├── tracker_reid.py             FASE 2: consolidación de votos de torso
    ├── preparar_torsos.py          FASE 2: matrícula automática vía rostro
    ├── etiquetar_torsos.py         FASE 2: hojas + plantilla de etiquetado
    ├── aplicar_etiquetas_torso.py  FASE 2: vuelca las etiquetas manuales
    ├── entrenar_reid.py            FASE 2: SVM + ablación
    └── ejecutar_completo.py        SISTEMA: rostro + torso
```

---

## Aviso sobre datos personales

Este sistema procesa datos biométricos, con fines exclusivamente académicos.

Ni las imágenes, ni los videos, ni los modelos entrenados —que codifican rasgos
biométricos— se publican en este repositorio. Además, en la documentación y en
los comentarios del código las personas del dataset aparecen como
`Persona 01`…`Persona 15`, no con su nombre real: las mediciones por individuo
siguen siendo legibles sin identificar a nadie.
