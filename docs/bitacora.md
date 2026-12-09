# Bitácora del proyecto · parte de Daniel (vídeo → posiciones del jugador)

> **Qué es este documento.** El registro de todo lo que se ha hecho en la parte de visión del proyecto: en cada
> etapa, **por qué** se hizo, **qué** se hizo, **qué evidencia** hay, **qué se logró y qué no**, y **qué se decidió**
> para seguir (y por qué). Sirve para la memoria, para la defensa y para que Alex y Pablo sepan de dónde sale cada
> cosa. Se actualiza en cada paso.
>
> **Todo lo usado, explicado con el temario del curso** (qué es, para qué sirve, cómo lo usamos, qué nos aportó y
> qué descartamos): [`memoria_final.md`](memoria_final.md).
>
> Las cifras detalladas y las tablas por clip están en [`memoria_evaluacion.md`](memoria_evaluacion.md),
> [`evaluacion_clips.md`](evaluacion_clips.md) y [`mejoras_diciembre.md`](mejoras_diciembre.md).
> Las gráficas de resultados se rehacen con `python tools/figuras_bitacora.py`.
> Por el acuerdo de uso de SoccerNet, aquí no hay ninguna imagen de sus vídeos: solo gráficas de nuestros números
> y fotogramas del clip de desarrollo (el mismo vídeo de ejemplo de Roboflow que hay en `docs/demo_roboflow/`).

**Leyenda:** ✅ logrado · ⚠️ logrado en parte · ❌ no logrado · 🔀 decisión · ⏳ en marcha

## Índice

1. [El sistema en una imagen](#1-el-sistema-en-una-imagen)
2. [El camino seguido](#2-el-camino-seguido)
3. [Etapas](#3-etapas)
   - [E1 · Detectar y seguir jugadores](#e1--detectar-y-seguir-jugadores)
   - [E2 · Pasar de píxeles a metros (homografía)](#e2--pasar-de-píxeles-a-metros-homografía)
   - [E3 · Seguir a UN jugador aunque cambie de número (re-identificación)](#e3--seguir-a-un-jugador-aunque-cambie-de-número-re-identificación)
   - [E4 · Separar los equipos y saber hacia dónde ataca cada uno](#e4--separar-los-equipos-y-saber-hacia-dónde-ataca-cada-uno)
   - [E5 · Todo junto: `main.py`](#e5--todo-junto-mainpy)
   - [E6 · ¿Funciona fuera del clip de desarrollo?](#e6--funciona-fuera-del-clip-de-desarrollo)
   - [E7 · Evaluación con la verdad de SoccerNet](#e7--evaluación-con-la-verdad-de-soccernet)
   - [E8 · Diagnóstico: ¿de dónde salen los 7,8 m de error?](#e8--diagnóstico-de-dónde-salen-los-78-m-de-error)
   - [E9 · Reentrenar el modelo de puntos del campo](#e9--reentrenar-el-modelo-de-puntos-del-campo)
   - [E10 · Seguidor prudente](#e10--seguidor-prudente)
   - [E11 · Test final y métrica oficial (GS-HOTA)](#e11--test-final-y-métrica-oficial-gs-hota)
   - [E12 · No todos los campos miden 105 × 68](#e12--no-todos-los-campos-miden-105--68)
   - [E13 · Integración con las partes de Alex y Pablo](#e13--integración-con-las-partes-de-alex-y-pablo)
   - [E14 · Cómo demostrar que funciona (la demo)](#e14--cómo-demostrar-que-funciona-la-demo)
   - [E15 · Re-identificación con OSNet y modelos fundacionales](#e15--re-identificación-con-osnet-y-modelos-fundacionales)
   - [E16 · Leer dorsales](#e16--leer-dorsales)
   - [E17 · Vídeos largos de televisión](#e17--vídeos-largos-de-televisión)
   - [E18 · Más estadios para el modelo de puntos](#e18--más-estadios-para-el-modelo-de-puntos)
   - [E19 · Equipos con sol y sombra](#e19--equipos-con-sol-y-sombra)
   - [E20 · Probar otros trackers (#16)](#e20--probar-otros-trackers-16)
   - [E21 · Unir los trozos de cada jugador (punto 3)](#e21--unir-los-trozos-de-cada-jugador-punto-3)
   - [E22 · Medición final (punto 4)](#e22--medición-final-punto-4)
   - [E23 · Validación cruzada por partidos de las últimas decisiones](#e23--validación-cruzada-por-partidos-de-las-últimas-decisiones)
   - [E24 · Primera prueba con un vídeo largo y umbral de cortes](#e24--primera-prueba-con-un-vídeo-largo-y-umbral-de-cortes)
   - [E25 · Ensayo de la demo y fallos que encontró](#e25--ensayo-de-la-demo-y-fallos-que-encontró)
   - [E26 · Vídeo largo de una sola cámara y recuperar al jugador (experimental, resultado negativo)](#e26--vídeo-largo-de-una-sola-cámara-y-recuperar-al-jugador-experimental-resultado-negativo)
4. [Metodología: cómo evitamos engañarnos](#4-metodología-cómo-evitamos-engañarnos)
5. [Registro de decisiones](#5-registro-de-decisiones)
6. [Lo que no hemos logrado (todavía)](#6-lo-que-no-hemos-logrado-todavía)
7. [Cómo reproducir cada evidencia](#7-cómo-reproducir-cada-evidencia)

---

## 1. El sistema en una imagen

```mermaid
flowchart LR
    V["🎥 Vídeo de TV"] --> F1
    subgraph DANI["Parte de Daniel: vídeo → posiciones"]
        F1["1 · video<br/>YOLO + ByteTrack<br/>+ homografía"] --> F2["2 · huellas<br/>ResNet / OSNet<br/>+ color del torso"]
        F2 --> F3["3 · equipos<br/>K-Means → KNN<br/>+ sentido de ataque"]
        F3 --> F4["4 · dorsales<br/>lector de dorsales<br/>(si hay modelo)"]
        F4 --> F5["5 · jugador<br/>re-identificación<br/>con galería, tau y dorsal"]
    end
    F5 -->|"posiciones.csv"| F6["6 · métricas y figuras<br/>(Alex)"]
    F6 -->|"metricas.json"| F7["7 · informe con LLM<br/>(Pablo)"]
    F7 --> I["📄 informe.md"]
```

Cada fase guarda su resultado en `outputs/<clip>/` y la siguiente lo lee. Así se puede repetir solo una parte
(`--desde jugador` para probar otro jugador sin volver a pasar YOLO, que es lo lento). El contrato entre las tres
partes son dos ficheros: `posiciones.csv` (de Daniel a Alex) y `metricas.json` (de Alex a Pablo), descritos en
[`formatos.md`](formatos.md).

![Imagen de la cámara y los mismos jugadores en el campo, en metros](figuras/pixel_a_metros.png)

*Lo que hace la parte de Daniel, en un fotograma del clip de desarrollo: de la imagen de la cámara (izquierda) a la
posición de cada jugador en el campo en metros (derecha).*

**Por qué el error en metros importa tanto.** El informe final se construye sobre la posición en metros. Si la
posición está mal, todo lo que viene después está mal, aunque cada pieza funcione:

```mermaid
flowchart LR
    M["Posición en metros<br/>(homografía)"] --> A["Distancia recorrida<br/>y velocidades"]
    M --> B["Mapa de calor,<br/>zonas, carril"]
    M --> C["Entradas en el área<br/>(16,5 m) y último tercio"]
    M --> D["Sentido de ataque<br/>(dónde está el portero)"]
    M --> E["Seguir al jugador:<br/>solo se aceptan candidatos<br/>a los que ha podido llegar<br/>corriendo (≤ 10 m/s)"]
    A --> I["Informe"]
    B --> I
    C --> I
    D --> C
    E --> A
    E --> B
```

Con 8 m de error, un jugador "entra en el área" sin pisarla, el mapa de calor se desplaza media zona y la
velocidad salta de un fotograma a otro. Y, como se vio en E15, si la posición salta varios metros el seguidor
descarta al propio jugador porque "no ha podido llegar corriendo hasta ahí": **un error en metros también hace
perder al jugador**.

## 2. El camino seguido

```mermaid
flowchart TB
    A["E1-E5 · Construir el sistema<br/>con un clip de desarrollo"] --> B{"¿Funciona fuera<br/>de ese clip?"}
    B -->|"E6: otro clip, a ojo"| C["Parece que sí"]
    C --> D["E7 · Medirlo de verdad:<br/>SoccerNet, con la posición real"]
    D --> E["❌ 7,8 m de error"]
    E --> F["E8 · Diagnóstico en 3 pruebas"]
    F --> G["E9 · Reentrenar el modelo de puntos<br/>✅ 1,14 m"]
    G --> H["E10 · Seguidor prudente<br/>✅ de 38 % a 4 % con otro jugador"]
    H --> I["E11 · Test final + métrica oficial<br/>⚠️ 1,4 m / 4,4 m otro estadio"]
    I --> J["E12-E13 · Medidas del campo<br/>e integración con Alex y Pablo"]
    J --> K["E14 · ¿Qué demo?<br/>vídeo largo → hace falta más"]
    K --> L["E15 · OSNet (profesor) ✅<br/>4 partidos: 44 % → 72-77 % entre compañeros<br/>seguidor: 39,7 % bien, 4,4 % otro"]
    K --> M["E16 · Dorsales ⏸️ aparcado"]
    K --> N["E17 · Vídeos largos ⏳"]
    K --> O["E18 · Más estadios ✅<br/>0,80 m validación<br/>2,22 m otro estadio"]
```

![Evolución del error de posición](figuras/camino_error.png)

*Error de posición de los jugadores con cada modelo de puntos del campo, en los mismos 49 clips. El reentrenamiento
(E9) lo baja de 8-11 m a ~1-1,5 m, pero en un estadio no visto se quedaba en 4,4 m; entrenar con más estadios (E18)
lo baja a 2,2 m allí y a 0,8-0,9 m en el resto.*

---

## 3. Etapas

### E1 · Detectar y seguir jugadores

**Por qué.** Antes de medir nada hay que saber dónde está cada persona en cada fotograma y darle un número que se
mantenga en el tiempo.

**Qué hicimos.**
- Detector **YOLOv8x de Roboflow ya ajustado a fútbol** (clases balón, portero, jugador, árbitro), a 1280 px porque
  los jugadores lejanos ocupan pocos píxeles.
- **ByteTrack** (librería `trackers`) para mantener el número de cada jugador entre fotogramas.

**Logrado.** ✅ 22-24 personas por fotograma en el clip de desarrollo (`2e57b9_0`, 30 s, Bundesliga).

**🔀 Decisión: usar modelos ya entrenados (transfer learning) en vez de entrenar desde cero.** Entrenar un detector
de fútbol necesita miles de imágenes etiquetadas y mucha GPU; Roboflow publica uno ya ajustado. Lo razonable es
partir de él y **reentrenar solo donde se mida que falla** (que es lo que acabó pasando con el modelo de puntos, E9).

### E2 · Pasar de píxeles a metros (homografía)

**Por qué.** Las métricas de Alex (distancia, velocidad, zonas) necesitan metros en el campo, no píxeles.

**Qué hicimos.** Un segundo modelo de Roboflow (YOLOv8x-pose) localiza 32 puntos fijos del campo (esquinas, áreas,
círculo…). Con 4 o más se calcula la **homografía**: la transformación que lleva la imagen al plano del campo.

```mermaid
flowchart LR
    A["Fotograma"] --> B["32 puntos del campo<br/>con su confianza"]
    B --> C{"¿confianza ≥ 0,5?"}
    C -->|"sí"| D["RANSAC<br/>(descarta los puntos<br/>que no encajan)"]
    C -->|"no"| X["se descarta el punto"]
    D --> E{"¿≥ 4 inliers y<br/>error ≤ 1,5 m?"}
    E -->|"sí"| F["✅ H válida"]
    E -->|"no"| G{"¿hay una H de hace<br/>≤ 1 s?"}
    G -->|"sí"| H["se reutiliza"]
    G -->|"no"| I["sin posición<br/>en este fotograma"]
    F --> J["pies de cada jugador → metros"]
    H --> J
```

**Evidencia.**

![Nuestro filtro frente a la demo de Roboflow](figuras/homografia_filtro_vs_demo.png)

*Mismo fotograma. Izquierda: nuestro sistema (confianza ≥ 0,5 + RANSAC), 0 de 23 jugadores fuera del campo.
Derecha: la demo de Roboflow (todos los puntos, sin RANSAC), con jugadores fuera.*

![Calidad de la homografía a lo largo del clip](figuras/homografia_calidad.png)

| | Demo de Roboflow | Nuestro |
|---|---|---|
| Error de reproyección en los puntos del campo | 9,9 m | **0,25 m** |

**Logrado.** ✅ Homografía válida el 100 % del clip de desarrollo.

**No logrado.** ⚠️ El 0,25 m es el error **sobre los puntos del campo**, no sobre los jugadores. Todavía no
teníamos una medida independiente de la posición de los jugadores: llegó en E7 y cambió la historia.

**🔀 Decisión: filtrar por confianza, RANSAC y reutilizar la última homografía buena durante 1 s como máximo.** La
demo usa todos los puntos, también los inventados; uno solo mal colocado deforma todo el campo.

### E3 · Seguir a UN jugador aunque cambie de número (re-identificación)

**Por qué.** El informe es de un jugador. Pero el tracker le cambia el número cuando se cruza con otro o sale y
vuelve a entrar en la imagen. Si nos fiamos solo del número, acabamos midiendo a otra persona.

**Qué hicimos.**
- **Huella de apariencia** de cada detección: ResNet-18 de ImageNet (512 valores) + histograma de color del torso
  (128).
- **Galería**: 5 huellas del jugador elegido, en posturas distintas.
- **Umbral τ = 0,80**, elegido como en la práctica de reconocimiento facial: el que minimiza la media de falsas
  aceptaciones (FAR) y falsos rechazos (FRR).
- **Reglas** para no equivocarse:
  - nadie corre a más de 10 m/s, así que solo se miran los candidatos que han podido llegar;
  - mientras su número siga ahí y nadie esté pegado a él, se confía en el tracker;
  - un número que estuvo en la imagen **a la vez** que él nunca puede ser él.

**Evidencia.** El cruce del 7 (delantero blanco) y el 21 (defensa azul) en el clip de desarrollo: el tracker les
intercambia los números en el fotograma 293 y el seguidor lo detecta y lo corrige.

![El cambio de número en el cruce](figuras/cambio_numero.png)

![Distancia a la galería a lo largo del clip](figuras/reid_distancia_tiempo.png)

![Umbral tau con FAR y FRR](figuras/reid_umbral.png)

| Huella (clip de desarrollo) | Error de identificación |
|---|---|
| Solo ResNet-18 | 21 % |
| ResNet-18 + color del torso | **1 %** |

**Logrado.** ✅ Jugador localizado el 98-99 % del clip de desarrollo y cruce corregido.

**No logrado.** ⚠️ Medido en un solo clip y con un rival (camiseta distinta). Con un **compañero** (misma camiseta)
la huella no sirve: se vio en E7 y se resolvió en E15.

**🔀 Decisión: añadir el color del torso.** La ResNet de ImageNet aprendió a reconocer objetos, no personas: dos
jugadores le parecen "un jugador". El color separa equipos y bajó el error del 21 al 1 %.

### E4 · Separar los equipos y saber hacia dónde ataca cada uno

**Por qué.** Las métricas tácticas (último tercio, área rival) necesitan saber hacia qué portería ataca el equipo
del jugador. Y el equipo ayuda a no confundir jugadores.

```mermaid
flowchart LR
    A["Huellas de todos<br/>los jugadores"] --> B["K-Means (2 grupos)<br/>PROPONE etiquetas<br/>con 20 recortes por equipo"]
    B --> C["KNN (k = 5)<br/>CLASIFICA todas<br/>las detecciones"]
    C --> D["suavizado por track<br/>(1 s)"]
    D --> E["porteros y árbitros:<br/>por clase del detector<br/>y equipo más cercano"]
    E --> F["sentido de ataque:<br/>dónde está el portero<br/>o el centro del equipo"]
    F --> G["nombre del equipo:<br/>color real de la camiseta"]
```

**Evidencia.**

![Comparación de clasificadores para separar equipos](figuras/equipos_comparacion.png)

*3 huellas × 4 clasificadores con 40 recortes etiquetados: el color de la camiseta es lo que más ayuda y KNN k = 5
con huella completa queda arriba.*

![PCA de las huellas](figuras/equipos_pca.png)

![Equipo asignado a los tracks 7 y 21](figuras/equipos_cambio_7_21.png)

**Problemas encontrados y resueltos.**

| Problema | Causa | Solución |
|---|---|---|
| K-Means etiquetaba mal 9 de 40 recortes | Muestreaba de cualquier fotograma, también los de cruces | Muestrear dentro del grupo mayoritario de cada track y de su mitad típica → **0 de 40** |
| Sentido de ataque al revés en un clip | Un "portero" visto solo 3 veces (otro jugador) decidía | Exigir **≥ 25 detecciones** para fiarse del portero |
| "Claro" llamaba claro al verde lima | El brillo V de HSV es max(R, G, B), no la claridad | Nombrar cada equipo por su **color real** |

**Logrado.** ✅ 99,9 % en el clip de desarrollo. ✅ 99,1-100 % en 10 partidos de SoccerNet y 99,0 % en los 39 del
test final: **es la parte que mejor generaliza**.

**🔀 Decisión: K-Means solo propone y KNN decide.** K-Means es no supervisado y se equivoca en los casos dudosos;
usar sus propuestas más seguras para entrenar un clasificador da un resultado estable y medible.

### E5 · Todo junto: `main.py`

**Por qué.** Un sistema que solo funciona en notebooks no se puede enseñar ni pasar a Alex y Pablo.

**Qué hicimos.** `main.py` encadena las fases, guarda cada resultado, deja empezar desde cualquier fase
(`--desde`), elegir al jugador con el ratón (`--clic`) y da mensajes claros en vez de trazas de Python.

**Logrado.** ✅ Clip de 30 s de principio a fin en ~4,5 min en la GPU del portátil (RTX 3050 Ti, 4 GB).

### E6 · ¿Funciona fuera del clip de desarrollo?

**Por qué.** *Pregunta de Daniel:* "¿no es muy osado decir que esto está bien montado con un solo clip?". Tenía razón:
todo se había ajustado mirando `2e57b9_0`, así que esos números están a nuestro favor.

**Qué hicimos.** Pasar otro clip (`08fd33_0`, otro partido) **sin tocar ningún parámetro**.

**Logrado.** ⚠️ Funcionó a ojo, pero enseñó dos cosas: los nombres de los equipos estaban mal (corregido en E4) y
la posición "baila" de fotograma en fotograma, con velocidades instantáneas imposibles (lo recoge Alex en E13).

**🔀 Decisión: no fiarnos de "a ojo" y buscar una verdad independiente.** Eso llevó a SoccerNet.

### E7 · Evaluación con la verdad de SoccerNet

**Por qué.** SoccerNet Game State Reconstruction (CVPR 2024) trae, para cada persona y fotograma, **su posición real
en metros**, su rol, su equipo y su dorsal. Es la única forma de saber cuánto nos equivocamos de verdad.

```mermaid
flowchart LR
    A["Clip de SoccerNet<br/>(750 imágenes)"] --> B["main.py<br/>sin tocar parámetros"]
    A --> V["Verdad: posición en metros,<br/>rol, equipo, dorsal"]
    B --> C["Emparejar nuestras cajas<br/>con las reales<br/>(IoU ≥ 0,5, húngaro)"]
    V --> C
    C --> D["Error de posición (m)"]
    C --> E["% de personas detectadas"]
    C --> F["Equipos y sentido de ataque"]
    C --> G["Seguimiento de cada jugador:<br/>¿suyo, de otro o nada?"]
```

**Cómo se reparten los clips, para no hacernos trampas:**

```mermaid
flowchart LR
    T["Split TRAIN de SoccerNet<br/>57 clips"] -->|"solo para reentrenar (E9)"| M["Modelos"]
    VA["Split VALIDATION<br/>58 clips"] -->|"E18: más estadios"| M
    TE["Split TEST<br/>49 clips"] --> V1["SNGS-116 a 125<br/>VALIDACIÓN:<br/>para decidir"]
    TE --> V2["Los otros 39<br/>TEST FINAL:<br/>se miran una vez, al final"]
```

**Evidencia.**

![Error por clip](figuras/error_por_clip.png)

**No logrado.** ❌ **7,8 m de error mediano** (solo un 1,6 % de los jugadores a menos de 1 m). Los equipos sí
generalizan (99,1-100 %), pero la posición no. El 0,25 m de E2 escondía el problema.

**🔀 Decisión: no tocar nada a ciegas; primero averiguar de dónde sale el error.**

### E8 · Diagnóstico: ¿de dónde salen los 7,8 m de error?

**Por qué.** El error podía venir del detector (pies mal puestos), de la homografía (cálculo), del modelo de puntos
del campo o de que la verdad usa otro sistema de coordenadas. Cada causa tiene un arreglo distinto.

```mermaid
flowchart TB
    A["7,8 m de error"] --> P1{"Prueba 1: con los<br/>32 puntos PERFECTOS<br/>sacados de la verdad"}
    P1 -->|"0,44 m"| R1["El cálculo de la homografía<br/>y los pies de YOLO están bien"]
    A --> P2{"Prueba 2: dejar que cada<br/>fotograma se corrija con<br/>una transformación afín"}
    P2 -->|"0,82 m"| R2["El error es una deformación<br/>coherente del campo entero,<br/>no ruido"]
    A --> P3{"Prueba 3: dibujar los puntos<br/>sobre la imagen"}
    P3 --> R3["Con la cámara cerrada,<br/>el modelo pone puntos donde<br/>'suelen estar', no donde están"]
    R1 --> C["🎯 Culpable: el MODELO DE PUNTOS<br/>del campo de Roboflow"]
    R2 --> C
    R3 --> C
```

![Diagnóstico de la homografía](figuras/diagnostico_homografia.png)

**Logrado.** ✅ Causa aislada con tres pruebas independientes. RANSAC no lo detectaba porque los puntos están mal
**de forma coherente** entre sí.

**🔀 Decisión: reentrenar el modelo de puntos con SoccerNet.** El resto de la cadena estaba bien (0,44 m de techo).

### E9 · Reentrenar el modelo de puntos del campo

**Por qué.** E8: el modelo de Roboflow se entrenó sobre todo con planos generales y falla con la cámara cerrada.

**Qué hicimos: etiquetas sin marcar nada a mano.**

```mermaid
flowchart LR
    A["SoccerNet train<br/>57 clips"] --> B["Para cada fotograma:<br/>pies de 20-60 jugadores<br/>en píxeles Y en metros"]
    B --> C["Homografía REAL<br/>del fotograma<br/>(error ~0 px)"]
    C --> D["Proyectar los 32 puntos<br/>de la plantilla del campo<br/>a la imagen"]
    D --> E["Dataset YOLO-pose<br/>3.365 imágenes train<br/>442 val (clips aparte)"]
    E --> F1["Fine-tuning con<br/>backbone CONGELADO"]
    E --> F2["Fine-tuning COMPLETO"]
    F1 --> G["evaluar_homografia.py<br/>error en metros en<br/>SNGS-116 a 125"]
    F2 --> G
```

Sin volteo horizontal (`fliplr = 0`): al voltear, el punto "esquina izquierda" pasaría a estar a la derecha con la
misma etiqueta. Sin mosaico (`mosaic = 0`): mezclar trozos de cuatro imágenes rompe la geometría del campo.

**Evidencia.**

![Error por clip con los tres modelos de puntos](figuras/homografia_modelos_por_clip.png)

| Modelo de puntos | pose mAP50 (val) | Error mediano | < 1 m | < 5 m | Entrenamiento |
|---|---|---|---|---|---|
| Roboflow | — | 7,80 m | 1,5 % | 28 % | — |
| **Congelado** | 0,967 | **1,14 m** | **44,6 %** | 88,5 % | 1,9 h, 3,1 GB |
| Completo | 0,995 | 1,26 m | 39,5 % | 89,4 % | 2,4 h, 2,9 GB (lote 2) |
| Puntos perfectos (techo) | — | 0,44 m | 71 % | — | — |

**Logrado.** ✅ El error baja **casi 7 veces** (7,80 → 1,14 m).

**🔀 Decisión: backbone congelado, aunque el completo tenga más mAP.** El mAP mide píxeles en las imágenes de
validación; lo que importa es el error en metros en clips no vistos, y ahí gana el congelado (7 de 10 clips). Con
3.365 imágenes, reentrenar los ~70 millones de parámetros se ajusta demasiado: es lo que predice el Tema 5.

**🔀 Decisión: mínimo 4 inliers (no 6).** Con 6 las posiciones son algo mejores (96,5 % a menos de 5 m) pero solo hay
homografía en el 59 % de los fotogramas. Preferimos tener posición casi siempre; el seguidor prudente evita dar la de
otro.

### E10 · Seguidor prudente

**Por qué.** Con la homografía arreglada, el seguidor daba la posición **de otro jugador el 37,6 % del tiempo**. Con
la cámara cerrada el tracker pierde a cada jugador muchas veces (hasta 10 números en 30 s), y al buscarlo de nuevo la
huella no distingue a un compañero de la misma camiseta (distancia a la galería: compañero 0,57; él mismo 0,58-0,63).

**Qué hicimos.** Dos reglas nuevas:
- **`margen_cambio`**: en un cruce solo se cambia de número si el otro es *claramente* más parecido;
- **`max_hueco_s`**: si lleva perdido más de 0,5 s, no se intenta recuperar.

```mermaid
flowchart TB
    A["Fotograma nuevo"] --> B{"¿Su número<br/>sigue en la imagen?"}
    B -->|"sí"| C{"¿Alguien a<br/>menos de 2 m?"}
    C -->|"no"| D["✅ seguir con su número"]
    C -->|"sí"| E{"¿El otro es CLARAMENTE<br/>más parecido?<br/>(margen)"}
    E -->|"no"| D
    E -->|"sí"| F["cambiar al otro número"]
    B -->|"no"| G{"¿Un candidato con<br/>SU DORSAL? (E16)"}
    G -->|"sí"| H["✅ recuperarlo<br/>aunque haya pasado tiempo"]
    G -->|"no"| I{"¿Perdido más<br/>de 0,5 s?"}
    I -->|"sí"| J["⛔ sin dato<br/>(mejor que el de otro)"]
    I -->|"no"| K{"¿El más parecido<br/>está bajo tau?"}
    K -->|"sí"| L["recuperarlo"]
    K -->|"no"| J
```

**Evidencia.**

![Seguir a un jugador: tres modos](figuras/seguidor_modos.png)

![Seguimiento por clip](figuras/seguimiento_por_clip.png)

**Logrado.** ✅ Posición de otro jugador del **37,6 % al 4,3 %**; precisión (cuando da posición, ¿es la suya?) del
51 % al **89 %**. El cruce del clip de desarrollo se sigue corrigiendo.

**No logrado.** ❌ Cobertura del 36 %: el resto del tiempo no sabemos dónde está. La raíz (huellas que no separan
compañeros) se ataca en E15 y E16.

**🔀 Decisión (con la ResNet): preferir no dar dato a dar el de otro.** Para unas métricas de un jugador, un hueco se nota y se
puede avisar; mezclar a dos jugadores falsea la distancia, las zonas y los sprints sin que nadie lo sepa.

### E11 · Test final y métrica oficial (GS-HOTA)

**Por qué.** Los clips 116-125 se usaron para decidir (E9, E10): sus números están a nuestro favor. Hacía falta
medir una vez, sin tocar nada, en clips no vistos, y con la métrica oficial del reto para compararnos con otros.

**Evidencia.**

![Test final por clip](figuras/test_final_por_clip.png)

| Test final (39 clips) | Estadios parecidos (25) | Otro estadio (14) |
|---|---|---|
| Error mediano de posición | **1,36 m** | 4,44 m |
| Equipos | 98,9 % | 99,3 % |
| Sentido de ataque | 20 de 25 | 8 de 14 |

![GS-HOTA](figuras/gs_hota.png)

| GS-HOTA (evaluador oficial `sn-trackeval`) | Oficial | Sin dorsal |
|---|---|---|
| Nuestro, puntos de Roboflow (validación) | 3,4 | 7,6 |
| Nuestro, reentrenado (validación) | 14,2 | 38,1 |
| **Nuestro, reentrenado (test final)** | **11,1** | **21,4** |
| Sistema base de SoccerNet | 22,3 | — |

**Logrado.**
- ✅ En estadios parecidos se repite lo de validación (1,36 frente a 1,14 m): no estábamos sobreajustados.
- ✅ El reentrenamiento multiplica la métrica oficial por 4-5.
- ✅ Sin leer dorsales, quedamos en el orden del sistema base publicado.

**No logrado.**
- ❌ En un estadio con pista de atletismo y cámara más baja, el error se triplica: el modelo de puntos no generaliza
  a todo (se ataca en E18).
- ❌ Sin dorsales, la métrica oficial se queda en la mitad del sistema base (se ataca en E16).

**🔀 Decisión: decirlo tal cual.** No es un sistema comercial, pero tampoco es malo: es un problema de investigación
abierto y sabemos qué falla, cuánto y por qué. Ver [`memoria_evaluacion.md`, sección 3](memoria_evaluacion.md).

### E12 · No todos los campos miden 105 × 68

**Por qué.** *Pregunta de Daniel:* "¿tenemos en cuenta que cada campo puede medir distinto?". No: la plantilla suponía
105 × 68 m. Las Reglas de Juego permiten otras medidas y **las áreas miden siempre lo mismo**, así que con la medida
equivocada los puntos de las áreas y los de las bandas no encajan y la homografía se deforma.

**Qué hicimos.** `main.py --campo LARGOxANCHO`: la plantilla mueve bandas y líneas de fondo y deja las áreas fijas.
Las medidas se comprueban contra las Reglas de Juego y se guardan en `campo.json` para el resto de fases.

![Error con la plantilla equivocada](figuras/medidas_campo.png)

**Logrado.** ✅ Con la medida correcta, un campo de 100 × 64 sale exacto (`tests/test_medidas_campo.py`). Las
métricas y figuras de Alex usan las mismas medidas.

**No logrado.** ⚠️ Hay que saber la medida del estadio; estimarla sola es trabajo futuro. Y la verdad de SoccerNet
también está en 105 × 68, así que nuestra evaluación no puede detectar este error.

### E13 · Integración con las partes de Alex y Pablo

| Qué | Problema | Qué se hizo | Estado |
|---|---|---|---|
| Medidas del campo | Las métricas y figuras de Alex suponían 105 × 68 escrito a mano | Leen `campo.json` (si no existe, 105 × 68) | ✅ |
| Ventana de suavizado | Con 11 fotogramas la velocidad máxima tocaba el tope de 36 km/h (ruido) | Medido con 3 ventanas; Alex cambió a 25 (1 s) | ✅ |
| Informe de Pablo | `SyntaxError` al llegar a la fase 7 (una línea suelta antes de `from __future__`) | Corregido + prueba que importa todos los módulos | ✅ |
| Jugador casi invisible | Las métricas lanzaban un error de Python | Mensaje claro en `main.py` | ✅ |

![Velocidad máxima según la ventana de suavizado](figuras/suavizado.png)

![Trayectoria final del jugador](figuras/trayectoria_final.png)

**Logrado.** ✅ El sistema va de vídeo a informe: vídeo → posiciones → métricas y 6 figuras → informe con LLM (si
Ollama está abierto; si no, guarda el texto que se le mandaría en `prompt.txt`).

### E14 · Cómo demostrar que funciona (la demo)

**Propuesta de Daniel:** subir un vídeo de ~15 min y sacar el informe del jugador elegido.

**Por qué no funcionaría todavía:**

```mermaid
flowchart LR
    A["Vídeo de TV<br/>de 15 min"] --> B["Cortes de cámara,<br/>repeticiones,<br/>primeros planos"]
    A --> C["El jugador sale<br/>y entra de la imagen<br/>cientos de veces"]
    A --> D["~2 h 15 min de proceso<br/>~1,3 GB de huellas"]
    B --> X["❌ el tracker mezcla<br/>personas entre planos"]
    C --> Y["❌ el seguidor prudente<br/>lo da por perdido<br/>en el primer minuto"]
    D --> Z["⚠️ no se puede<br/>en directo"]
```

**🔀 Decisión: demo en tres partes, y mejorar justo lo que impide la parte larga.**

```mermaid
flowchart LR
    D1["1 · En directo (2 min)<br/>clip de 30 s procesado hasta equipos<br/>→ clic en un jugador<br/>→ métricas, figuras e informe"] --> D2["2 · Vídeo largo<br/>procesado la noche antes<br/>→ informe + % del tiempo seguido"]
    D2 --> D3["3 · Evidencias<br/>tablas de SoccerNet:<br/>qué funciona y qué no"]
    D2 -.->|"necesita"| M1["E15 re-ID mejor"]
    D2 -.->|"necesita"| M2["E16 dorsales"]
    D2 -.->|"necesita"| M3["E17 cortes de cámara"]
```

### E15 · Re-identificación con OSNet y modelos fundacionales

**Por qué.** *Propuesta del profesor:* probar modelos de re-identificación (OSNet) y modelos fundacionales. Encaja
con el problema de fondo de E10: la ResNet de ImageNet no distingue a dos compañeros.

**Qué hicimos.** Cinco extractores intercambiables (`src/reid_modelos.py`, `main.py --reid`), cada uno con y sin el
color del torso:

| Modelo | Qué es |
|---|---|
| ResNet-18 | ImageNet: reconoce objetos (lo que teníamos) |
| OSNet peatones | Red diseñada para re-identificar personas (Zhou et al., ICCV 2019), entrenada con MSMT17 |
| OSNet deportes | La misma red ajustada con SportsMOT |
| OSNet fútbol | La misma red ajustada con recortes de SoccerNet |
| DINOv2 | Modelo fundacional general de Meta (2023), aprendido sin etiquetas; no es de re-ID |

```mermaid
flowchart LR
    A["SNGS-116 a 125<br/>cajas REALES"] --> B["Huella de cada caja<br/>con los 5 modelos<br/>± color"]
    B --> C["Para cada jugador y momento t:<br/>galería = 5 huellas suyas<br/>de 2-10 s antes"]
    C --> D{"¿La más cercana<br/>es la suya o la de<br/>un compañero?"}
    D --> E["Prueba 1: rank-1<br/>entre compañeros"]
    B --> F["Prueba 2: el seguidor<br/>entero con cada modelo ⏳"]
```

**Evidencia (prueba 1).**

![Reconocer a un jugador entre sus compañeros](figuras/reid_prueba1.png)

| Variante | Rank-1 entre compañeros | AUC frente a compañero |
|---|---|---|
| **OSNet fútbol** | **87,5 %** | **0,842** |
| OSNet deportes | 75,5 % | 0,708 |
| OSNet peatones + color | 53,7 % | 0,543 |
| DINOv2 + color | 51,7 % | 0,523 |
| ResNet-18 + color (antes) | 48,9 % | 0,507 |
| Azar | 11,7 % | 0,5 |

**Logrado.**
- ✅ Reconocer al jugador entre sus compañeros pasa del **48,9 % al 87,5 %**.
- ✅ La AUC frente a un compañero pasa de 0,51 (azar) a 0,84.

**Lo que enseña:**
- **Importa con qué datos se entrenó**, no solo que la red sea de re-ID: peatones 53,7 %, deportes 75,5 %, fútbol
  87,5 %.
- **Un modelo fundacional general no basta** (DINOv2: 51,7 %): sabe qué objeto es, no qué persona concreta es si
  todos visten igual.
- **El color del torso ayuda a las redes genéricas y estorba a las de deportes**: es igual para todo el equipo.

**No logrado / dudas.**
- ⚠️ No sabemos si alguno de nuestros clips de evaluación estaba en el entrenamiento de "OSNet fútbol"; si fuera
  así, su 87,5 % sería optimista. "OSNet deportes" (75,5 %) es la opción segura y también es una gran mejora.
- ⏳ Falta la prueba 2: el seguidor entero.

**🔀 Decisión: cada modelo en su mejor variante** (`COLOR_EN_REID`): OSNet de deportes y de fútbol sin color, los
demás con color. Para separar equipos se sigue usando el color, que ahí es justo lo que importa.

**Prueba 1 repetida con 4 partidos** (conjunto de decidir, sección 4.7; `comparar_reid.py --conjunto decidir`):

| Variante | Partido 7 solo | **4 partidos de decidir** |
|---|---|---|
| OSNet fútbol | 87,5 % | **76,9 %** |
| OSNet deportes | 75,5 % | **72,0 %** |
| OSNet fútbol + color | 84,0 % | 72,1 % |
| OSNet peatones + color | 53,7 % | 45,8 % |
| DINOv2 + color | 51,7 % | 46,9 % |
| ResNet-18 + color (lo de antes) | 48,9 % | 44,1 % |
| Azar | 11,7 % | 10,8 % |

- ✅ **El orden se mantiene**: las OSNet de deportes casi duplican a la ResNet, y DINOv2 y OSNet de peatones no
  sirven. A las OSNet de deportes el color les sigue estorbando.
- ⚠️ **Todas las cifras bajan** al pasar de 1 a 4 partidos (OSNet fútbol 87,5 → 76,9 %): el partido 7 era más
  fácil o nos habíamos ajustado a él. Las cifras de 4 partidos son las que valen.
- ⚠️ **La ventaja de OSNet fútbol sobre OSNet deportes baja de 12 a 5 puntos.** Como no sabemos con qué partidos se
  entrenó OSNet fútbol, lo sólido es "una OSNet de deportes", y entre las dos la diferencia es pequeña.

**Prueba 2 (seguidor entero).** Con nuestras propias cajas y tracks, y el tau de cada variante sacado de la
prueba 1 (`python tools/comparar_reid.py --seguimiento`):

![Seguidor entero con cada huella](figuras/reid_prueba2.png)

| Variante · modo | Bien | De otro jugador | Precisión | Equipos |
|---|---|---|---|---|
| Solo el número del tracker | 35,9 % | 2,1 % | 94 % | — |
| ResNet + color · normal (lo de antes) | 31,5 % | 25,5 % | 55 % | 99,6 % |
| ResNet + color · prudente | 28,6 % | 1,7 % | 94 % | 99,6 % |
| OSNet deportes · normal | 30,5 % | 6,0 % | 84 % | 99,6 % |
| **OSNet fútbol · normal** | **42,4 %** | **4,5 %** | **90 %** | 99,6 % |
| OSNet fútbol · prudente | 29,8 % | 0,7 % | 98 % | 99,6 % |

**Lo que enseña la prueba 2:**
- ✅ **OSNet fútbol en modo normal es la configuración que más tiempo sigue bien al jugador** (42,4 %, más que el
  tracker solo), con solo un 4,5 % de otro jugador. Con la ResNet, el modo normal daba un 25,5 % de otro jugador.
- ✅ Con una huella que sí distingue compañeros, el modo normal ya es tan preciso como el prudente de antes (90 %
  frente a 89 %) y sigue al jugador más tiempo. La prudencia de E10 era un parche para una huella mala.
- ✅ Los equipos no cambian con ningún modelo (99,6-99,7 %): se pueden usar las huellas de OSNet para todo.
- ❌ **En modo prudente, todos los modelos siguen al jugador menos tiempo que el tracker solo.** El seguidor suelta
  su propio número cuando la huella de un fotograma (postura rara, imagen borrosa) se aleja de la galería más que
  tau, aunque no haya nadie cerca. El tracker solo no lo suelta y en ese caso casi no se equivoca (2,1 %).
- ⚠️ **El tau de la prueba 1 no es el tau para seguir.** La prueba 1 lo calibra para reconocer a un jugador entre
  sus compañeros, y sale más estricto: 0,593 para ResNet + color, frente al 0,80 que usábamos. Por eso los números
  de ResNet de esta tabla no coinciden con los de E10.

**🔀 Decisión: ajustar el seguidor para OSNet fútbol con el seguidor entero, no con la prueba 1.** En los clips de
validación (`tools/ajustar_seguidor.py`) se prueban, con la verdad de SoccerNet:
- tau: el de la prueba 1 × 0,9 / 1 / 1,15 / 1,3;
- tiempo máximo perdido: 0,5 s / 2 s / sin límite;
- una opción nueva, **confiar en el tracker**: no soltar su número si nadie está cerca, aunque la huella de ese
  fotograma pase de tau (`seguir_jugador(confiar_tracker=True)`).

Se elige la configuración con más tiempo bien y menos de un 5 % de otro jugador (criterio fijado antes de ver los
resultados, para no elegir a la carta).

**Prueba 2 repetida con 4 partidos** (`comparar_reid.py --conjunto decidir --seguimiento`, 68 clips, color `hs`,
tau de la prueba 1 con 4 partidos; media de clips):

| Variante · modo | Bien | De otro jugador | Precisión |
|---|---|---|---|
| Solo el número del tracker | 35,5 % | 3,8 % | 90 % |
| ResNet + color · normal | 34,1 % | 28,2 % | 55 % |
| OSNet deportes · normal | **41,0 %** | 10,0 % | 80 % |
| OSNet fútbol · normal | 39,7 % | 8,7 % | 82 % |
| OSNet deportes · prudente | 31,7 % | **1,3 %** | **96 %** |
| OSNet fútbol · prudente | 30,4 % | 1,5 % | 95 % |
| ResNet + color · prudente | 31,9 % | 4,0 % | 89 % |

- ✅ Las OSNet siguen siendo mucho mejores que la ResNet: en modo normal, un 9-10 % de otro jugador frente a un 28 %.
- ❌ **El modo normal ya no cumple el criterio con 4 partidos**: da la posición de otro jugador un 9-10 % del tiempo
  (con el partido 7 solo era un 4,5 %). La decisión D18c, tomada con un partido, no se sostiene.
- ⚠️ **El modo prudente se equivoca menos que el tracker solo (1,3 % frente a 3,8 %) pero sigue menos tiempo**
  (31,7 % frente a 35,5 %). Entre los dos extremos tiene que haber un punto mejor: es lo que busca el ajuste.
- ⚠️ **OSNet deportes y OSNet fútbol quedan prácticamente empatadas.** Como no sabemos si OSNet fútbol vio estos
  partidos al entrenarse, a igualdad se preferirá OSNet deportes.
- Equipos: 97,2 % de media en los 4 partidos con el color nuevo.

**Ajuste del seguidor con 4 partidos** (`ajustar_seguidor.py --conjunto decidir --etiqueta decidir --modelo
osnet_sportsmot osnet_soccernet`; 24 combinaciones × 68 clips, repartidos entre 10 núcleos, ~45 min por modelo;
porcentajes sobre todos los fotogramas juntos):

| Configuración | Bien | De otro | Precisión |
|---|---|---|---|
| **OSNet deportes: tau 0,719, recupera hasta 0,5 s, confía en el tracker** | **39,7 %** | **4,4 %** | **90,0 %** |
| OSNet fútbol: tau 0,621, recupera hasta 0,5 s, confía en el tracker | 39,4 % | 4,6 % | 89,5 % |
| OSNet deportes: tau 0,625, 0,5 s, confía (la más segura de las buenas) | 39,1 % | 3,4 % | 92,0 % |
| OSNet deportes: tau 0,562, sin límite, sin confiar | 35,6 % | 4,9 % | 88,0 % |
| Solo el número del tracker | 36,1 % | 3,8 % | 90,5 % |

**Lo que enseña:**
- ✅ **Con 4 partidos gana otra combinación**: recuperar al jugador solo si lleva perdido menos de 0,5 s y **confiar
  en el tracker** cuando nadie está cerca. Con el partido 7 solo había ganado "sin límite y sin confiar" (D18c),
  que con 4 partidos se equivoca de jugador un 9-10 % del tiempo.
- ⚠️ **La mejora sobre el tracker solo es modesta**: +3,6 puntos de tiempo bien (39,7 % frente a 36,1 %) con la misma
  precisión (90 %). El tracker ya acierta bastante cuando ve al jugador; la re-identificación aporta sobre todo
  en cruces y oclusiones cortas. Seguir al jugador mucho más tiempo necesita otra cosa: un tracker que no lo pierda
  tanto (#16) o unir trozos de trayectoria con reglas (asociación global).
- ⚠️ OSNet deportes y OSNet fútbol empatan (0,3 puntos): por el criterio fijado, OSNet deportes, que además no corre
  el riesgo de haber visto estos partidos al entrenarse.
- ⚠️ La configuración elegida está cerca del límite del 5 %. Si se quisiera más margen, la de tau 0,625 da 39,1 % con
  solo un 3,4 % de otro jugador. Se respeta el criterio fijado y se anota la alternativa.

**🔀 Decisión (D25): OSNet deportes sin color, tau 0,719, recuperar hasta 0,5 s, confiar en el tracker.** Pasa a ser
lo de por defecto en `main.py` (`--reid osnet_sportsmot`; reglas en `SEGUIDOR` y `TAU_CONOCIDOS` de
`src/reid_modelos.py`). Sustituye a D18c. Se medirá una sola vez en el test independiente (partidos 8 y 11).

**Ajuste anterior, solo con el partido 7** (se conserva como registro de por qué no basta un partido):

Resultado (`python tools/ajustar_seguidor.py`, 24 combinaciones, 10 clips del partido 7):

![Ajuste del seguidor](figuras/ajuste_seguidor.png)

| tau | Tiempo máximo perdido | Confiar en el tracker | Bien | De otro | Precisión |
|---|---|---|---|---|---|
| **0,558** | **sin límite** | **no** | **41,2 %** | **4,7 %** | **89,8 %** |
| 0,558 | 2 s | sí | 38,2 % | 4,7 % | 89,1 % |
| 0,502 | 2 s | sí | 36,7 % | 2,3 % | 94,1 % |
| 0,725 | 0,5 s | no | 33,5 % | 1,6 % | 95,4 % |
| 0,558 | sin límite | sí | 48,7 % | 15,4 % | 76,0 % |
| Solo el número del tracker | | | 32,9 % | ~2 % | ~94 % |

(Aquí los porcentajes se calculan sobre todos los fotogramas juntos; en la prueba 2 eran la media de los clips. Por
eso el tracker solo sale 32,9 % y no 35,9 %.)

**Lo que enseña el ajuste:**
- ✅ **Con OSNet fútbol ya no hace falta el límite de tiempo perdido**: recuperar al jugador sin límite da el máximo
  de tiempo bien (41,2 %) con menos de un 5 % de otro jugador. Con la ResNet, sin límite, el error se disparaba
  (E10): la huella nueva sí permite recuperarlo.
- ❌ **"Confiar en el tracker" no ayuda cuando no hay límite**: sube el tiempo bien (48,7 %), pero también el de otro
  jugador (15,4 %). El tracker a veces cambia de persona sin que nadie esté "pegado" (oclusiones), y confiar a ciegas
  arrastra ese error. Con un límite de 2 s sí ayuda (36,7 % bien y solo 2,3 % de otro), así que se deja como opción.
- ⚠️ **Hay un intercambio claro entre tiempo seguido y errores**: cada punto más de tiempo bien cuesta errores. Si
  se quisiera casi ningún error, la opción sería tau 0,725 y 0,5 s (33,5 % / 1,6 %), parecida al tracker solo.

**🔀 Decisión: OSNet fútbol sin color, tau 0,558, sin límite de tiempo perdido y sin confiar en el tracker.** Pasa a
ser lo que usa `main.py` por defecto (`--reid osnet_soccernet`, reglas en `SEGUIDOR` de `src/reid_modelos.py`). Con
las huellas de ResNet se mantienen las reglas prudentes de E10.

**Test final** (los 39 clips no usados para decidir, una sola vez;
`python tools/evaluar_soccernet.py --saltar 10 --reid osnet_soccernet`). Las posiciones y el tracker son exactamente
los mismos que en el test de E11: solo cambian las huellas, los equipos y las reglas del seguidor.

![Seguir a un jugador en el test final](figuras/test_final_reid.png)

| Test final (media de clips) | Estadios parecidos (25) | Otro estadio (14) | Los 39 |
|---|---|---|---|
| Solo el tracker: bien / de otro | 30,2 % / 2,9 % | 43,3 % / 5,3 % | 34,9 % / 3,7 % |
| ResNet + color, prudente (antes): bien | 29,8 % | 45,2 % | 35,3 % (6,0 % de otro) |
| **OSNet fútbol, ajustado: bien / de otro** | **38,8 % / 4,9 %** | 36,6 % / 2,2 % | **38,0 % / 3,9 %** |
| Clips en que OSNet sigue mejor que el tracker | 20 de 25 | 4 de 14 | 24 de 39 |
| Equipos (con huellas de OSNet + color) | 98,9 % | 99,4 % | 99,1 % |

**Lo que dice el test final:**
- ✅ **En estadios parecidos a los de entrenamiento se confirma la mejora**: +9 puntos de tiempo bien frente al
  tracker y frente a lo de antes (38,8 % frente a ~30 %), con un 4,9 % de otro jugador. Es la misma ganancia que en
  validación: no la elegimos a la carta.
- ❌ **En el otro estadio (el de la pista de atletismo) sigue peor que el tracker solo** (36,6 % frente a 43,3 %),
  aunque se equivoca menos de jugador (2,2 % frente a 5,3 %). Es también el estadio donde la posición falla (~4,4 m,
  E11), y la ventaja de OSNet sobre el tracker baja cuanto peor es la posición (correlación −0,48). La primera
  hipótesis fue que el seguidor descartaba al propio jugador porque su posición saltaba. **E18 la descartó**: con la
  posición a la mitad de error, la diferencia con el tracker sigue igual. La causa sigue abierta.
- ✅ **En total, OSNet es la mejor opción** (38,0 % bien, 3,9 % de otro frente a 35,3 % y 6,0 % de antes), y los
  equipos no se resienten.
- ⚠️ La mejora global es más modesta que en validación porque un tercio de los clips es de ese estadio. **Arreglar la
  posición en estadios nuevos (E18) también ayudará a seguir al jugador.**

### E16 · Leer dorsales

**Por qué.** El dorsal es la única señal que distingue con seguridad a dos compañeros y la que permite recuperar al
jugador después de un corte de cámara. Además, la métrica oficial lo pide (11,1 → 21,4 sin exigirlo).

```mermaid
flowchart LR
    A["Caja del jugador"] --> B["Recorte del torso<br/>64 × 96"]
    B --> C["ResNet-18<br/>2 salidas"]
    C --> D1["Decenas:<br/>0-9 o 'ninguna'"]
    C --> D2["Unidades:<br/>0-9"]
    D1 --> E["P(23) = P(2) · P(3)"]
    D2 --> E
    E --> F{"¿Legible?<br/>prob ≥ 0,6"}
    F -->|"sí"| G["vota"]
    F -->|"no"| H["no vota"]
    G --> I{"Track: ≥ 3 votos<br/>y ganador ≥ 60 %"}
    I -->|"sí"| J["✅ dorsal del track"]
    I -->|"no"| K["sin dorsal"]
```

**Decisiones de diseño:**
- **🔀 Dos cifras en vez de 99 clases.** Comparte lo aprendido entre números (el 7 del 17 y el del 27) y puede leer
  números que casi no salen en el entrenamiento.
- **🔀 Votar por track y no decidir por fotograma.** SoccerNet pone el dorsal a todo el track, también cuando no se
  ve: las etiquetas tienen ruido. Solo votan los fotogramas en que la red está segura.
- **🔀 Sin volteo al entrenar**: un 21 volteado no es un 21.
- **🔀 En el seguidor**: un track con otro dorsal nunca se acepta; uno con su dorsal se acepta aunque haya pasado
  mucho tiempo (diagrama de E10). Probado con una escena sintética (`tests/test_seguidor_dorsal.py`):
  - sin dorsal, en modo prudente, no lo recupera;
  - sin dorsal, en modo normal, coge al compañero;
  - con dorsal vuelve a él y nunca coge al compañero.

**Estado.** ⏸️ **Aparcado (decisión D23).** Código y pruebas listos (`recortes_dorsales.py` → `entrenar_dorsales.py`
→ `evaluar_dorsales.py`), sin entrenar ni evaluar. Motivos:
- En muchos planos el dorsal no se ve: en el clip de desarrollo un jugador lejano ocupa ~23 × 58 px (el número tendría
  4-5 px); en SoccerNet, ~50 × 135 px, y solo cuando está de espaldas, nítido y sin tapar.
- Nuestros trozos de trayectoria son cortos (~8 cambios de número por jugador en 30 s, ~4 s cada uno): pocas
  oportunidades de verlo. El reto oficial de SoccerNet usa trozos de cientos de fotogramas.
- Con 16 días hasta la presentación, se prioriza lo que no depende de ver el número: mejorar el tracker (#16) y unir
  trozos con reglas seguras (asociación global).
- Si sobra tiempo se prueba con un criterio fijado de antemano: se queda solo si lee mal menos de un 5 % de los trozos
  que lee y mejora el seguimiento sin aumentar las posiciones de otro jugador, medido en los 4 partidos de decidir.

### E17 · Vídeos largos de televisión

**Por qué.** E14: un partido de televisión tiene cortes, repeticiones y primeros planos.

```mermaid
flowchart TB
    A["Fotograma"] --> B["Histograma de color<br/>vs el anterior"]
    B --> C{"¿Distancia > 0,35?"}
    C -->|"no"| D["mismo plano"]
    C -->|"sí"| E["✂️ CORTE"]
    E --> F["reiniciar tracker<br/>(números nuevos, sin repetir)"]
    E --> G["olvidar la homografía<br/>anterior"]
    D --> H["Al final: clasificar cada plano"]
    F --> H
    G --> H
    H --> I{"¿homografía válida ≥ 50 %<br/>y jugadores pequeños<br/>(≤ 25 % del alto)?"}
    I -->|"sí"| J["cámara principal:<br/>posiciones válidas"]
    I -->|"no"| K["primer plano / público:<br/>posiciones descartadas"]
```

**Evidencia.** En plano continuo la distancia entre fotogramas no pasa de 0,13 (clips `2e57b9_0` y `08fd33_0`, 0
cortes falsos); un corte entre dos planos generales da ~0,8. En el clip de desarrollo todo sale igual que antes
(1 plano, cruce corregido, 98,1 %).

**Otras mejoras:** huellas en media precisión (la mitad de memoria), tiempo restante durante el proceso.
Para vídeos largos, `main.py --rapido`: la GPU trabaja en media precisión (float16) y el vídeo se decodifica en otro
hilo mientras la GPU calcula. No es lo de por defecto porque puede cambiar mínimamente los resultados y la medición
final (E22) se hizo sin él.

**No logrado.** ⚠️ Las repeticiones con la misma cámara principal (a cámara lenta) y los fundidos suaves no se
detectan. ⏳ Falta probarlo con un vídeo largo real.

### E18 · Más estadios para el modelo de puntos

**Por qué.** E11: en un estadio no visto (pista de atletismo, cámara más baja) el error se triplicaba (4,4 m), y en
E15 se vio que eso también hunde el seguimiento. El modelo de puntos solo había visto 50 clips. No habíamos usado el
split *validation* de SoccerNet: 58 clips más, de otros partidos.

**Qué hicimos.**
- `tools/descargar_soccernet.py --split valid` (~11 GB).
- `tools/etiquetas_puntos_soccernet.py --split train valid`: las mismas etiquetas automáticas de E9, ahora con
  115 clips. Empieza de cero para que ningún clip acabe a la vez en entrenamiento y validación.
- `tools/entrenar_puntos.py --congelar --nombre congelado_v2`: misma receta que el modelo elegido en E9 (backbone
  congelado, 30 épocas, sin volteo ni mosaico). El modelo anterior se conserva para comparar.
- **Nunca se entrena con el split test.**

**Entrenamiento.** 3,8 h en la GPU del portátil; pose mAP50 0,995 en sus clips de validación (en E9 ya vimos que el
mAP no basta para decidir: se decide con el error en metros).

**Evidencia** (`python tools/evaluar_homografia.py --modelos models/puntos_congelado.pt models/puntos_congelado_v2.pt
--min_inliers 4`, mediana de los errores medianos por clip):

![Modelo de puntos con más estadios](figuras/mas_estadios.png)

| Clips | Roboflow | Reentrenado (train) | **Reentrenado (train + validation)** | Clips en que mejora |
|---|---|---|---|---|
| Validación (SNGS-116 a 125) | 8,03 m | 1,18 m | **0,80 m** | 9 de 10 |
| Test: estadios parecidos (25) | 10,75 m | 1,47 m | **0,90 m** | 22 de 25 |
| Test: otro estadio (14) | 7,36 m | 4,44 m | **2,22 m** | 13 de 14 |
| Todas las parejas: < 5 m | 30,6 % | 75,4 % | **90,6 %** | |
| Fotogramas con homografía | 98,5 % | 90,2 % | **92,1 %** | |

**Logrado.**
- ✅ **En validación, el error baja de 1,18 a 0,80 m** (9 de 10 clips mejoran). Decidido con estos clips.
- ✅ **En el test, en el estadio que fallaba, el error se reduce a la mitad** (4,44 → 2,22 m, 13 de 14 clips) y en los
  estadios parecidos baja de 1,47 a 0,90 m. Más estadios en el entrenamiento era la solución que propusimos en E11.
- ✅ El nuevo modelo encuentra homografía en más fotogramas (92,1 % frente a 90,2 %).

**No logrado / dudas.**
- ⚠️ En el estadio nuevo seguimos lejos del resto (2,2 m frente a 0,9 m). Todavía no ha visto suficientes estadios
  como ese.
- ⚠️ Un clip empeora en ese estadio (SNGS-191: 7,4 → 8,9 m).
- ⚠️ **Segunda mirada al test:** el test ya se usó una vez con el modelo anterior (E11). Aquí no se ha elegido nada
  con él (la decisión se tomó con la validación), pero es justo decirlo.
- ⚠️ Curiosidad: en 5 clips de ese estadio el modelo de Roboflow (entrenado sobre todo con planos abiertos) acierta
  más que los nuestros. Sugiere que ese estadio se parece más a sus datos que a los de SoccerNet.

**🔀 Decisión: el modelo con más estadios pasa a ser el de por defecto** (`MODELO_CAMPO` en `src/posiciones.py` usa
`puntos_congelado_v2.pt` si existe, si no el anterior, si no el de Roboflow).

**Sistema entero con el modelo nuevo** (`python tools/recalcular_con_modelo.py --modelo
models/puntos_congelado_v2.pt --clips ...`, 39 clips de test, huellas de OSNet fútbol; media de clips):

| Test final | Estadios parecidos (25) | Otro estadio (14) | Los 39 |
|---|---|---|---|
| Error mediano de posición (mediana de clips): antes → ahora | 1,36 → **0,89 m** | 4,44 → **2,21 m** | 2,03 → **1,21 m** |
| Seguimiento, bien: antes → ahora | 38,8 → 39,7 % | 36,6 → 40,4 % | 38,0 → **40,0 %** |
| Seguimiento, de otro jugador | 5,0 % | 2,4 % | **4,1 %** |
| Solo el tracker, bien: antes → ahora | 30,2 → 30,5 % | 43,3 → 46,7 % | 34,9 → 36,3 % |
| Equipos | 98,9 % | 99,4 % | 99,1 % |
| Sentido de ataque | 20 de 25 | 7 de 14 | 27 de 39 |

**Lo que enseña:**
- ✅ La posición mejora en todo el test (mediana de 2,03 a 1,21 m) y el seguimiento sube a **40,0 % bien con un
  4,1 % de otro jugador** (precisión del 90 %).
- ❌ **La explicación de E15 no se confirma.** Allí pensábamos que en el estadio con pista de atletismo la
  re-identificación iba peor que el tracker solo porque la posición saltaba. Con la posición a la mitad de error, la
  re-identificación mejora (+3,8 puntos), pero el tracker solo también (+3,5), y la distancia entre los dos sigue igual
  (40,4 % frente a 46,7 %). La causa tiene que ser otra: puede que OSNet funcione peor con la imagen de ese estadio
  (cámara más baja, otra luz) o que su tau no sirva allí. **No se ajusta nada con estos clips**, porque son del test.
- ⚠️ El sentido de ataque no mejora (27 de 39): falla cuando el portero apenas sale y hay que decidir por el centro
  de cada equipo, y eso no depende tanto de la posición.

### E19 · Equipos con sol y sombra

**Por qué.** Al procesar los 68 clips del conjunto de decidir (sección 4.7), los equipos, que acertaban un 99 % en
todos los partidos vistos hasta entonces, bajaron al **86 % en el partido 3**, con clips al 51-56 % (lo mismo que al
azar). Los equipos salieron con los nombres "verde claro" y "verde oscuro", y los equipos reales visten amarillo y
blanco.

**Diagnóstico.** En ese partido media cancha está al sol y media a la sombra. En un fotograma de SNGS-058, **todos los
jugadores al sol (brillo del torso > 180) quedaron en un grupo y todos los de la sombra (< 151) en el otro, fueran del
equipo que fueran**. El color del torso era un histograma HSV que incluye el brillo, y el sol cambia el brillo mucho
más de lo que se diferencian dos camisetas. K-Means separó la luz.

**Por qué no lo vimos antes.** Todas las decisiones de equipos se tomaron con el clip de desarrollo y luego con el
partido 7, que no tienen sombras fuertes. Es justo lo que tenía que destapar decidir con más partidos (D22).

**Qué hicimos.** Tres formas de medir el color del torso (`COLOR_MODO` en `src/fase1_tracking.py`), todas de 128
valores para no cambiar nada más:

| Modo | Qué hace | Riesgo |
|---|---|---|
| `hsv` (original) | Histograma de tono, saturación y brillo | El sol y la sombra lo dominan |
| `hs` | Solo tono y saturación | No distingue negro de blanco (los dos sin saturación) |
| `vonkries` | Corrige la luz del recorte con el color del césped junto a los pies, como si todo estuviera bajo la misma luz, y luego HSV | Necesita ver césped junto al jugador |

`tests/test_color_luz.py` lo comprueba con una escena sintética: `hs` y `vonkries` dan el mismo color al sol y a la
sombra (el original no), y solo `vonkries` separa una camiseta negra de una blanca.

**Primera evidencia (un solo clip, SNGS-058, separación de equipos entera):** `hsv` 52 %, `hs` 99,9 %,
`vonkries` 99,2 %.

**Comparación en los 4 partidos de decidir** (`tools/comparar_color_equipos.py`, 68 clips, separación de equipos
entera; criterio fijado antes: **mejor acierto en el peor partido**, a igualdad la mejor media):

![Separar equipos según cómo se mide el color](figuras/color_equipos.png)

| Partido | `hsv` (original) | **`hs`** | `vonkries` |
|---|---|---|---|
| 2 | 99,2 % (peor clip 94,0) | 99,2 % (93,8) | 88,6 % (52,6) |
| 3 (sol y sombra) | 86,2 % (51,4) | **92,5 %** (61,2) | 98,4 % (87,5) |
| 5 | 99,3 % (96,3) | 99,2 % (95,3) | 81,7 % (50,2) |
| 7 | 99,7 % (99,5) | 99,6 % (98,9) | 99,6 % (99,5) |
| **Peor partido / media** | 86,2 / 96,1 | **92,5 / 97,6** | 81,7 / 92,1 |

**Lo que enseña:**
- ✅ **`hs` mejora el partido con sol y sombra sin estropear los demás.** Gana con el criterio fijado.
- ❌ **`vonkries`, el que preferíamos en teoría, es el peor.** Arregla del todo el partido 3, pero rompe el 2 y el 5,
  con clips al 50 % (azar). Hipótesis no comprobada: cuando el color estimado del césped está mal (líneas, sombra
  del propio jugador, publicidad), la corrección deforma el color de la camiseta. **Fijar el criterio antes evitó
  elegirlo por intuición.**
- ⚠️ En el partido 3 sigue habiendo un clip al 61 %: el problema de la luz no está resuelto del todo.
- ⚠️ Límite conocido de `hs`: no distinguiría un equipo de negro de uno de blanco. No pasa en estos partidos, pero
  podría pasar en otros.

**🔀 Decisión (D24): `COLOR_MODO = "hs"`.** Afecta a la separación de equipos y a las huellas que llevan color
(ResNet). No afecta a la re-identificación con OSNet, que no usa el color (E15).

**Nota sobre el partido 7 en esa tabla.** Sus 10 clips ya estaban procesados desde el principio con el modelo de
puntos de Roboflow, y `main.py` reutilizó esas posiciones (por eso salen 7,6 m de error). Las herramientas de
comparación usan para esos clips las posiciones del modelo de E9 (`outputs/puntos_congelado_mi4`).

### E20 · Probar otros trackers (#16)

**Por qué.** El seguidor con re-ID (D25) solo gana 3,6 puntos al tracker solo (39,7 % frente a 36,1 %), y la causa
de fondo es el tracker: en "decidir" cada jugador cambia de número unas 8 veces en 30 s. La re-ID solo se atreve a
empalmar huecos cortos; si el tracker perdiera menos a los jugadores, todo lo de después mejoraría a la vez.

**Qué probamos.** La librería `trackers` (la misma de ByteTrack) trae otros algoritmos. Todos con el mismo umbral
para crear un track (0,25) y los mismos 3 fotogramas para confirmarlo, para que solo cambie el algoritmo:

| Tracker | Idea | Por qué podría ayudar en fútbol |
|---|---|---|
| `bytetrack` | El actual: recuerda a un perdido ~1,2 s | Referencia |
| `bytetrack_90` | El mismo recordando ~3,6 s | Muchos huecos son jugadores tapados 1-3 s |
| `ocsort` | Corrige la predicción del movimiento tras una oclusión | Cruces entre jugadores |
| `botsort` | Compensa el movimiento de la cámara | La cámara de televisión gira y hace zoom sin parar |
| `cbiou` | Cajas "ampliadas" para movimientos rápidos | Pensado para deportes (SportsMOT) |
| `mcbyte` | ByteTrack con compensación de cámara | Lo mismo que BoT-SORT con la base de ByteTrack |

**Cómo, sin hacer trampa y sin repetir YOLO cada vez.** `procesar_video` guarda ahora las cajas de YOLO **antes**
del tracker y la homografía de cada fotograma (`detecciones.npz`, `src/trackers_mot.py`). Cada tracker se repite
sobre esas mismas cajas, la misma homografía y las mismas huellas OSNet (calculadas una vez por detección).

```mermaid
flowchart LR
    V["68 clips de decidir"] --> Y["YOLO + homografía<br/>(una vez, GPU)"]
    Y --> C[("detecciones.npz<br/>cajas antes del tracker")]
    C --> R["huella OSNet<br/>de cada caja (una vez)"]
    C --> T1["bytetrack"] & T2["bytetrack_90"] & T3["ocsort"] & T4["botsort"] & T5["cbiou"] & T6["mcbyte"]
    T1 & T2 & T3 & T4 & T5 & T6 --> E["mismo seguidor (D25)<br/>misma verdad de SoccerNet"]
    R --> E
    E --> M["% bien, % otro,<br/>cambios por jugador,<br/>por partido"]
```

Modelo de puntos **v1** a propósito: el v2 se entrenó con el split validation, que son 3 de los 4 partidos de
decidir. Con v1 ningún partido de decidir se vio al entrenar.

**Criterio fijado ANTES de ver resultados** (conjunto decidir, 4 partidos):
1. Se mide el seguidor completo con las reglas de D25 (lo que de verdad usa el sistema), no solo el tracker.
2. Solo cuentan los trackers con **menos de un 5 % de posiciones de otro jugador**.
3. Gana el de más **% bien**, pero solo sustituye a ByteTrack si le saca **al menos 1 punto** y es mejor en
   **al menos 3 de los 4 partidos**. Si no, se queda ByteTrack (más simple y ya conocido).
4. A igualdad (menos de 1 punto entre dos), el de menos cambios de número por jugador.

Aviso honesto: las reglas del seguidor (D25) se ajustaron con ByteTrack, lo que le da una pequeña ventaja. Si un
tracker queda cerca pero por debajo, se puede reajustar el seguidor con él y volver a comparar en decidir.

**Resultados** (`tools/comparar_trackers.py`, 68 clips de 4 partidos, ~20 min en el procesador):

![6 trackers sobre las mismas detecciones](figuras/trackers.png)

| Tracker | Cambios de número por jugador | Tracker solo: bien / otro | Seguidor con re-ID: bien / otro | Precisión | Partidos mejor que ByteTrack |
|---|---|---|---|---|---|
| **McByte** | **3,93** | 44,5 / 6,0 % | **44,8 / 4,4 %** | 91,0 % | **4 de 4** |
| BoT-SORT | 3,97 | 43,3 / 3,6 % | 43,8 / 3,8 % | 92,0 % | 4 de 4 |
| C-BIoU | 4,12 | 41,9 / 5,8 % | 41,8 / 4,8 % | 89,7 % | 3 de 4 |
| ByteTrack (antes) | 7,55 | 36,1 / 3,8 % | 39,7 / 4,4 % | 90,0 % | — |
| ByteTrack memoria 3,6 s | 7,64 | 36,2 / 4,2 % | 39,6 / 4,8 % | 89,2 % | 1 de 4 |
| OC-SORT | 4,40 | 35,4 / 2,9 % | 39,3 / 4,1 % | 90,7 % | 3 de 4 |

**Aplicando el criterio fijado:**
1. Menos de un 5 % de otro jugador: pasan todos.
2. Más % bien: McByte (44,8 %), +5,1 puntos sobre ByteTrack (≥ 1 punto ✔) y mejor en los 4 partidos (≥ 3 ✔).
3. McByte frente a BoT-SORT: 1,0 punto. Está justo en el límite del empate, pero da igual: si se tratara como
   empate, el desempate (menos cambios de número) también lo gana McByte (3,93 frente a 3,97).

**Lo que enseña:**
- ✅ **El problema era la cámara, no la memoria.** Recordar a los perdidos más tiempo (ByteTrack 3,6 s) no cambia
  nada: los jugadores no se perdían por estar tapados mucho rato, sino porque la cámara de televisión gira y hace
  zoom, y el tracker predecía las cajas donde ya no estaban. Los dos que compensan el movimiento de la cámara
  (McByte y BoT-SORT) son los mejores.
- ✅ **Los cambios de número se reducen a la mitad** (7,55 → 3,93 por jugador en 30 s).
- ⚠️ **Con McByte la re-ID casi no añade nada** (44,5 % tracker solo → 44,8 % con re-ID), y el tracker solo da
  más posiciones de otro jugador (6,0 %) que el seguidor (4,4 %). La re-ID sigue sirviendo de freno a los errores,
  pero ya no recupera mucho. Dos explicaciones posibles: las reglas del seguidor (D25) se ajustaron con ByteTrack
  (lo avisamos arriba), o las pérdidas que quedan son las difíciles. Lo ataca el punto 3 (asociación global).
- ⚠️ BoT-SORT es la alternativa más prudente (3,8 % de otro, 92 % de precisión) con 1 punto menos.

**🔀 Decisión (D26): McByte pasa a ser el tracker por defecto** (`main.py --tracker`, por defecto `mcbyte`).
Necesita la imagen de cada fotograma para medir el movimiento de la cámara; `procesar_video` ya se la pasa.

**Siguiente: reajustar el seguidor con McByte.** Como las reglas de D25 se eligieron con ByteTrack, se repite el
mismo ajuste (`ajustar_seguidor.py`, mismas 24 combinaciones, mismos 68 clips) con las posiciones de McByte.
Criterio fijado antes, el mismo de D25: más % bien con menos de un 5 % de otro jugador; las reglas solo cambian si
le sacan **al menos 1 punto** a las actuales con McByte (44,8 %).

**Resultado del reajuste** (68 clips, 24 combinaciones; las mejores con menos de un 5 % de otro):

| tau | Recuperar hasta | Confiar en el tracker | Bien | Otro | Precisión |
|---|---|---|---|---|---|
| **0,562** | **2 s** | **sí** | **46,3 %** | **4,8 %** | 90,7 % |
| 0,719 | 0,5 s | sí | 44,8 % | 4,4 % | 91,0 % (las de D25) |
| 0,625 | 0,5 s | sí | 44,1 % | 3,5 % | 92,6 % |
| 0,562 | 0,5 s | sí | 42,9 % | 3,3 % | 92,8 % |
| McByte solo | — | — | 44,5 % | 6,0 % | 88,1 % |

**Aplicando el criterio:** la primera le saca 1,5 puntos a las reglas de D25 (≥ 1 ✔) con menos de un 5 % de otro ✔.

**Lo que enseña:**
- ✅ **Con un tracker mejor, la re-ID puede ser más exigente y a la vez más paciente.** El tau baja (0,719 → 0,562:
  solo acepta huellas muy parecidas) y el tiempo que se espera a un jugador perdido sube (0,5 → 2 s). Tiene sentido:
  McByte ya resuelve las pérdidas fáciles, y las que quedan solo se pueden empalmar con seguridad si el parecido es
  muy alto.
- ✅ **La re-ID vuelve a aportar:** +1,8 puntos sobre McByte solo y 1,2 puntos menos de posiciones de otro jugador.
- ⚠️ **Está cerca del límite del 5 %** (4,8 %). Si se prefiere prudencia, tau 0,625 con 0,5 s da 44,1 % con solo un
  3,5 % de otro. El criterio fijado elige la primera y la seguimos, pero lo dejamos escrito.

**🔀 Decisión (D27): reglas del seguidor con McByte: tau 0,562, recuperar hasta 2 s, confiar en el tracker.**

**Resumen del punto 2 del plan:** seguir a un jugador pasa de **39,7 % a 46,3 %** del tiempo con la posición
correcta (+6,6 puntos), con la misma proporción de errores (~4,5 %) y la mitad de cambios de número.

### E21 · Unir los trozos de cada jugador (punto 3)

**Por qué.** Con McByte cada jugador sigue cambiando de número ~4 veces en 30 s: su vida en el clip queda partida
en ~5 trozos. El seguidor (D27) solo mira hacia delante y espera como mucho 2 s. Pero el vídeo ya está grabado:
podemos mirar el clip **entero** de una vez y unir los trozos que son de la misma persona. Si funciona, además del
seguidor mejora todo lo que usa los números (métricas de Alex, informe de Pablo): un jugador conserva su número.

**Cómo** (`src/unir_trozos.py`). Dos trozos A → B (A acaba antes de que empiece B) se pueden unir si:

| Regla | Por qué |
|---|---|
| Nunca están en la imagen a la vez (ni ellos ni sus cadenas ya unidas) | Una persona no está en dos sitios |
| Misma clase (jugador o portero con jugador; nunca árbitro) | El árbitro no se convierte en jugador |
| Del final de A al principio de B se llega corriendo (10 m/s + 3 m) | Las mismas reglas físicas que el seguidor |
| Hueco ≤ `max_hueco_s` | Cuanto más tiempo, más fácil equivocarse |
| Huellas medias OSNet a distancia ≤ `tau` (también la de las dos cadenas enteras) | Que se parezcan; y que una cadena no "derive" hacia otro jugador |

Se unen primero las parejas más parecidas; cada trozo tiene como mucho uno antes y uno después (cadenas).

```mermaid
flowchart LR
    T["Trozos de McByte<br/>(~5 por jugador)"] --> C["Parejas posibles A→B<br/>sin coincidir en el tiempo,<br/>misma clase, se llega corriendo,<br/>hueco ≤ máximo"]
    C --> D["Ordenar por parecido<br/>(huella media OSNet)"]
    D --> U{"¿A sin sucesor, B sin antecesor,<br/>cadenas compatibles<br/>y distancia ≤ tau?"}
    U -->|sí| J["Unir: B toma el número de A"]
    U -->|no| X["Siguiente pareja"]
    J --> D
    X --> D
```

La regla de "como mucho 11 por equipo" que planteamos no hace falta aparte: con "nunca a la vez" ya no se puede
unir a dos jugadores que están juntos en la imagen, y así no dependemos de que los equipos estén bien separados.

**Cómo se elige** (`tools/ajustar_union.py`, 68 clips de decidir con McByte y las huellas ya calculadas): tau de
unión 0,25 / 0,35 / 0,45 / 0,55 / 0,65 × hueco máximo 3 s / 10 s / sin límite, más "sin unir" como referencia. Se
mide el porcentaje de uniones bien hechas (las dos partes son la misma persona según SoccerNet), los cambios de número
por jugador y el seguimiento de un jugador (solo con el número ya unido, y con el seguidor de D27, sin reajustar).

**Criterio fijado ANTES de ver resultados:**
1. Solo cuentan las combinaciones con **menos de un 5 % de otro jugador** en el seguidor.
2. Gana la de más **% bien** del seguidor; se adopta solo si le saca **al menos 1 punto** a "sin unir" y es mejor
   en **al menos 3 de los 4 partidos**. Si no, no se une (más simple).
3. A igualdad (menos de 1 punto), la de más uniones bien hechas.

**Resultados** (68 clips de 4 partidos, ~29 min en el procesador; "número" = seguir solo con el número ya unido):

![Unir trozos: aciertos frente a errores](figuras/union_trozos.png)

| tau | Hueco máx. | Uniones | Bien hechas | Cambios por jugador | Número: bien / otro | Seguidor: bien / otro | Partidos mejor |
|---|---|---|---|---|---|---|---|
| 0,65 | sin límite | 2306 | 71,8 % | 3,44 | 61,1 / 14,2 % | 57,4 / 9,6 % | 4 |
| 0,45 | sin límite | 1431 | 85,4 % | 3,54 | 59,1 / 9,7 % | 56,0 / 7,1 % | 4 |
| 0,35 | sin límite | 773 | 93,4 % | 3,69 | 53,8 / 7,2 % | 52,7 / 5,3 % | 4 |
| 0,25 | sin límite | 205 | 98,9 % | 3,86 | 47,8 / 6,2 % | 48,8 / 4,9 % | 4 |
| 0,25 | 10 s | 192 | 98,8 % | 3,86 | 47,6 / 6,2 % | 48,7 / 4,9 % | 4 |
| **0,35** | **3 s** | **408** | **96,3 %** | 3,79 | 48,4 / 6,6 % | **48,1 / 4,8 %** | **4** |
| 0,25 | 3 s | 108 | 100 % | 3,89 | 45,6 / 6,0 % | 46,8 / 4,8 % | 4 |
| sin unir | — | 0 | — | 3,93 | 44,5 / 6,0 % | 46,3 / 4,8 % | — |

(Tabla completa en `outputs/reid/mcbyte/union.csv`.)

**Aplicando el criterio:**
1. Por debajo del 5 % de otro jugador quedan cuatro: tau 0,25 sin límite (48,8 %), 0,25 con 10 s (48,7 %),
   0,35 con 3 s (48,1 %) y 0,25 con 3 s (46,8 %).
2. La de más % bien es tau 0,25 sin límite, pero 0,25 con 10 s y 0,35 con 3 s están a menos de 1 punto: empate.
3. Desempate, más uniones bien hechas: 0,35 con 3 s (393) frente a 203 y 190. **Gana tau 0,35, hasta 3 s:**
   +1,8 puntos sobre "sin unir" (≥ 1 ✔) y mejor en los 4 partidos (≥ 3 ✔).

**Lo que enseña:**
- ✅ **Unir funciona, pero hay que ser exigente.** Con tau 0,35 y 3 s, el 96 % de las uniones son de la misma
  persona. Al aflojar, las uniones malas crecen deprisa (72 % bien con tau 0,65).
- ⚠️ **Hay un dilema claro, y lo resolvió el criterio fijado, no nosotros.** Uniendo mucho (tau 0,65) el jugador
  tiene su posición correcta el 57 % del tiempo en vez del 46 %, pero la de otro jugador casi el 10 % en vez del
  4,8 %. Para un análisis táctico preferimos callar a dar la posición de otro: por eso fijamos el 5 % antes.
- ⚠️ **Los cambios de número apenas bajan** (3,93 → 3,79 por jugador): se une solo ~6 trozos por clip de los ~80
  cortes que hay. La mayoría de cortes quedan sin unir porque la huella media no es lo bastante parecida para
  el umbral exigente. Es el límite de la apariencia: compañeros con la misma camiseta se parecen demasiado (E15).
- ℹ️ Unir también mejora el seguimiento "solo con el número" (44,5 → 48,4 %), que es lo que usan las métricas de
  Alex y el informe de Pablo.

**🔀 Decisión (D28): unir trozos con tau 0,35 y hueco máximo de 3 s**, justo después de la fase de huellas
(`main.py`; se puede quitar con `--sin_unir`). `posiciones_todos.csv` guarda el número del tracker en
`track_original` y `uniones.csv` dice qué se unió. Si en `--track_id` se da un número del vídeo de control que
se ha unido con otro, el sistema lo traduce solo.

**Resumen de los puntos 2 y 3:** seguir a un jugador pasa de **39,7 % a 48,1 %** del tiempo con la posición
correcta (+8,4 puntos), con la misma proporción de posiciones de otro jugador (4,4 → 4,8 %), en 4 de 4 partidos.

### E22 · Medición final (punto 4)

**Qué y por qué así.** Todo lo anterior se decidió con los 4 partidos de "decidir". Ahora se mide **una sola vez**
el sistema tal como queda, en los dos partidos que no se han usado para decidir nada (8 y 11). La medición está
apuntada en el registro de miradas (4.4, fila 5) antes de ejecutarla, y pase lo que pase no se cambia nada después.

Para no mezclar nada viejo, se pasa cada clip desde el vídeo a una carpeta aparte (`outputs/final/`).

**Con qué comparar.** La última vez que se midió el sistema entero en estos partidos (mirada 4, E18: ByteTrack y
OSNet fútbol) seguía bien al jugador el 40,0 % del tiempo con un 4,1 % de otro jugador. En "decidir", los cambios
de E20 y E21 subieron esa cifra de 39,7 % a 48,1 %. Si el test se parece, todo bien; si sale mucho menos, es que
nos sobreajustamos a "decidir", y así se contará.

**Resultados** (3 de diciembre; 33 clips: 19 del partido 8 y 14 del partido 11; media de los clips):

![Medición final](figuras/medicion_final.png)

| | Partido 8 | Partido 11 (otro estadio) | Los dos |
|---|---|---|---|
| Error mediano de posición (mediana de clips) | 0,95 m | 2,21 m | 1,65 m |
| **Seguidor: bien** · antes (mirada 4) → ahora | 34,9 → **39,1 %** | 40,4 → **54,2 %** | 37,3 → **45,5 %** |
| Seguidor: de otro jugador · antes → ahora | 3,2 → 4,6 % | 2,4 → 5,0 % | 2,9 → 4,8 % |
| Solo con el número (ya unido): bien · antes → ahora | 28,0 → 37,6 % | 46,7 → 59,5 % | 35,9 → 46,9 % |
| Solo con el número: de otro jugador | 3,8 % | 7,5 % | 5,4 % |
| Cambios de número por jugador (30 s) | 4,45 | 3,51 | 4,05 |
| Equipos | 98,7 % | 99,4 % | 99,0 % |
| Sentido de ataque | | | 27 de 33 clips |

"Antes" es la media de los mismos 33 clips en la mirada 4 (E18: ByteTrack, OSNet fútbol, sin unir).

| GS-HOTA (evaluador oficial) | Oficial (con dorsal) | Sin dorsal | Solo campo |
|---|---|---|---|
| Test antiguo (E11, 39 clips con 6 del partido 7) | 11,1 | 21,4 | — |
| **Sistema final (33 clips, partidos 8 y 11)** | **14,5** | **31,2** | **37,1** |
| Sistema base de SoccerNet (con dorsal) | 22,3 | — | — |

Los dos GS-HOTA no son exactamente los mismos clips (el antiguo incluía 6 del partido 7), así que la comparación es
orientativa. El sin dorsal pasa de 21,4 a 31,2 sobre todo por AssA (mantener el número): eso es McByte + la unión.

**Lo que dice:**
- ✅ **No nos sobreajustamos a "decidir".** En decidir los cambios de E20 y E21 subieron el seguidor 8,4 puntos
  (39,7 → 48,1 %); en partidos que no se usaron para nada lo suben **8,2** (37,3 → 45,5 %). Y mejora en los dos.
- ✅ **El número del tracker ya es útil por sí solo:** pasa de 35,9 a 46,9 % bien. Es lo que usan las métricas de
  Alex y el informe de Pablo, así que también ganan ellos.
- ✅ Equipos (99 %) y error de posición se mantienen: no se ha estropeado nada de lo que ya funcionaba.
- ⚠️ **Más aciertos a cambio de algo más de errores:** las posiciones de otro jugador suben de 2,9 a 4,8 %
  (precisión del 92,8 % al 90,5 %). Es lo mismo que pasó en decidir (4,4 → 4,8 %) y queda por debajo del 5 %
  que fijamos, pero es el precio del cambio y se dice.
- ⚠️ **Como en decidir, seguir solo con el número acierta algo más que el seguidor (46,9 frente a 45,5 %) pero se
  equivoca más (5,4 frente a 4,8 %).** El seguidor actúa de freno: es la opción prudente para seguir a un jugador.
- ❌ **Mucha diferencia entre clips:** del 9,5 % (SNGS-138, homografía mala: 4,5 m de error) al 86,9 % (SNGS-188).
  La media esconde clips donde el sistema casi no sirve; los peores coinciden con error de posición alto o con
  muchas oclusiones.
- ❌ **Con dos partidos no hay intervalo de confianza que valga** (4.6): damos el resultado de cada partido.
- ❌ **La métrica oficial sigue por debajo del sistema base** (14,5 frente a 22,3) porque no leemos dorsales (E16);
  sin contar el dorsal, 31,2.

**🔀 Decisión: no se toca nada.** Es la medición final apuntada antes (4.4, fila 5); estos son los números que se
presentan.

### E23 · Validación cruzada por partidos de las últimas decisiones

**Por qué.** Al relacionar el proyecto con el temario (Tema 5 de ML, *Grouped Cross-Validation*), faltaba una
comprobación: ¿la **regla** con la que elegimos tracker (D26) y unión de trozos (D28) habría elegido bien en un partido
que no participó en la elección?

**Qué hicimos** (`tools/validacion_cruzada_partidos.py`, sin repetir nada pesado: usa las tablas por clip de
`comparar_trackers.py` y `ajustar_union.py`). *Leave-One-Group-Out* con los 4 partidos de decidir: se aplica la misma
regla con 3 partidos ("mejor en 3 de 4" pasa a "mejor en 2 de 3") y se mide lo elegido en el cuarto.

![Validación cruzada por partidos](figuras/logo_decisiones.png)

| Decisión | Ganancia en el partido apartado | Media ± σ_CV | Elegido en cada iteración |
|---|---|---|---|
| D26 · tracker | +5,3 · +4,0 · +3,5 · +6,0 | **+4,7 ± 1,0** | McByte, BoT-SORT, BoT-SORT, McByte |
| D28 · unir trozos | +5,9 · +0,6 · 0,0 · +2,3 | **+2,2 ± 2,3** | τ 0,35 sin límite · τ 0,25 sin límite · sin unir · τ 0,35 hasta 3 s |

**Lo que enseña:**
- ✅ **D26 es robusta**: con cualquier partido apartado, la regla elige un tracker que compensa el movimiento de la
  cámara y gana 3,5-6 puntos. McByte y BoT-SORT se alternan: la diferencia entre ellos es pequeña (ya se vio en E20).
- ⚠️ **D28 ayuda de media (+2,2), pero su ajuste fino no está determinado con 4 partidos**: el τ elegido cambia en
  cada iteración y en un partido no gana nada. Unir trozos es útil; el valor 0,35 no es "el bueno", es el que eligió
  la regla con estos datos.
- σ_CV describe variabilidad entre partidos, no es un intervalo de confianza (las iteraciones comparten partidos).

**No cambia nada**: se hizo después de la medición final, solo con los partidos de decidir y sin tocar el test. Queda
como evidencia de qué decisiones son sólidas y cuáles dependen de los datos. La explicación con el temario está en
[`memoria_final.md`](memoria_final.md), sección 3.5.7.

### E24 · Primera prueba con un vídeo largo y umbral de cortes

**Qué hicimos.** No hay un partido de televisión que podamos descargar legalmente, así que montamos un vídeo largo
uniendo los 19 clips del partido 8 (`tools/unir_clips.py`, 9,5 min, 18 cambios de escena reales entre clips) y lo
pasamos entero con `main.py --hasta equipos --rapido`. **No es otra mirada al test**: no se mide nada para decidir;
solo se comprueba que el sistema aguanta muchos minutos seguidos.

**Rendimiento.** 2.251 s en total (37,5 min): 28,5 min la fase de vídeo (con `--rapido`, ~0,12 s por fotograma
frente a ~0,19 s sin él), 9 min las huellas y 18 s los equipos.

| Qué se comprobó | Resultado | Lectura |
|---|---|---|
| Cortes detectados | **12 de 18**, **0 falsos** | Precisión perfecta, recall del 67 %. Los 6 que faltan tienen una distancia de 0,19-0,34, por debajo del umbral de 0,35 |
| Mayor distancia dentro de un plano | 0,205 | El umbral de 0,35 se eligió con 2 clips de desarrollo (máximo 0,13): era demasiado prudente |
| Tracks que atraviesan un corte no detectado | 4 de 1.493 (6 tras unir trozos) | Casi inofensivo: McByte no arrastra números a través de un salto de escena |
| Planos descartados | 1 de 13 (SNGS-138, 30 s) | Homografía válida en el 45 % (< 50 %): es el clip con 4,5 m de error. Descartarlo es razonable |
| Unión de trozos | 1.493 → 1.409 tracks (84 uniones) | Funciona igual en un vídeo largo |
| Sentido de ataque | ❌ **los dos equipos "atacan hacia la izquierda"** | Los clips mezclan tramos del partido con cada portero en lados distintos; la mediana de todo el vídeo los pone en el mismo sitio |

**🔀 Arreglo del sentido de ataque.** Dos equipos no pueden defender la misma portería en el mismo tramo de partido:
si pasa, se fía del portero visto más veces y al otro equipo le da el sentido contrario, marcado como poco fiable
(`sentido_de_ataque`, `tests/test_sentido_y_cortes.py`). En un vídeo real de una sola parte no debería pasar; en uno
que incluya el descanso, el sentido cambia y habría que calcularlo por tramos (trabajo futuro).

**Umbral de cortes: elegirlo con decidir, no con este vídeo.** El partido 8 es del test independiente: no se elige
nada con él. `tools/ajustar_cortes.py` trata el detector de cortes como un clasificador binario con un solo número
(Tema 2 de ML): dentro de un clip no hay cortes (negativos) y entre dos clips seguidos del mismo partido sí
(positivos). **Criterio fijado antes de ver resultados**, con los 4 partidos de decidir:
1. ningún corte falso;
2. dentro de eso, el umbral que detecta más cortes;
3. si hay un rango igual de bueno, su punto medio.

Después se mide **una vez** ese umbral en el test independiente (`--medir`). Aviso honesto: las distancias del
partido 8 ya se han visto en esta prueba, así que esa medición no es del todo a ciegas.

**Resultados en decidir** (68 clips de 4 partidos: 64 cortes y 50.932 pares de fotogramas dentro de un plano):

| Umbral | Cortes detectados (recall) | Cortes falsos | Precisión |
|---|---|---|---|
| 0,15 | 62 de 64 (96,9 %) | 4 | 93,9 % |
| **0,159 (elegido)** | **60 de 64 (93,8 %)** | **0** | **100 %** |
| 0,20 | 58 (90,6 %) | 0 | 100 % |
| 0,25 | 55 (85,9 %) | 0 | 100 % |
| 0,35 (el de antes) | 42 (65,6 %) | 0 | 100 % |

- ✅ Con el criterio, el umbral pasa de 0,35 a **0,159**: de detectar 2 de cada 3 cortes a 15 de cada 16, sin falsos
  en decidir.
- ⚠️ **Fallo del propio criterio:** "el punto medio del rango" pretendía dejar margen, pero el rango sin falsos va de
  0,158 a 0,160, así que el umbral queda pegado al mayor salto dentro de un plano (0,158). No deja margen. Lo
  aplicamos tal cual, porque cambiar la regla después de ver los datos sería elegir a la carta, y lo anotamos.
- ⚠️ El partido 7 solo da 6 de 9: sus clips (SNGS-116 a 125) pueden ser tramos muy seguidos con la misma vista.
- Lo que se espera en el test: en el partido 8 ya se vio un salto de 0,205 dentro de un plano (prueba de arriba), así
  que es probable que aparezca algún corte falso. Se mide igual, una vez.

**Medición única en el test independiente** (33 clips de los partidos 8 y 11: 31 cortes y 24.717 pares dentro de
un plano):

| Umbral | Cortes detectados (recall) | Cortes falsos | Precisión |
|---|---|---|---|
| 0,159 (elegido en decidir) | 30 de 31 (96,8 %) | **14** | **68,2 %** |
| 0,35 (el de antes) | 18 de 31 (58,1 %) | 0 | 100 % |

- ❌ **El umbral elegido no generaliza**: en decidir no daba ningún corte falso y en partidos nuevos da 14. Dentro de un
  plano, el mayor salto en decidir era 0,158 y en el test 0,201. Un umbral pegado al máximo de los datos con que se
  elige es el equivalente de un modelo sobreajustado: perfecto en lo que ha visto, frágil en lo nuevo. Es exactamente
  el fallo de margen que se anotó antes de medir.
- **Qué cuesta cada error.** Un corte falso reinicia el tracker: todos los jugadores cambian de número a la vez (la
  unión de trozos puede arreglar parte). Un corte no detectado apenas hace daño: en el vídeo largo, de 6 cortes no
  detectados solo 4 tracks de 1.493 los atravesaron, porque McByte no arrastra números a través de un salto de escena.
  Y los cortes que de verdad importan en televisión (a una repetición, a un primer plano, al público) son cambios
  grandes (~0,8) que el umbral de 0,35 ya detecta.

**🔀 Decisión (D29): se mantiene el umbral de 0,35.** No se adopta 0,159 porque falló en el test, y **no** se elige
otro valor a partir del test (por ejemplo 0,20), porque entonces su resultado ya no sería una estimación honesta.
Quedarse con lo que había no introduce ningún número ajustado al test. Para el futuro: fijar antes un margen concreto
(por ejemplo, el umbral al menos un 50 % por encima del mayor salto dentro de un plano) y elegir con más partidos.

### Plan hasta la presentación (17 de diciembre)

```mermaid
flowchart LR
    P1["1 · Decidir con 4 partidos<br/>re-ID y seguidor<br/>(1-3 dic)"] --> P2["2 · Tracker #16<br/>ByteTrack ajustado<br/>vs BoT-SORT<br/>(4-6 dic)"]
    P2 --> P3["3 · Asociación global<br/>de trozos con reglas<br/>(7-10 dic)"]
    P3 --> P4["4 · Medición final<br/>una vez, partidos 8 y 11<br/>(11 dic)"]
    P4 --> P5["5 · Demo, vídeo de respaldo,<br/>diapositivas, guía<br/>(12-16 dic)"]
    P1 -.->|"imprescindible"| P4
    P4 -.->|"imprescindible"| P5
```

Los puntos 1, 4 y 5 son imprescindibles; el 2 y el 3 suben el nivel y son lo primero que se recorta si algo se
retrasa (quedarían documentados como "probado hasta aquí").

---

### E25 · Ensayo de la demo y fallos que encontró

**Qué:** ensayar en el portátil la demo de la presentación (`docs/guia_demo.md`) sobre el clip de desarrollo
`2e57b9_0`: fases 1-3 antes (`--desde video --hasta equipos --rapido`) y en directo
`--clic --desde jugador`, eligiendo al jugador 5 (blanco).

| Medida | Valor |
|---|---|
| Fases 1-3 (YOLO, huellas, equipos) | 153 s (98 + 50 + 4) |
| Homografía válida | 100 % de los fotogramas · 29 tracks · 0 uniones |
| Jugador 5 localizado | 99,3 % de los fotogramas · 0 cambios de número |
| Fases 5-7 en directo | 68-74 s, de ellos ~55-64 s el informe (Llama 3.1 no cabe entero en 4 GB de GPU) |

**Fallos encontrados y corregidos** (el ensayo sirvió de prueba de sistema):

1. **Falso aviso del verificador `[1.0]`.** Contaba los artículos «un», «una», «uno» como la cifra 1. Ahora,
   solos, no cuentan; «veinticinco» se sigue leyendo. → `tests/test_verificador.py`.
2. **El informe decía «no se disponen de datos sobre los sprints»** cuando la lista estaba vacía (0 sprints).
   Se aclara en la regla 7 del prompt.
3. **Al aclararlo, el informe citó «25 km/h durante 1 segundo» y el verificador lo marcó** (`[25.0, 1.0]`):
   esas cifras no estaban en el JSON. Bien detectado; la solución correcta es que `metricas.json` lleve
   `criterio_sprint` (25 km/h, 1 s), no relajar el verificador. Tercer ensayo: **sin avisos**.
4. `resumen.json` conservaba el error de Ollama de un intento anterior y quedaba un `prompt.txt` viejo: se limpian.
5. **Con el vídeo largo del partido 8 (E26), el informe dijo «el partido 8 de la temporada actual»**: el 8 salía del
   nombre del archivo y lo de la temporada no está en ningún dato. El verificador lo marcó (`[8]`): bien detectado.
   En el mismo informe marcó también el 80 del aviso obligatorio de métricas parciales, que impone el propio prompt:
   ahora ese umbral cuenta como respaldado (`UMBRAL_AVISO_PCT`), con su test.

**Visto y no corregido:** la curva de velocidad tiene picos no físicos (la posición salta hasta 3 m entre
fotogramas; el suavizado de 1 s no lo quita del todo, y un trozo de 3 fotogramas tras perder al jugador casi
no se suaviza). Es la limitación de la sección 6; en la demo se enseñan trayectoria, mapa de calor y zonas.
El texto del LLM incluye alguna interpretación sin respaldo («estrategia defensiva»): el verificador
comprueba cifras, no opiniones.

### E26 · Vídeo largo de una sola cámara y recuperar al jugador (experimental, resultado negativo)

**Por qué:** en un montaje de clips (partido 8, E24) el jugador se pierde en el primer corte de cámara: se le
sigue el **3,2 %** del vídeo. Para un informe de 10-15 min hacía falta un vídeo **sin cortes**.

**Vídeo:** SoccerNet-Tracking RAW, cámara única (`single_camera/9/2.mkv`, 48,7 min, 1920×1080, 25 fps;
Hugging Face, acceso restringido concedido; se queda en `data/`). Herramienta: `tools/explorar_soccernet_raw.py`
(abre el zip de 88,7 GB a distancia y baja solo ese archivo).

**Prueba de 1 minuto (min 5-6):** homografía válida **100 %**, **1 plano** (ningún corte), 105 tracks, equipos
blanco/verde con sentido por portero. Pero la cámara sigue al balón: hacia el segundo 8-12 gira y casi todos los
jugadores del primer fotograma salen de la imagen. Con el seguidor normal (no recupera tras 2 s) el jugador 2 queda
en el **13,5 %**; los que entran después y no salen llegan al 76-87 %.

**Opción experimental `--recuperar`:** sin límite de tiempo perdido y solo entre los de su equipo. Jugador 2:
**68,5 %** de fotogramas con dato. Sin etiquetas, el acierto se **revisa a mano** como un test etiquetado
(`tools/revisar_reid.py`: hoja antes/después de cada cambio de número, velocidad implícita, margen frente al
segundo candidato y vídeo de control).

| Decisión | Controles automáticos | Revisión a mano |
|---|---|---|
| Recuperación a los 12,8 s (4,7 s fuera) → track 41, del que dependen 825 fotogramas | velocidad 3,6 m/s (posible), d = 0,53 < τ, margen 0,14 | **✗ otro jugador** (mismas botas, otro jugador) |
| Más tarde, el track 41 cambia de persona (cambio de identidad del propio tracker, sin unión de trozos) | no se detecta: el seguidor confía en el tracker | **✗ otro jugador** |

**Conclusión:** con esta cámara los jugadores salen pequeños y OSNet no basta para reconocer a uno de la misma
camiseta tras perderlo; los controles automáticos (velocidad, margen) **dieron la decisión por buena y era
errónea**. Por eso el sistema mantiene el límite de 2 s (D27): sin dato es mejor que el dato de otro. Además
aparece un error del tracker que en SoccerNet era raro (~2 %). **`--recuperar` no se usa para ningún resultado.**
Un informe de vídeo largo fiable necesita leer dorsales o que una persona vuelva a señalar al jugador.

## 4. Metodología: cómo evitamos engañarnos

Un modelo puede parecer bueno sin serlo de tres maneras. Cada una se vigila de forma distinta.

```mermaid
flowchart TB
    R["¿Las cifras son de fiar?"] --> A["1 · Sobreajuste del MODELO<br/>memoriza las imágenes<br/>de entrenamiento"]
    R --> B["2 · Sobreajuste a la VALIDACIÓN<br/>tantas decisiones mirando los<br/>mismos clips que acaban<br/>ajustadas a ellos"]
    R --> C["3 · FUGA DE DATOS<br/>lo evaluado se parece demasiado<br/>a lo entrenado (mismo partido,<br/>mismo estadio)"]
    A --> A1["Curvas de pérdida:<br/>entrenamiento vs validación"]
    A --> A2["Error en metros en clips<br/>que el modelo no ha visto"]
    B --> B1["Test final aparte,<br/>sin decidir nada con él"]
    B --> B2["Criterio fijado antes<br/>de ver resultados"]
    C --> C1["Separar por PARTIDO,<br/>no por clip"]
    C --> C2["Intervalos de confianza<br/>remuestreando partidos"]
```

### 4.1 Los papeles de cada dato

| Datos | Para qué | Nunca para |
|---|---|---|
| Split **train** de SoccerNet (57 clips) | Entrenar el modelo de puntos (E9) | Evaluar |
| Split **validation** de SoccerNet (58 clips) | Entrenar el modelo de puntos con más estadios (E18) | Evaluar (desde E18) |
| Clips internos de validación de YOLO (los últimos de los anteriores) | Curvas de pérdida y elegir la mejor época | Decidir entre modelos |
| **Nuestra validación**: SNGS-116 a 125 (del split test) | **Decidir**: modelo, inliers, seguidor, tau, OSNet | Dar la cifra final |
| **Nuestro test final**: los otros 39 clips del split test | **Medir** la configuración ya elegida | Elegir nada |

### 4.2 Sobreajuste del modelo (el riesgo que preguntaba Daniel)

![Curvas de entrenamiento](figuras/curvas_entrenamiento.png)

- **Backbone congelado (el que usamos):** la pérdida de validación baja durante casi todo el entrenamiento y queda
  cerca de la de entrenamiento al final (0,69 frente a 0,57). Hacia la época 25 se cruzan: está en el límite, no
  más allá. Con 30 épocas no hay sobreajuste importante, y más épocas probablemente no ayudarían.
- **Fine-tuning completo (descartado en E9):** desde la época 12 el hueco crece (al final 0,86 frente a 1,47): el
  modelo mejora en sus imágenes más que en las que no ha visto. **Es sobreajuste**, y por eso medía peor en metros
  (1,26 frente a 1,14 m). La decisión D10 queda respaldada por las curvas, no solo por el resultado.
- ⚠️ **Límite de estas curvas:** los clips con que YOLO mide la "validación" son de un partido (el 5) que también
  tiene clips en su entrenamiento (`comprobar_metodologia.py`). Así que estas curvas no detectarían que el modelo se
  aprende un partido; solo que no memoriza imágenes sueltas.
- **La prueba que importa es otra:** el error en metros en clips que el modelo no ha visto nunca. En el test final el
  modelo congelado con más estadios da 0,90 m en estadios parecidos y 2,22 m en uno distinto. Si memorizara, fallaría
  en todos los clips nuevos; falla más **en un tipo de estadio que apenas ha visto**. Eso es falta de variedad en los
  datos (cambio de dominio), no memorización.

### 4.3 Sobreajuste a nuestra validación

Con los mismos 10 clips (SNGS-116 a 125) hemos tomado muchas decisiones: modelo de puntos, inliers mínimos, seguidor
prudente, modelo de re-ID, color sí o no, tau y reglas del seguidor (24 combinaciones). Cuantas más decisiones,
más se ajusta todo a esos 10 clips y **más optimistas son sus cifras**. Por eso:

- las cifras de validación **solo sirven para decidir**; las que van a la memoria son las del test final;
- en el ajuste del seguidor, el criterio ("más tiempo bien con menos de un 5 % de otro jugador") se fijó **antes** de
  ver los resultados;
- se ve el efecto: con OSNet en modo normal, 42,4 % bien en validación frente a 38,0 % en el test final (las dos,
  media por clip).

### 4.4 Registro de miradas al test final

Cada vez que se mira el test se pierde un poco de su independencia. La regla es **no elegir nada con él** y
**apuntar cada vez que se mira**:

| # | Qué se midió | ¿Se decidió algo con el test? |
|---|---|---|
| 1 | Sistema con el modelo de puntos de E9 y la ResNet (E11) | No: configuración fijada en validación |
| 2 | Seguidor con OSNet fútbol (E15) | No: elegido con el ajuste en validación |
| 3 | Error de posición con el modelo de más estadios (E18) | No: la decisión se tomó con los 10 clips de validación |
| 4 | Sistema entero con el modelo de más estadios (E18) | No: el modelo se eligió con la validación. Sirvió para descartar una hipótesis (E15), no para ajustar |
| 5 | **Medición final** (E22), apuntada aquí el 2 de diciembre ANTES de ejecutarla. Sistema congelado: puntos v2, tracker McByte (D26), OSNet deportes (D25), seguidor D27, unión de trozos D28, color `hs` (D24), sin dorsales. Solo los partidos 8 y 11 (`test_independiente`; al apuntarlo escribimos "39 clips" por error: son 33, porque los otros 6 de nuestro test antiguo son del partido 7), resultados por partido y GS-HOTA | No, y no se tocará nada después: lo que salga es lo que se presenta |

Como el test se ha mirado varias veces, **la medición definitiva se hará una sola vez al final**, con todo congelado
(modelo de puntos, re-ID, seguidor, dorsales) y apuntado aquí antes de ejecutarla. Y además (ver 4.5) solo con los
partidos que no se han usado para decidir.

### 4.5 Fuga de datos: separar por partido

Cada clip es un trozo de 30 s de un partido. Dos clips del mismo partido comparten estadio, cámara, equipaciones y
jugadores. Si uno se usa para entrenar o decidir y otro para evaluar, la evaluación es más fácil de lo que parece.

**Resultado de `python tools/comprobar_metodologia.py`:**

| Conjunto | Clips | Partidos |
|---|---|---|
| Entrenamiento del modelo de puntos (split train) | 57 | 3 |
| Entrenamiento con más estadios (split validation, E18) | 58 | 3 |
| Nuestra validación (SNGS-116 a 125) | 10 | **1** (partido 7) |
| Nuestro test final (39 clips) | 39 | 3: partido 8 (19 clips), partido 11 (14), **partido 7 (6)** |

- ✅ **Ningún partido de entrenamiento está en la evaluación.** El modelo de puntos se ha medido siempre en partidos que
  no ha visto: sus resultados en metros son limpios.
- ❌ **6 clips del test final son del mismo partido que nuestra validación** (el 7). Con ellos decidimos el seguidor,
  tau y OSNet, así que en esos 6 clips el test no es independiente.
- ❌ **Todas las decisiones de E9 a E18 se tomaron con un solo partido.** Lo que funciona con sus dos equipaciones,
  su estadio y su cámara puede no ser lo mejor en general (por ejemplo, el tau o si el color ayuda).
- ⚠️ **Hay muy pocos partidos**: el test independiente son 2 partidos (8 y 11). Las cifras medias dependen mucho de
  cuáles sean. El "otro estadio" (SNGS-187 a 200) es el partido 11: es un caso, no 14.
- ⚠️ **OSNet fútbol** se entrenó con recortes de SoccerNet de partidos que no conocemos. Por eso se da también OSNet
  deportes, que no usa SoccerNet.

### 4.6 Cuánto nos podemos fiar de cada cifra

Con pocos partidos, la media puede cambiar mucho según cuáles entren. Los clips de un partido no son independientes,
así que los intervalos de confianza hay que calcularlos **remuestreando partidos**, no clips. Con 2 o 3 partidos
ese intervalo no significa nada, así que se dan **los resultados de cada partido por separado**
(`outputs/metodologia_intervalos.csv`). Si los partidos dicen lo mismo, la conclusión es más sólida; si no, se dice.

**Resultados por partido del test final** (`outputs/metodologia_intervalos.csv`; el partido 7 es el mismo con que
decidimos, los partidos 8 y 11 son independientes):

| Medida | Partido 8 (19 clips) | Partido 11 (14 clips, pista de atletismo) | Partido 7 (6 clips, **contaminado**) |
|---|---|---|---|
| Posición, modelo de E9 → modelo de E18 | 1,47 → **0,96 m** | 4,45 → **2,21 m** | 1,43 → 0,80 m |
| Seguimiento bien: solo el tracker | 27,8 % | 43,3 % | 37,9 % |
| Seguimiento bien: ResNet + color, prudente | 26,9 % | 45,2 % | 39,2 % |
| Seguimiento bien: **OSNet fútbol, ajustado** | **34,5 %** | 36,6 % | **52,4 %** |
| Seguimiento de otro jugador: ResNet → OSNet | 4,0 → 3,3 % | 8,2 → 2,2 % | 7,0 → 9,9 % |

**Lo que se aprende al separar por partido:**
- ✅ **El modelo de puntos mejora en los tres partidos** (también en los dos independientes). Esa conclusión es sólida.
- ⚠️ **La ventaja de OSNet en el seguimiento depende del partido**: +7 puntos frente al tracker en el partido 8,
  −7 en el 11 y **+14,5 en el 7, el partido con el que se ajustó**. La media de los 39 clips (38,0 % frente a 34,9 %)
  estaba inflada por ese partido. Es exactamente el sobreajuste a la validación de la sección 4.3, visto con datos.
- ✅ Lo que sí se mantiene en los dos partidos independientes: **OSNet da menos veces la posición de otro jugador**
  que la ResNet (3,3 % frente a 4,0 % y 2,2 % frente a 8,2 %).

### 4.7 Protocolo corregido

**🔀 Decisión: repetir las decisiones con más partidos y medir una sola vez en partidos que nadie ha tocado.**

```mermaid
flowchart LR
    subgraph E["Entrenar"]
        T1["split train<br/>3 partidos"]
    end
    subgraph D["DECIDIR (4 partidos)"]
        D1["split validation<br/>3 partidos, 58 clips"]
        D2["SNGS-116 a 125<br/>partido 7"]
    end
    subgraph M["MEDIR una vez (2 partidos)"]
        M1["test independiente<br/>partidos 8 y 11, 33 clips"]
    end
    T1 -->|"modelo de puntos de E9"| D
    D -->|"re-ID, seguidor, tau,<br/>dorsales: se eligen aquí"| C["Configuración<br/>congelada y apuntada"]
    C --> M
    X["6 clips de test<br/>del partido 7"] -.->|"se informan aparte,<br/>no cuentan"| M
```

- **Decidir** con el split *validation* de SoccerNet (3 partidos) + el partido 7: 4 partidos en vez de 1. Para que
  las posiciones sean de partidos no vistos, en este conjunto se usa el modelo de puntos de E9 (entrenado solo con el
  split train).
- Se repiten con él la prueba 1 de re-ID, la prueba 2 y el ajuste del seguidor. Si sale lo mismo que con el
  partido 7, la decisión era sólida; si no, se cambia.
- **Medir** una sola vez, al final, en el **test independiente** (partidos 8 y 11): con el modelo de puntos de E18
  (que no ha visto esos partidos) y la configuración congelada. Resultados por partido.
- **Contradicción a reconocer:** el modelo de puntos de E18 se entrenó con el split validation, que ahora usamos para
  decidir. Por eso en "decidir" se usa el de E9, y el de E18 solo se mide en el test independiente.
- Las cifras anteriores (E11, E15, E18) se mantienen en la bitácora tal como salieron, con esta advertencia.

Comandos (en `tools/`, todos aceptan `--conjunto decidir` o `--conjunto test_independiente`):
`evaluar_soccernet.py --conjunto decidir --modelo_campo models/puntos_congelado.pt --sin_reid` ·
`comparar_reid.py --conjunto decidir --etiqueta decidir [--seguimiento]` ·
`ajustar_seguidor.py --conjunto decidir --etiqueta decidir`.

---

## 5. Registro de decisiones

| # | Decisión | Alternativa descartada | Por qué | Evidencia |
|---|---|---|---|---|
| D1 | Partir de modelos de Roboflow (transfer learning) | Entrenar desde cero | Sin datos ni GPU para ello; reentrenar solo lo que se mida que falla | E1, E9 |
| D2 | Confianza ≥ 0,5 + RANSAC + reutilizar H ≤ 1 s | Todos los puntos, como la demo | Un punto inventado deforma el campo | 0,25 frente a 9,9 m |
| D3 | Galería de 5 huellas y τ por FAR/FRR | Un solo recorte, umbral a ojo | Método de la práctica de reconocimiento facial | `reid_umbral.png` |
| D4 | Añadir color del torso a la ResNet | Solo ResNet | Error del 21 al 1 % | E3 |
| D5 | K-Means propone, KNN (k = 5) decide | Solo K-Means | Estable y medible; 99-100 % | `equipos_comparacion.png` |
| D6 | Evaluar fuera del clip de desarrollo | Dar por bueno el clip de desarrollo | Los números de desarrollo están a nuestro favor | E6 |
| D7 | SoccerNet con validación y test separados | Revisar a ojo | Verdad independiente y sin hacernos trampas | E7 |
| D8 | Diagnosticar antes de cambiar | Probar arreglos al azar | Cada causa tiene un arreglo distinto | E8 |
| D9 | Reentrenar el modelo de puntos con etiquetas automáticas | Etiquetar a mano | La verdad de SoccerNet da la homografía real | 7,80 → 1,14 m |
| D10 | Backbone congelado | Fine-tuning completo (más mAP) | Menos error en metros en clips no vistos | 1,14 frente a 1,26 m |
| D11 | Mínimo 4 inliers | 6 inliers | Cobertura del 89 % frente al 59 % | E9 |
| D12 | Seguidor prudente | Recuperar siempre al más parecido | Otro jugador del 37,6 % al 4,3 % | `seguidor_modos.png` |
| D13 | Test final una sola vez + métrica oficial | Seguir midiendo en validación | Número honesto y comparable | E11 |
| D14 | `--campo` con áreas fijas | Suponer siempre 105 × 68 | Hasta 4 m de error con otra medida | `medidas_campo.png` |
| D15 | Suavizado de 1 s (Alex) | 0,4 s | El ruido llevaba la velocidad máxima al tope | `suavizado.png` |
| D16 | Ninguna imagen de SoccerNet en el repositorio; historial limpiado | Publicar la guía con fotogramas | Cumplir su acuerdo de uso | — |
| D17 | Demo en tres partes | Solo un vídeo de 15 min | Hoy el vídeo largo fallaría; hay que enseñar lo que sí funciona | E14 |
| D18 | OSNet (propuesta del profesor); fútbol y deportes sin color | Seguir con ResNet + color | 48,9 → 87,5 % entre compañeros; seguidor 42,4 % bien / 4,5 % otro | `reid_prueba1.png`, `reid_prueba2.png` |
| D18b | Ajustar tau y reglas del seguidor con el seguidor entero | Usar el tau de la prueba 1 | El tau de reconocer no es el de seguir: el prudente quedaba por debajo del tracker solo | E15 |
| D18c | Con OSNet fútbol: tau 0,558, sin límite de tiempo perdido, sin confiar en el tracker; por defecto en `main.py` | Seguidor prudente (0,5 s) | Criterio fijado antes: más tiempo bien con menos de un 5 % de otro → 41,2 % / 4,7 % en validación; **38,0 % / 3,9 % en el test final** (antes 35,3 % / 6,0 %) | `ajuste_seguidor.png`, `test_final_reid.png` |
| D19 | Leer dorsales y usarlos para recuperar al jugador | Solo apariencia | Única señal que separa compañeros tras un corte | E16 |
| D20 | Detectar cortes y descartar planos no tácticos | Tratar el vídeo como un plano | El tracker mezclaría personas entre planos | E17 |
| D21 | Reentrenar con train + validation, nunca con test | Reentrenar con el test | El test tiene que seguir sin verse | E18 |
| D21b | El modelo con más estadios pasa a ser el de por defecto | Mantener el de E9 | Validación: 1,18 → 0,80 m (9 de 10 clips); test, otro estadio: 4,44 → 2,22 m | `mas_estadios.png` |
| D22 | Separar por partido: decidir con 4 partidos (validation + partido 7) y medir una vez con los partidos 8 y 11 | Seguir con la división por clips | La validación era 1 solo partido y 6 clips del test eran de ese partido | Sección 4.5 |
| D24 | Color del torso solo con tono y saturación (`hs`) | HSV con brillo; corrección de luz con el césped | Peor partido de decidir: 92,5 % frente a 86,2 % y 81,7 %; la corrección de luz rompía dos partidos | E19, `color_equipos.png` |
| D25 | OSNet deportes sin color, tau 0,719, recuperar hasta 0,5 s, confiar en el tracker (sustituye a D18c) | Sin límite de tiempo perdido (D18c); OSNet fútbol | Ajuste con 4 partidos y el criterio fijado: 39,7 % bien / 4,4 % otro; empate con OSNet fútbol → OSNet deportes | E15 |
| D26 | Tracker McByte (compensa el movimiento de la cámara) en vez de ByteTrack | BoT-SORT, C-BIoU, OC-SORT, ByteTrack con más memoria | 68 clips de decidir con el criterio fijado: 44,8 % bien / 4,4 % otro (antes 39,7 / 4,4), mejor en 4 de 4 partidos; cambios de número 7,55 → 3,93 | E20 |
| D27 | Seguidor con McByte: tau 0,562, recuperar hasta 2 s, confiar en el tracker (sustituye a D25 con McByte) | Las reglas de D25 (tau 0,719, 0,5 s); tau 0,625 con 0,5 s (más prudente) | Reajuste en decidir con el mismo criterio: 46,3 % bien / 4,8 % otro frente a 44,8 / 4,4 | E20 |
| D28 | Unir trozos de cada jugador en todo el clip: tau 0,35, hueco ≤ 3 s | Unir más (tau 0,45-0,65: hasta 57 % bien pero 7-10 % de otro); no unir | Decidir, criterio fijado: 48,1 % bien / 4,8 % otro (antes 46,3 / 4,8), 96 % de uniones bien, 4 de 4 partidos | E21 |
| D29 | Umbral de cortes: se mantiene 0,35 | 0,159 (elegido en decidir sin margen) | En el test, 0,159 dio 14 cortes falsos (precisión 68 %); con 0,35, 0 falsos. Un corte no detectado apenas hace daño | E24 |
| D23 | Aparcar los dorsales; priorizar tracker (#16) y asociación global de trozos con reglas | Entrenar y evaluar ya el lector | Beneficio dudoso (dorsal poco visible, trozos cortos) y poco tiempo; el código queda listo con un criterio de aceptación fijado | E16 |

## 6. Lo que no hemos logrado (todavía)

| Qué | Cifra | Por qué | Qué lo ataca |
|---|---|---|---|
| Seguir a un jugador todo el tiempo | Decidir (4 partidos): 48,1 % bien (al principio 39,7 %) | Solo se unen ~6 de ~80 cortes por clip: la apariencia no distingue bien a compañeros con la misma camiseta | Dorsales (E16) u otra pista que no sea la apariencia |
| Generalizar a todos los estadios | 2,2 m en el estadio con pista de atletismo (antes 4,4 m; el resto 0,9 m) | El modelo de puntos aún vio pocos estadios así | Más datos de otras ligas; usar también las líneas del campo |
| Re-identificación en ese estadio | 40,4 % frente a 46,7 % del tracker solo | Causa abierta: no es la posición (E18); quizá la imagen o el tau | Dorsales (E16); estudiarlo sin usar el test |
| Métrica oficial completa | GS-HOTA 14,5 en la medición final (base 22,3); 31,2 sin dorsal | No leemos dorsales | E16, E22 |
| Sentido de ataque sin portero | 28 de 39 | Por el centro del equipo es poco fiable | Se puede forzar a mano |
| Detectar a todos | 72-88 % de las personas | El detector de jugadores no se ha reentrenado | Trabajo futuro |
| Tiempo real | ~4,5 min por 30 s | Modelos grandes en una GPU de portátil | Trabajo futuro |
| Medida del campo automática | Hay que darla con `--campo` | — | Trabajo futuro |

## 7. Cómo reproducir cada evidencia

| Evidencia | Comando | Resultado en |
|---|---|---|
| Sistema completo en un clip | `python main.py --video data/clips/2e57b9_0.mp4 --track_id 7` | `outputs/2e57b9_0/` |
| Evaluación con SoccerNet | `python tools/evaluar_soccernet.py --n 10` | `outputs/soccernet_resultados*.csv` |
| Error de la homografía por modelo | `python tools/evaluar_homografia.py --modelos ...` | consola + caché `puntos_*.npz` |
| Todo con otro modelo de puntos | `python tools/recalcular_con_modelo.py --modelo models/puntos_congelado.pt` | `outputs/puntos_congelado_mi4/` |
| Etiquetas y reentrenamiento | `python tools/etiquetas_puntos_soccernet.py [--split train valid]` · `python tools/entrenar_puntos.py --congelar [--nombre congelado_v2]` | `data/puntos_campo/`, `models/` |
| Test final | `python tools/evaluar_soccernet.py --saltar 10` | `outputs/soccernet_resultados_desde10.csv` |
| GS-HOTA | `python tools/gs_hota.py --base ... --etiqueta ...` | `outputs/gsr/*_gs_hota.csv` |
| Comparar modelos de re-ID | `python tools/comparar_reid.py [--seguimiento]` | `outputs/reid/` |
| Dorsales | `recortes_dorsales.py` · `entrenar_dorsales.py` · `evaluar_dorsales.py` | `data/dorsales/`, `models/dorsales.pt` |
| Ajustar el seguidor | `python tools/ajustar_seguidor.py` | `outputs/reid/ajuste_osnet_soccernet.csv` |
| Test final con OSNet | `python tools/evaluar_soccernet.py --saltar 10 --reid osnet_soccernet` | `outputs/soccernet_resultados_desde10_osnet_soccernet.csv` |
| Partidos de cada conjunto e intervalos de confianza | `python tools/comprobar_metodologia.py` | `outputs/metodologia_*.csv` |
| Curvas de entrenamiento | `runs/puntos/<modelo>/results.csv` (copiadas en `docs/datos/`) | `figuras/curvas_entrenamiento.png` |
| Color del torso para los equipos | `python tools/comparar_color_equipos.py` | `outputs/color_equipos_por_*.csv` |
| Comparar trackers | `python tools/comparar_trackers.py --detectar` · `--huellas` · (sin nada) | `outputs/trackers/` |
| Unir trozos de cada jugador | `python tools/ajustar_union.py` | `outputs/reid/mcbyte/union*.csv` |
| Validación cruzada por partidos (D26, D28) | `python tools/validacion_cruzada_partidos.py` | `docs/datos/logo_decisiones.csv` |
| Vídeo largo para la demo (clips de un partido unidos) | `python tools/unir_clips.py --partido 8` | `data/videos/` (no se sube) |
| Umbral de cortes de cámara | `python tools/ajustar_cortes.py` · `--medir UMBRAL` | `outputs/cortes_distancias_*.csv` |
| Pruebas automáticas | `python -m pytest -q tests` | 76 pruebas |
| Vídeo de una sola cámara y revisión de la re-ID (E26) | `tools/explorar_soccernet_raw.py` · `main.py --recuperar` · `tools/revisar_reid.py --video_control` | `data/videos/`, `outputs/<vídeo>/revision_reid*` (no se suben) |
| Demo de la presentación | ver `docs/guia_demo.md` | `outputs/2e57b9_0/` |
| Gráficas de esta bitácora | `python tools/figuras_bitacora.py` | `docs/figuras/` |
