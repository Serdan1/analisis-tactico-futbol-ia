# Memoria final · El proyecto explicado con el temario del curso

> **Qué es este documento.** La explicación de **todo lo que hemos usado** en la parte de visión del proyecto
> (vídeo → posiciones del jugador), ordenada por los temas de la asignatura: Machine Learning (temas 1-5) y Redes
> neuronales y aprendizaje profundo (temas 1-7). De cada cosa se cuenta **qué es**, **para qué sirve**, **cómo la
> usamos**, **qué nos aportó** (con su número) y, si la descartamos, **por qué**.
>
> La historia, en orden y con todas las pruebas, está en la [`bitacora.md`](bitacora.md) (etapas E1-E22 y decisiones
> D1-D28). Aquí se cita como "E15" o "D26". Las cifras frente al estado del arte, en
> [`memoria_evaluacion.md`](memoria_evaluacion.md).
>
> Por el acuerdo de uso de SoccerNet, aquí no hay imágenes de sus vídeos: solo gráficas de nuestros números.

**Leyenda:** ✅ usado · ❌ probado y descartado · ➖ no aplicado (y se explica por qué) · 🔀 decisión · ⚠️ con límites

## Índice

0. [El proyecto en una página](#0-el-proyecto-en-una-página)
1. [El sistema y dónde está cada tema](#1-el-sistema-y-dónde-está-cada-tema)
2. [Mapa del temario en el proyecto](#2-mapa-del-temario-en-el-proyecto)
3. [Machine Learning](#3-machine-learning)
   - [3.1 Tema 1 · Regresión: errores, residuos y ajuste](#31-tema-1--regresión-errores-residuos-y-ajuste)
   - [3.2 Tema 2 · Clasificación: KNN, umbral y los dos errores](#32-tema-2--clasificación-knn-umbral-y-los-dos-errores)
   - [3.3 Tema 3 · Árboles y Random Forest](#33-tema-3--árboles-y-random-forest)
   - [3.4 Tema 4 · Regularización, norma L2, márgenes y escalado](#34-tema-4--regularización-norma-l2-márgenes-y-escalado)
   - [3.5 Tema 5 · Generalización y selección de modelos](#35-tema-5--generalización-y-selección-de-modelos)
4. [Redes neuronales y aprendizaje profundo](#4-redes-neuronales-y-aprendizaje-profundo)
   - [4.1 Temas 1-2 · Neuronas, activaciones, salidas y pérdidas](#41-temas-1-2--neuronas-activaciones-salidas-y-pérdidas)
   - [4.2 Tema 3 · Entrenar en código](#42-tema-3--entrenar-en-código)
   - [4.3 Tema 4 · Redes convolucionales](#43-tema-4--redes-convolucionales)
   - [4.4 Tema 5 · Transfer learning y representation learning](#44-tema-5--transfer-learning-y-representation-learning)
   - [4.5 Tema 7 · Transformers, modelos fundacionales y LLM](#45-tema-7--transformers-modelos-fundacionales-y-llm)
   - [4.6 Tema 6 · Voz](#46-tema-6--voz)
5. [Lo que no estaba en el temario y nos hizo falta](#5-lo-que-no-estaba-en-el-temario-y-nos-hizo-falta)
6. [Diccionario de números](#6-diccionario-de-números)
7. [Los resultados finales, número a número](#7-los-resultados-finales-número-a-número)
8. [Qué probamos y descartamos](#8-qué-probamos-y-descartamos)
9. [Límites y trabajo futuro](#9-límites-y-trabajo-futuro)
10. [Preguntas probables en la defensa](#10-preguntas-probables-en-la-defensa)

---

## 0. El proyecto en una página

**El problema.** De un vídeo de televisión de un partido, sacar **dónde está un jugador en el campo, en metros, en
cada momento**. Con eso, Alex calcula distancias, velocidades, sprints y zonas, y Pablo redacta un informe con un
modelo de lenguaje.

**Por qué es difícil.** La cámara gira y hace zoom, los jugadores se tapan, los del mismo equipo visten igual y cada
estadio es distinto.

```mermaid
flowchart TB
    V["🎥 Vídeo"] --> D["¿Dónde hay personas?<br/>(detectar)"]
    V --> C["¿Dónde está el campo<br/>en la imagen?<br/>(puntos del campo)"]
    D --> S["¿Quién es quién de un<br/>fotograma al siguiente?<br/>(seguir)"]
    S --> R["¿Sigue siendo él<br/>cuando se pierde?<br/>(re-identificar)"]
    C --> M["Píxeles → metros<br/>(homografía)"]
    R --> P["📍 posiciones.csv"]
    M --> P
    P --> A["Métricas (Alex)"] --> I["Informe con LLM (Pablo)"]
```

**El resultado final**, medido **una sola vez** en dos partidos que no se usaron para decidir nada (E22):

| Qué | Cifra | Qué significa |
|---|---|---|
| Error mediano de posición | **1,65 m** (0,95 m y 2,21 m según el partido) | La mitad de las posiciones están a menos de 1,65 m de la real |
| Seguir a un jugador: tiempo con su posición correcta | **45,5 %** (antes 37,3 %) | De cada 100 fotogramas en que está detectado, en 45 damos su posición |
| Seguir a un jugador: tiempo con la posición de otro | **4,8 %** (antes 2,9 %) | En 5 de cada 100 damos la de otra persona (el error que más daño hace) |
| Precisión | **90,5 %** | Cuando damos una posición, 9 de cada 10 veces es la suya |
| Equipos bien separados | **99,0 %** | Casi nunca confundimos de qué equipo es un jugador |
| Métrica oficial GS-HOTA (sin contar el dorsal) | **31,2** (antes 21,4) | Mide a la vez encontrar a todos (< 5 m) y mantenerles el número |

**Las seis ideas del curso que más nos han servido:**

1. **Transfer learning (RN, Tema 5).** Todo parte de redes ya entrenadas. Solo reentrenamos lo que medimos que fallaba
   (el modelo de puntos del campo), con el backbone congelado: 7,80 → 1,14 m de error.
2. **La métrica depende del objetivo (ML, Tema 5).** El mAP de la validación de YOLO elegía un modelo; el error en
   metros en partidos nuevos, otro. Elegimos por lo segundo, que es lo que importa.
3. **Separar por grupos (ML, Tema 5).** Los clips de un mismo partido no son independientes: separamos por partido,
   como el curso separa por paciente.
4. **El umbral es un compromiso entre dos errores (ML, Tema 2; RN, Tema 5).** Dar la posición de otro jugador es peor
   que no dar nada: fijamos antes de mirar un máximo del 5 % de ese error y, dentro de eso, buscamos el máximo
   tiempo bien.
5. **Una galería con un umbral, como el reconocimiento facial (RN, Tema 5).** Así seguimos a un jugador cuando el
   tracker le cambia el número.
6. **Elegir con validación, medir una vez en el test (ML, Tema 5).** El test se miró varias veces al principio: lo
   reconocimos, apuntamos cada mirada y la medición final se hizo una sola vez con todo congelado.

---

## 1. El sistema y dónde está cada tema

```mermaid
flowchart TB
    V["🎥 Vídeo de TV"] --> Y["Detector YOLOv8x<br/>(CNN preentrenada)"]:::rn
    V --> K["Puntos del campo<br/>YOLOv8x-pose REENTRENADO<br/>(backbone congelado)"]:::rn
    K --> H["Homografía + RANSAC<br/>píxeles → metros"]:::ml
    Y --> T["Tracker McByte<br/>Kalman + IoU + movimiento de cámara"]:::cv
    T --> O["Huellas OSNet (512 números)<br/>por cada persona"]:::rn
    O --> U["Unir trozos del mismo jugador<br/>umbral τ = 0,35"]:::ml
    U --> EQ["Equipos<br/>K-Means propone → KNN decide"]:::ml
    U --> SG["Seguidor: galería + τ = 0,562<br/>+ reglas físicas"]:::rn
    H --> SG
    SG --> P["📍 posiciones.csv"]
    P --> AL["Métricas de Alex<br/>suavizado = regresión local"]:::ml
    AL --> LL["Informe de Pablo<br/>LLM Llama 3.1"]:::rn
    classDef ml fill:#e3f0ff,stroke:#257de0,color:#191919
    classDef rn fill:#fff0e6,stroke:#f47230,color:#191919
    classDef cv fill:#f0f0f0,stroke:#8a8a8a,color:#191919
```

*Azul: técnicas de Machine Learning (temario de ML). Naranja: redes neuronales (temario de RN). Gris: visión por
computador clásica, que no estaba en el temario (sección 5).*

| Fase | Entra | Sale | Modelo o técnica | Temas |
|---|---|---|---|---|
| 1 · vídeo | Fotogramas | Cajas de personas con número de track; posición en metros | YOLOv8x, YOLOv8x-pose, homografía, McByte | RN 3, 4, 5 · ML 1, 5 |
| 2 · huellas | Recortes de cada persona | Un vector de 512 números por recorte (+128 de color) | OSNet (CNN de re-identificación) | RN 4, 5 |
| — · unir trozos | Tracks y huellas | Tracks unidos (mismo número para el mismo jugador) | Umbral sobre distancias + reglas | ML 2, 5 |
| 3 · equipos | Color del torso | Equipo de cada persona y sentido de ataque | K-Means + KNN | ML 2, 4 |
| 5 · jugador | El jugador elegido | Su posición en cada fotograma | Galería + umbral τ (como el reconocimiento facial) | RN 5 · ML 2 |
| 6 · métricas (Alex) | `posiciones.csv` | Distancia, velocidades, sprints, zonas | Savitzky-Golay (regresión local) | ML 1 |
| 7 · informe (Pablo) | `metricas.json` | Informe en texto | LLM con un prompt con reglas | RN 7 |

---

## 2. Mapa del temario en el proyecto

**Machine Learning**

| Tema | Concepto del curso | Dónde aparece en el proyecto | Estado |
|---|---|---|---|
| 1 | Residuo, MAE, MSE/RMSE | Error de posición en metros; por qué damos la **mediana** y el p95 | ✅ 3.1 |
| 1 | Ajustar un modelo minimizando un error | La homografía se ajusta por mínimos cuadrados; RANSAC aparta los puntos malos | ✅ 3.1 |
| 1 | Descenso de gradiente y tasa de aprendizaje η | Entrenamiento del modelo de puntos (AdamW, η ≈ 0,002) | ✅ 4.2 |
| 1 | Interpolar frente a extrapolar | El estadio con pista de atletismo (4,4 m de error): fuera de lo visto | ✅ 3.1 |
| 1 | Correlación no implica causalidad | La hipótesis de E15 (correlación −0,48) que E18 tumbó | ✅ 3.1 |
| 2 | KNN, efecto de k, la escala decide el vecino | Equipos: KNN k = 5; el brillo del sol "pesaba" más que la camiseta (E19) | ✅ 3.2 |
| 2 | Regresión logística, sigmoide, umbral | Comparada con KNN para equipos; la sigmoide está en las salidas de YOLO | ✅ 3.2 |
| 2 | Matriz de confusión, precision, recall | Seguir a un jugador: bien = TP, de otro = FP, sin dato = FN | ✅ 3.2 |
| 3 | Árboles, Random Forest | No usados (los datos son imágenes); sí la idea de **votar** para agregar | ➖ 3.3 |
| 4 | Regularización L2 (λ) | Weight decay al entrenar; C de la regresión logística | ✅ 3.4 |
| 4 | Norma L2, escalado | Huellas de norma 1; normalizar la imagen con la media y desviación de ImageNet | ✅ 3.4 |
| 4 | SVM (margen), SVR (tubo ε), kernels | Analogías: `margen_cambio` del seguidor y el umbral de RANSAC; SVM no usado | ➖ 3.4 |
| 5 | Generalización, parámetros e hiperparámetros | Qué aprende cada modelo y qué fijamos nosotros | ✅ 3.5.1 |
| 5 | Entrenamiento, validación y prueba | Entrenar / decidir (4 partidos) / medir una vez (2 partidos) | ✅ 3.5.2 |
| 5 | Underfitting y overfitting | Curvas del modelo de puntos: congelado frente a completo | ✅ 3.5.3 |
| 5 | La métrica depende del objetivo | mAP frente a metros (D10); "otro jugador" frente a "sin dato" | ✅ 3.5.4 |
| 5 | Curva ROC y AUC | FAR/FRR para elegir τ (E3); AUC frente a compañero y frente a rival (E15) | ✅ 3.5.5 |
| 5 | Curva precision-recall, prevalencia, F1 | Barridos de τ; el azar (10,8 %) como referencia; por qué no elegimos por F1 | ✅ 3.5.6 |
| 5 | Cross-validation, Grouped CV (LOGO) | Separar por partido; validación cruzada dejando un partido fuera | ✅ 3.5.7 |
| 5 | Preprocesamiento, imputación | No imputamos posiciones: "sin dato" es honesto | ✅ 3.5.8 |
| 5 | Pipeline y data leakage | Ocho fugas posibles y cómo se evitó cada una | ✅ 3.5.9 |
| 5 | Remuestreo | No hay clases que equilibrar; sí remuestreo de partidos para la incertidumbre | ➖ 3.5.10 |
| 5 | Grid search y regla de selección | 24 + 16 combinaciones y 6 trackers con regla y desempates fijados antes | ✅ 3.5.11 |
| 5 | Cerrar decisiones, refit, evaluar una vez | Modelo v2 (train + validation) y medición final E22 | ✅ 3.5.12 |

**Redes neuronales y aprendizaje profundo**

| Tema | Concepto del curso | Dónde aparece en el proyecto | Estado |
|---|---|---|---|
| 1 | Neuronas, capas, activaciones (ReLU, sigmoide…) | ReLU en ResNet y OSNet, SiLU en YOLOv8, GELU en DINOv2 | ✅ 4.1 |
| 1 | Capa de salida según la tarea, softmax | Sigmoide (¿es jugador?), identidad (coordenadas), softmax (dorsales) | ✅ 4.1 |
| 2 | Pérdida, entropía cruzada, backpropagation | Pérdidas de YOLO-pose (pose_loss, kobj_loss); el backbone congelado no recibe gradiente | ✅ 4.1 |
| 3 | Batch, epoch, iteration, batch size y memoria | Lote 8 por los 4 GB de la GPU; 30 épocas; acumular gradientes | ✅ 4.2 |
| 3 | SGD, momentum, Adam | AdamW en YOLO y en el lector de dorsales | ✅ 4.2 |
| 3 | Evaluar con parámetros fijos, checkpoint, early stopping | `model.eval()`, `torch.no_grad()`, `best.pt`, `patience = 8` | ✅ 4.2 |
| 4 | Convolución, stride, receptive field, pooling, GAP | YOLOv8 (3 escalas), ResNet-18 (GAP → 512), OSNet (varios receptive fields) | ✅ 4.3 |
| 4 | Equivariance frente a invariance | Por qué NO volteamos las imágenes al entrenar | ✅ 4.3 |
| 5 | Pretraining, feature extraction, fine-tuning | Modelo de puntos: backbone congelado (D10); ResNet sin la fc | ✅ 4.4 |
| 5 | Embedding, PCA, similitud coseno | Huellas de 512; PCA de los equipos; distancia ≡ coseno | ✅ 4.4 |
| 5 | Face recognition: galería + umbral, "Unknown" | El seguidor del jugador, punto por punto | ✅ 4.4 |
| 5 | Grad-CAM | No usado; sería útil para ver en qué se fija OSNet | ➖ 4.4 |
| 6 | Voz, espectrogramas | No aplica: no usamos audio | ➖ 4.6 |
| 7 | Tokens, atención, Transformer | DINOv2 (ViT): la imagen troceada en 128 "tokens" | ✅ 4.5 |
| 7 | Modelo fundacional: prompt o fine-tuning | DINOv2 probado y descartado; Llama 3.1 con prompt para el informe | ✅/❌ 4.5 |
| 7 | CLIP zero-shot, RAG | No usados; el prompt de Pablo usa la misma idea que RAG (datos como "fuente única") | ➖ 4.5 |

---

## 3. Machine Learning

### 3.1 Tema 1 · Regresión: errores, residuos y ajuste

#### El error en metros es un residuo

**Qué es.** En el Tema 1, el residuo es la diferencia entre el valor real y el predicho: *e = y − ŷ*. Aquí
"predecimos" la posición de cada jugador en el campo y SoccerNet nos da la real. El residuo es una distancia en el
plano:

> error = √((x − x_real)² + (y − y_real)²) metros

**Para qué sirve.** Es la medida que de verdad importa: si la posición está mal, la distancia recorrida, las
velocidades y las entradas en el área de Alex salen mal aunque todo lo demás funcione.

**Cómo lo usamos.** Emparejamos cada caja nuestra con la persona real (sección 5), calculamos su error en cada
fotograma y resumimos cada clip con tres números:

| Resumen | Qué dice | En la medición final |
|---|---|---|
| **Mediana** | La mitad de los errores son menores que esto | 1,65 m (mediana de los 33 clips) |
| **p95** | El 95 % de los errores son menores que esto: mide los fallos grandes | De 1,94 m (SNGS-134) a 45,93 m (SNGS-143) |
| **% a menos de 1 m** | Cuántas posiciones son "muy buenas" | 34,6 % (media de los 33 clips) |

**Por qué la mediana y no la media (MAE) ni el MSE.** El Tema 1 explica que el MSE eleva los errores al cuadrado y
"castiga más los errores grandes", y el Tema 5 que la mediana "no la mueven los valores extremos". En nuestro caso
hay fotogramas con una homografía mala en los que un jugador aparece a 40 m de donde está (ese p95 de 45,93 m). Con
la media o el MSE, unos pocos fotogramas así decidirían la cifra del clip entero. La mediana dice cómo funciona el
sistema **normalmente**, y el p95 avisa de que **a veces** falla mucho. Por eso damos los dos.

#### La homografía es un modelo que se ajusta

**Qué es.** Una homografía es una función que lleva un punto de la imagen (píxeles) a un punto del campo (metros).
Tiene 8 números libres. Es la misma idea que la regresión del Tema 1: **un modelo con parámetros que se ajustan
para que el error sea pequeño**. Aquí los "datos" son los puntos del campo que vemos (esquinas, áreas, círculo…) y
sabemos dónde están en metros.

**Cómo se ajusta.** Con 4 puntos hay solución exacta; con más, OpenCV busca los 8 números que hacen más pequeño el
error de todos a la vez (mínimos cuadrados, como el MSE del Tema 1).

**El problema: un punto mal puesto lo estropea todo.** Igual que en regresión un valor atípico tira de la recta,
un punto del campo mal detectado deforma el campo entero. La demo de Roboflow usaba todos los puntos y tenía
**9,9 m** de error en los propios puntos del campo; nosotros, **0,25 m** (E2). La diferencia es RANSAC:

```mermaid
flowchart TB
    A["Puntos del campo detectados<br/>con confianza ≥ 0,5"] --> B["Elegir 4 al azar"]
    B --> C["Calcular la homografía<br/>con esos 4"]
    C --> D["¿Cuántos de los demás puntos<br/>caen a menos de 1 m<br/>de donde dice la homografía?<br/>(inliers)"]
    D --> E{"¿Es el mejor<br/>hasta ahora?"}
    E -->|"sí"| F["guardarlo"]
    E -->|"no"| G["descartarlo"]
    F --> H{"¿Más intentos?"}
    G --> H
    H -->|"sí"| B
    H -->|"no"| I["Reajustar con TODOS los inliers<br/>del mejor intento"]
    I --> J{"¿≥ 4 inliers y<br/>error ≤ 1,5 m?"}
    J -->|"sí"| K["✅ homografía válida"]
    J -->|"no"| L["⛔ sin posición en este fotograma<br/>(o la de hace ≤ 1 s)"]
```

**Qué nos aportó.** Con RANSAC, ningún jugador "fuera del campo" en el clip de desarrollo (antes, varios). Y un
aprendizaje importante (E8): RANSAC no ve un error **coherente**. Cuando el modelo de puntos colocaba *todos* los
puntos mal de la misma forma, RANSAC los daba por buenos y el error real era de **7,8 m**. Hizo falta una verdad
independiente (SoccerNet) para verlo.

#### Interpolar frente a extrapolar: el estadio con pista de atletismo

**Qué dice el curso.** Un modelo es fiable dentro del rango de datos con que se entrenó (interpolar); fuera de él
(extrapolar), puede fallar mucho.

**Qué nos pasó.** El modelo de puntos, entrenado con 3 partidos, daba 1,4 m en estadios parecidos y **4,4 m** en un
estadio con pista de atletismo y la cámara más baja (partido 11). Ese estadio estaba fuera de lo que había visto:
era extrapolar. La solución fue la del curso: **más variedad en los datos** de entrenamiento (E18, 3 partidos más),
y el error allí bajó a **2,2 m**. No llega al 0,9 m del resto porque sigue habiendo pocos estadios así.

#### Correlación no implica causalidad

**Qué dice el curso.** Que dos cosas varíen juntas no demuestra que una cause la otra.

**Qué nos pasó.** En E15 vimos que la ventaja de la re-identificación sobre el tracker era menor en los clips con
más error de posición (correlación −0,48). La explicación tentadora: "si la posición salta, el seguidor descarta al
propio jugador por la regla de los 10 m/s". En E18 **intervenimos**: con un modelo nuevo, el error de posición se
redujo a la mitad. Si la posición fuera la causa, la diferencia tendría que haber cambiado. **No cambió.** La
correlación era real, pero la causa era otra (sigue abierta). Lo dejamos escrito como hipótesis descartada.

#### Suavizar la trayectoria es una regresión local (parte de Alex)

La posición "tiembla" unos decímetros de un fotograma a otro, y al derivar para sacar la velocidad el temblor se
amplifica: con una ventana de 11 fotogramas, la velocidad máxima tocaba el tope de 36 km/h (ruido). Alex usa un
filtro **Savitzky-Golay**: en cada ventana de 25 fotogramas (1 s) ajusta **una parábola por mínimos cuadrados** (la
regresión del Tema 1, con *x* = tiempo) y se queda con su valor en el centro. Es regresión polinómica aplicada en
trozos. La ventana se eligió midiendo (D15).

#### Descenso de gradiente y tasa de aprendizaje

Al reentrenar el modelo de puntos del campo, la red ajusta sus pesos con el mismo procedimiento del Tema 1 (calcular
el gradiente del coste y dar un paso de tamaño η en sentido contrario), solo que con millones de parámetros y con
Adam en vez del descenso simple. Se explica en la sección 4.2.

### 3.2 Tema 2 · Clasificación: KNN, umbral y los dos errores

#### Separar los equipos con KNN

**Qué es.** KNN clasifica un ejemplo mirando las etiquetas de sus *k* vecinos más cercanos. No "aprende" pesos:
guarda los ejemplos y compara distancias.

**Para qué lo necesitamos.** Las métricas tácticas (último tercio, área rival) necesitan saber de qué equipo es cada
jugador y hacia dónde ataca.

**Cómo lo usamos** (E4, D5). En dos pasos, porque en cada vídeo los equipos visten distinto y no hay etiquetas:

```mermaid
flowchart TB
    A["Color del torso de cada recorte<br/>(histograma de 128 números)"] --> B["K-Means, 2 grupos<br/>NO supervisado:<br/>propone dos equipos"]
    B --> C["Se toman ~20 recortes<br/>seguros de cada grupo"]
    C --> D["KNN, k = 5<br/>SUPERVISADO con esos 40:<br/>clasifica todas las detecciones"]
    D --> E["Votación dentro de cada track<br/>(ventana de 1 s)"]
    E --> F["Equipo de cada jugador"]
```

Antes de elegir, comparamos clasificadores y huellas con 40 recortes etiquetados a mano en el clip de desarrollo:

![Separar equipos con 40 recortes etiquetados](figuras/equipos_comparacion.png)

- **KNN con k = 1 frente a k = 5.** El curso explica que *k* pequeño sigue el ruido y *k* mayor suaviza. Con la huella
  de la ResNet sola, k = 5 acierta más que k = 1 (0,987 frente a 0,978).
- **Regresión logística (C = 0,1 y C = 1)**, del mismo Tema 2 (C es la regularización del Tema 4): queda igual que
  KNN cuando se usa el color.
- **La huella importa más que el clasificador:** con solo la ResNet, 0,978-0,987; con el color de la camiseta,
  0,997-0,999. Elegimos KNN k = 5 con la huella completa.

**Qué nos aportó.** Es la parte que mejor generaliza: **99,0 %** en la medición final.

#### La escala decide quién es el vecino: sol y sombra (E19)

**Qué dice el curso.** En KNN, las distancias dependen de la escala de cada variable; si una variable tiene valores
mucho mayores, decide ella sola quién es el vecino (por eso se estandariza).

**Qué nos pasó.** El color del torso era un histograma de tono, saturación y **brillo** (HSV). En un partido con media
cancha al sol y media a la sombra, el brillo cambiaba mucho más entre sol y sombra que entre las dos camisetas: K-Means
separó **la luz**, no los equipos (clips al 51 %, como tirar una moneda). Era el problema del curso: una variable
"pesaba" demasiado en la distancia.

**Solución.** Quitar el brillo y quedarnos con tono y saturación (`hs`, 16 × 8 = 128 casillas). Probamos tres formas
con un criterio fijado antes (mejor acierto en el peor partido):

| Partido | `hsv` (con brillo) | **`hs`** (sin brillo) | `vonkries` (corrige la luz con el césped) |
|---|---|---|---|
| Peor partido | 86,2 % | **92,5 %** | 81,7 % |
| Media de los 4 | 96,1 % | **97,6 %** | 92,1 % |

`vonkries` era la idea más elegante y la que preferíamos, pero rompía dos partidos. **Fijar el criterio antes nos
impidió elegir por intuición** (D24).

#### El umbral τ convierte una distancia en una decisión

**Qué es.** En el Tema 2, la regresión logística da una probabilidad y un **umbral** la convierte en "sí" o "no"; el
curso insiste en que 0,5 no es obligatorio y en que mover el umbral cambia **qué tipo de error** se comete.

**Cómo lo usamos.** Para reconocer a un jugador comparamos su huella con la de un candidato: si la distancia es menor
que τ, "es él"; si no, "no es él".

| Si τ es… | Acepta… | Error que crece |
|---|---|---|
| Grande (permisivo) | A casi cualquiera parecido | **Falsa aceptación**: damos la posición de otro |
| Pequeño (exigente) | Solo a huellas casi idénticas | **Falso rechazo**: perdemos al jugador ("sin dato") |

En E3 elegimos el primer τ = 0,80 como en la práctica de reconocimiento facial: el que hace mínima la media de la tasa
de falsas aceptaciones (FAR) y la de falsos rechazos (FRR):

![Distancias y umbral](figuras/reid_umbral.png)

*Izquierda: distancias a la galería del mismo jugador (azul) y de los jugadores que pasan a 1-3 m de él (naranja), en
el clip de desarrollo con ResNet + color. Derecha: FAR y FRR según τ. En ese clip las dos montañas no se tocan y
cualquier τ entre ~0,73 y ~0,87 deja los dos errores casi a cero. Con más partidos y compañeros de la misma camiseta
no fue tan fácil: ver 3.5.5.*

Después, τ se volvió a elegir con más datos y con el sistema entero (D25, D27): **0,562** para seguir y **0,35** para
unir trozos.

#### La matriz de confusión del seguidor

**Qué es.** El Tema 2 cuenta los aciertos y los dos tipos de error en una tabla: verdaderos positivos (TP), falsos
positivos (FP), falsos negativos (FN) y verdaderos negativos (TN). De ahí salen la precision y el recall.

**Cómo encaja.** En cada fotograma en que el jugador está detectado, el seguidor hace una de tres cosas:

```mermaid
flowchart LR
    F["Fotograma en que el<br/>jugador está detectado"] --> Q{"¿Qué posición damos?"}
    Q -->|"la suya"| TP["✅ BIEN<br/>verdadero positivo"]
    Q -->|"la de otra persona"| FP["❌ DE OTRO<br/>falso positivo"]
    Q -->|"ninguna"| FN["⬜ SIN DATO<br/>falso negativo"]
    TP --> R["recall = bien / (bien + otro + sin dato)<br/>= nuestro '% bien'"]
    TP --> P["precision = bien / (bien + otro)<br/>= nuestra 'precisión'"]
    FP --> P
    FN --> R
```

- Nuestro **"% bien"** es exactamente el **recall** del curso.
- Nuestra **"precisión"** es la **precision** del curso.
- **No hay verdaderos negativos útiles**: "no dar posición cuando el jugador no está" pasa en casi todos los
  fotogramas de casi todas las personas. Por eso no usamos accuracy ni la curva ROC para esto, y sí precision y
  recall (el Tema 5 dice que la curva PR es mejor cuando los negativos dominan; ver 3.5.6).

![Qué damos en cada fotograma](figuras/cada_fotograma.png)

*Medición final por partido: azul = bien, rojo = de otro, gris = sin dato.*

#### "El mismo accuracy puede ocultar errores distintos"

El curso lo enseña con dos modelos de igual accuracy y errores distintos. A nosotros nos pasó en E10: el seguidor
"normal" con la ResNet seguía bien al jugador un tiempo parecido al prudente, pero daba la posición **de otro jugador
el 37,6 % del tiempo**. Mirando solo el tiempo bien, habría parecido bueno. Por eso **siempre damos los dos números**
(bien y de otro) y la precisión.

### 3.3 Tema 3 · Árboles y Random Forest

**➖ No los usamos como modelo, y no es un olvido.** Árboles y bosques trabajan bien con datos en tabla (columnas
con significado: edad, precio…). Nuestros datos son **imágenes**: los "rasgos" útiles (bordes, formas, colores) no
están en columnas, hay que aprenderlos, y eso es lo que hacen las redes convolucionales (sección 4.3). Las pocas
decisiones tabulares que tenemos (¿corte de cámara?, ¿plano táctico?) dependen de uno o dos números y las resuelve un
umbral fijado con datos.

**✅ Sí usamos la idea de agregar votos**, que es la que hace fuerte a un Random Forest (muchos votos ruidosos dan
una decisión estable):

| Dónde | Qué vota | Por qué |
|---|---|---|
| Equipos | El equipo de un track es la mayoría de sus fotogramas en una ventana de 1 s | Un fotograma suelto (un cruce, una sombra) no cambia el equipo |
| Dorsales (preparado, D23) | Un track solo tiene dorsal con ≥ 3 votos y ≥ 60 % para el ganador | Las lecturas sueltas tienen ruido |
| Sentido de ataque | Solo se fía del portero si se ha visto ≥ 25 veces | Un "portero" visto 3 veces era otro jugador |

Y usamos **remuestreo con reemplazo** (el bootstrap del Random Forest), pero para otra cosa: estimar la incertidumbre
de una cifra remuestreando partidos (sección 3.5.10).

### 3.4 Tema 4 · Regularización, norma L2, márgenes y escalado

#### Regularización L2: pesos pequeños

**Qué es.** El Tema 4 añade al coste un término λ‖w‖² que castiga los pesos grandes; así el modelo no se ajusta a
detalles del entrenamiento que no se repiten.

**Dónde está.**
- **Al reentrenar el modelo de puntos**, Ultralytics usa por defecto un *weight decay* de 0,0005: la misma
  penalización L2 aplicada a los pesos de la red.
- **En el lector de dorsales** (preparado, D23): AdamW con *weight decay* 0,0001.
- **En la regresión logística** de los equipos: C = 0,1 y C = 1. En scikit-learn, C es lo contrario de λ (C = 1/λ):
  C pequeño = más regularización. Con 40 ejemplos, los dos dieron lo mismo (3.2).

Además usamos otra forma de regularizar que el curso trata en redes: **congelar el backbone** (4.4). Menos parámetros
que se pueden mover es menos capacidad para memorizar.

#### La norma L2 y por qué normalizamos las huellas

**Qué es.** La norma L2 de un vector es su longitud: ‖a‖ = √(Σ aᵢ²).

**Cómo lo usamos.** Cada huella (512 números) se divide por su norma para que mida 1. Así, la distancia entre dos
huellas depende **solo del ángulo** entre ellas, que es justo lo que mide la similitud coseno del Tema 5 de RN:

> si ‖a‖ = ‖b‖ = 1, entonces distancia² = 2 − 2 · cos(a, b)

Nuestros umbrales en distancia se traducen así a similitud coseno (útil para compararlos con los del curso, que
usaba τ = 0,555 en coseno para reconocer caras):

| Umbral en distancia | Equivale a coseno ≥ | Dónde |
|---|---|---|
| 0,80 | 0,68 | Primer seguidor, ResNet + color (E3) |
| 0,719 | 0,74 | Seguidor con ByteTrack (D25) |
| **0,562** | **0,84** | Seguidor final con McByte (D27) |
| **0,35** | **0,94** | Unir trozos (D28): solo huellas casi idénticas |

#### Escalado: la imagen en el "idioma" de la red

**Qué dice el curso.** Estandarizar es restar la media y dividir por la desviación, **con los valores aprendidos en
el entrenamiento**, para que los datos nuevos lleguen "en el mismo idioma".

**Cómo lo usamos.** Antes de pasar un recorte a la ResNet-18 o a DINOv2, cada canal de color se transforma como
(x − μ) / σ con μ = (0,485; 0,456; 0,406) y σ = (0,229; 0,224; 0,225): **la media y la desviación de ImageNet**, los
datos con que esas redes se entrenaron. Es exactamente la regla del Tema 5 de ML: la "regla de traducción" la fija
el entrenamiento y se aplica igual a todo lo nuevo.

#### Márgenes y tubos: dos analogías con SVM y SVR

**➖ No usamos SVM ni SVR**, pero dos ideas suyas aparecen:

- **Margen (SVM).** En un cruce entre dos jugadores, el seguidor solo cambia de número si el otro es **claramente**
  más parecido: su distancia tiene que ganar por un margen (`margen_cambio` = 0,21 con τ = 0,562). Como el margen de
  la SVM, evita decidir por diferencias mínimas que pueden ser ruido.
- **Tubo de tolerancia (SVR).** La SVR no castiga los errores dentro de un tubo de anchura ε. RANSAC hace algo
  parecido: un punto del campo a menos de 1 m de donde lo pone la homografía cuenta como bueno (dentro del tubo); más
  lejos, se aparta. Y el seguidor acepta candidatos a los que el jugador ha podido llegar a 10 m/s **más 3 m de
  margen**.

**Kernels:** ➖ no usados. Las redes ya construyen la representación (Tema 5 de RN), que es lo que en SVM hace el
kernel.

### 3.5 Tema 5 · Generalización y selección de modelos

Este es el tema que más ha cambiado el proyecto. Su pregunta guía es la nuestra: *¿cómo escogemos un modelo y sus
hiperparámetros sin confundir el rendimiento que vemos mientras desarrollamos con su capacidad de generalizar?*
Nuestra respuesta, en una imagen:

```mermaid
flowchart LR
    subgraph ENT["1 · ENTRENAR (parámetros)"]
        T1["split train de SoccerNet<br/>57 clips · 3 partidos"]
    end
    subgraph DES["2 · DECIDIR (hiperparámetros, umbrales, modelos)"]
        D1["split validation<br/>58 clips · 3 partidos"]
        D2["partido 7<br/>10 clips"]
    end
    subgraph TES["4 · MEDIR una sola vez"]
        M1["partidos 8 y 11<br/>33 clips"]
    end
    T1 -->|"modelo de puntos v1"| DES
    DES -->|"regla fijada antes:<br/>arg max con desempates"| C["Configuración<br/>congelada y apuntada"]
    T1 & D1 -->|"3 · REFIT: mismo modelo<br/>con train + validation (v2)"| C
    C --> TES
```

#### 3.5.1 Generalización, parámetros e hiperparámetros

**Generalización** es funcionar bien con datos nuevos. Para nosotros, "nuevo" significa **otro partido**: otro
estadio, otra cámara, otras camisetas, otra luz. Un clip nuevo del mismo partido no cuenta (3.5.9).

El curso distingue lo que aprende el modelo (**parámetros**) de lo que fijamos nosotros comparando en validación
(**hiperparámetros**). En nuestro sistema:

| Pieza | Parámetros (los ajusta el algoritmo) | Hiperparámetros (los elegimos con validación) |
|---|---|---|
| Detector YOLOv8x | ~68 millones de pesos (de Roboflow, no los tocamos) | Tamaño de entrada 1280 px |
| Modelo de puntos | Pesos del cuello y la cabeza (reentrenados) | Congelar el backbone (D10), 30 épocas, lote 8, sin volteo ni mosaico |
| Homografía | Los 8 números de H, **en cada fotograma** | Confianza ≥ 0,5, umbral de RANSAC 1 m, mínimo 4 inliers (D11), reutilizar ≤ 1 s |
| Tracker | El estado del filtro de Kalman de cada track | Qué tracker (D26), activación 0,25, 3 fotogramas para confirmar |
| Huellas | Pesos de OSNet (fijos, preentrenados) | Qué red (D18, D25), con o sin color |
| Equipos | Centros de K-Means; los 40 ejemplos que guarda KNN | k = 5, 2 grupos, modo de color `hs` (D24) |
| Seguidor | La galería: 5 huellas del jugador elegido | τ = 0,562, recuperar hasta 2 s, confiar en el tracker (D27) |
| Unir trozos | — (no aprende nada) | τ = 0,35, hueco ≤ 3 s (D28) |
| Informe (LLM) | Pesos de Llama 3.1 (fijos) | Temperatura 0,2 y el prompt |

Curiosidad útil para la defensa: **la homografía tiene parámetros que se ajustan solos en cada fotograma** (como la
recta de una regresión), mientras que los umbrales de RANSAC que deciden qué puntos usar son hiperparámetros que
elegimos nosotros.

#### 3.5.2 Entrenamiento, validación y prueba

| Conjunto | Clips | Partidos | Para qué | Nunca para |
|---|---|---|---|---|
| Entrenamiento (split train) | 57 | 3 | Aprender los parámetros del modelo de puntos | Evaluar |
| Validación interna de YOLO | 442 imágenes (E9) | 1 (partido 5) | Curvas de pérdida y elegir la mejor época | Decidir entre modelos (3.5.3) |
| **Decidir** (split validation + partido 7) | 68 | **4** | Elegir modelos, umbrales y reglas | Dar la cifra final |
| **Test independiente** (partidos 8 y 11) | 33 | **2** | Medir una vez la configuración congelada | Elegir nada |

**Lo que hicimos mal y cómo se corrigió.** El curso dice que *el test se reserva antes de empezar* y que *si cambias
cualquier decisión a partir del resultado en test, deja de ser una estimación honesta*. Nosotros separamos el test al
principio (E7), pero:

1. Al principio "validación" era **un solo partido** (el 7), y 6 clips del test eran de ese mismo partido.
2. Miramos el test **cuatro veces** antes de la medición final (E11, E15, E18 dos veces). Nunca elegimos nada con él,
   pero cada mirada le quita un poco de independencia.

Lo corregimos (sección 4.7 de la bitácora): decidir con 4 partidos, medir solo con los 2 que nadie había tocado,
apuntar cada mirada en un registro **antes** de hacerla, y una medición final única con todo congelado (E22).

#### 3.5.3 Underfitting, overfitting y capacidad

**Qué dice el curso.** *Underfitting*: train y validación van mal. *Overfitting*: train sigue mejorando y validación
se queda atrás o empeora. Y una advertencia: una diferencia aislada no basta; hay que ver cómo cambian al variar la
**capacidad** y compararlo con una **referencia sencilla**.

**Nuestro experimento.** Mismo modelo de puntos, dos capacidades (E9):

- **Backbone congelado**: solo aprenden el cuello y la cabeza (menos parámetros que se pueden mover).
- **Fine-tuning completo**: aprenden los ~69 millones de pesos.

![Curvas de entrenamiento](figuras/curvas_entrenamiento.png)

| | Pérdida de entrenamiento al final | Pérdida de validación al final | Diagnóstico |
|---|---|---|---|
| Congelado | 0,57 | 0,69 | Van juntas; se cruzan hacia la época 25: buen ajuste, en el límite |
| Completo | 0,85 | 1,47 | El hueco crece desde la época 12: **overfitting** |

**La referencia y el techo.** El curso pide comparar con un *baseline*. Pusimos dos límites, medidos en metros en
clips no vistos:

| Modelo de puntos | Error mediano |
|---|---|
| Referencia: el de Roboflow, sin reentrenar | 7,80 m |
| Completo | 1,26 m |
| **Congelado** | **1,14 m** |
| Techo: con los puntos perfectos sacados de la verdad | 0,44 m |

El congelado gana en metros (7 de 10 clips) aunque tenga peor mAP (3.5.4). Con 3.365 imágenes, mover todos los pesos
se ajusta demasiado a esas imágenes.

⚠️ **Dos límites que hay que decir.**
- Las dos curvas no son del mismo entrenamiento exacto (la izquierda es el modelo v2, con más datos) y el completo se
  entrenó con lote 2 por memoria. La comparación limpia es la de la tabla en metros.
- La validación interna de YOLO es de un partido que **también** está en su entrenamiento. Esas curvas detectan si
  memoriza imágenes, pero no si "se aprende un partido". Eso solo lo dice el error en partidos nuevos.

#### 3.5.4 La métrica depende del objetivo

El curso da dos reglas: **la métrica se fija antes de buscar modelos** y debe responder a *¿qué error me cuesta más?*

**Ejemplo 1: mAP o metros (D10).**

| Modelo de puntos | pose mAP50 en la validación de YOLO | Error en metros en clips nuevos |
|---|---|---|
| Completo | **0,995** | 1,26 m |
| Congelado | 0,967 | **1,14 m** |

El mAP mide si los puntos caen cerca **en píxeles**, en imágenes de validación de un partido que el modelo conoce. Lo
que necesita el proyecto es la posición **en metros en partidos nuevos**. Las dos métricas eligen modelos distintos;
elegimos con la que responde a nuestro objetivo.

**Ejemplo 2: qué error duele más al seguir a un jugador.**

| Error | Qué provoca en las métricas de Alex | ¿Se nota? |
|---|---|---|
| **Sin dato** (falso negativo) | Menos tiempo medido | Sí: el informe avisa si hay menos del 80 % de fotogramas válidos |
| **De otro jugador** (falso positivo) | Distancia, sprints y zonas mezclados de dos personas | **No**: el número parece normal y es falso |

Por eso, antes de cada ajuste (D25-D28) escribimos el criterio: **máximo tiempo bien con menos de un 5 % de
posiciones de otro jugador**. Es una forma de decir "el falso positivo cuesta mucho más" con un número.

#### 3.5.5 Curva ROC y AUC

**Qué es.** La curva ROC dibuja, para cada umbral, la tasa de verdaderos positivos (TPR) frente a la de falsos
positivos (FPR). Su área (AUC) resume en un número lo bien que el modelo **ordena** los casos: 0,5 es azar, 1 es
perfecto.

**Cómo aparece.**
- En E3 elegimos τ con **FAR y FRR** (figura de 3.2). Es la misma idea con otros nombres: FAR = FPR (impostores que
  aceptamos) y FRR = 1 − TPR (genuinos que rechazamos). Barrer τ y mirar las dos tasas es recorrer la curva ROC.
- En E15 medimos la **AUC** de cada modelo de huellas en dos preguntas distintas. Aquí la AUC tiene una lectura muy
  directa: **la probabilidad de que la huella del propio jugador esté más cerca de su galería que la del otro**.

![Distancias del mismo jugador, el compañero y el rival](figuras/reid_distancias.png)

| Huella | AUC frente al **compañero** más parecido | AUC frente al **rival** más parecido |
|---|---|---|
| ResNet-18 + color (ImageNet) | 0,48 | 0,91 |
| DINOv2 + color (modelo fundacional) | 0,49 | 0,89 |
| **OSNet deportes** (re-identificación) | **0,69** | 0,94 |
| OSNet fútbol (re-identificación) | 0,72 | 0,94 |

*Prueba 1 de E15 con los 4 partidos de decidir: 18.433 consultas.*

**Qué enseña.**
- **Frente a un rival, todas las huellas funcionan** (AUC ≈ 0,9): la camiseta es distinta.
- **Frente a un compañero, la ResNet está en el azar o por debajo** (0,48): con la misma camiseta, su compañero más
  parecido suele estar *más cerca* que él mismo unos segundos antes. Los compañeros son los **negativos difíciles**
  del problema.
- **OSNet sube a 0,69-0,72**: mejor, pero lejos de 1. Con el τ calibrado para OSNet deportes (0,625), el compañero más
  parecido también pasaba el umbral en el **58 %** de las consultas. Un umbral solo no basta: por eso el seguidor
  añade reglas físicas (nadie corre a más de 10 m/s; dos números que están a la vez en la imagen no son la misma
  persona).

#### 3.5.6 Curva precision-recall, prevalencia y F1

**Qué es.** La curva PR dibuja precision frente a recall al mover el umbral. Su referencia de "azar" no es 0,5 sino
la **prevalencia** (la proporción de positivos). Y el F1 resume los dos en un número (media armónica).

**La referencia de azar.** En la prueba 1 de re-identificación, acertar al azar quién es el jugador entre él y sus
compañeros da un **10,8 %** (hay de media unos 8 compañeros a la vez). Es nuestra "prevalencia": OSNet deportes llega
al 72,0 % y la ResNet + color al 44,1 %.

**Nuestros barridos como curvas PR.** Cada combinación que probamos al ajustar el seguidor (24) y al unir trozos (16)
es un punto del plano precision-recall:

![Barridos de umbrales en el plano precision-recall](figuras/curvas_pr.png)

| | Combinación | Bien (recall) | De otro | Precision | F1 |
|---|---|---|---|---|---|
| Seguidor · **elegida** (D27) | τ 0,562, hasta 2 s, confiar | 46,3 % | 4,8 % | **90,6 %** | 0,613 |
| Seguidor · la de máximo F1 | τ 0,562, sin límite, confiar | 54,5 % | 13,9 % | 79,7 % | **0,647** |
| Unir · **elegida** (D28) | τ 0,35, hasta 3 s | 48,1 % | 4,8 % | **90,9 %** | 0,629 |
| Unir · la de máximo F1 | τ 0,55, sin límite | 57,2 % | 8,4 % | 87,2 % | **0,691** |

**Por qué no elegimos por F1.** El F1 pesa igual los dos errores. Elegir por F1 habría aceptado casi el triple de
posiciones de otro jugador (13,9 % frente a 4,8 %), que es el error que no se ve y falsea las métricas (3.5.4).
Nuestro criterio es otra forma de decidir que el curso también permite: **máximo recall con un mínimo de precisión**
(fijado como "menos de un 5 % de otro"). Lo importante es que se fijó **antes** de ver los resultados.

En la medición final el sistema también mejora en F1: de 0,532 a 0,605 (3.5.12).

#### 3.5.7 Validación cruzada: por grupos, porque los clips de un partido se parecen

**Qué es.** La validación cruzada repite la evaluación con distintas particiones para no depender de una. El curso
insiste en que la partición debe **respetar los datos**: *varias observaciones de una misma entidad (paciente,
cliente…) no se reparten entre entrenamiento y evaluación*. Para eso está la **Grouped Cross-Validation** y su versión
**Leave-One-Group-Out (LOGO)**: se aparta un grupo entero cada vez.

**Nuestra entidad es el partido.** Dos clips del mismo partido comparten estadio, cámara, camisetas, luz y jugadores.
Repartirlos entre decidir y medir es como poner al mismo paciente en train y en test: la nota sale inflada. Lo vimos
con datos en E15: la ventaja de OSNet era **+14,5 puntos** en el partido con el que se ajustó y **−7** en uno nuevo.

**Por qué no hicimos un K-Fold completo desde el principio.** Cada clip cuesta ~2,5-4 min de GPU, y en decidir solo
hay 4 partidos. En su lugar, cada decisión se tomó con los mismos 68 clips para todos los candidatos (misma
partición, como pide el curso) y exigiendo que el ganador fuera mejor **en al menos 3 de los 4 partidos** (no solo en
la media).

**Validación cruzada por partidos, a posteriori** (`tools/validacion_cruzada_partidos.py`). Para comprobar si la
**regla** con la que decidimos elige bien en un partido que no ha participado, repetimos cada decisión 4 veces:
elegir con 3 partidos y medir en el cuarto. No se entrena nada, así que cuesta segundos:

```mermaid
flowchart LR
    subgraph F1["iteración 1"]
        A1["elegir con 3, 5, 7"] --> B1["medir en 2"]
    end
    subgraph F2["iteración 2"]
        A2["elegir con 2, 5, 7"] --> B2["medir en 3"]
    end
    subgraph F3["iteración 3"]
        A3["elegir con 2, 3, 7"] --> B3["medir en 5"]
    end
    subgraph F4["iteración 4"]
        A4["elegir con 2, 3, 5"] --> B4["medir en 7"]
    end
    B1 & B2 & B3 & B4 --> R["4 notas sₖ<br/>media y σ_CV"]
```

![Validación cruzada por partidos](figuras/logo_decisiones.png)

| Decisión | Ganancia en el partido apartado (s₁…s₄) | Media ± σ_CV | ¿Elige siempre lo mismo? |
|---|---|---|---|
| D26 · tracker | +5,3 · +4,0 · +3,5 · +6,0 | **+4,7 ± 1,0** | Siempre un tracker que compensa la cámara (McByte o BoT-SORT) |
| D28 · unir trozos | +5,9 · +0,6 · 0,0 · +2,3 | **+2,2 ± 2,3** | No: τ y hueco cambian según los partidos |

**Lo que dice.**
- ✅ **D26 es sólida**: en los 4 partidos apartados, la regla elige un tracker con compensación de cámara y gana entre
  3,5 y 6 puntos. Que a veces elija McByte y a veces BoT-SORT confirma lo que ya vimos: entre esos dos la diferencia es
  pequeña (E20).
- ⚠️ **D28 ayuda, pero su ajuste fino no está bien determinado con 4 partidos**: gana de media 2,2 puntos, en un
  partido no gana nada, y el τ elegido cambia de una iteración a otra. Unir trozos es útil; el valor exacto 0,35 no es
  "el bueno", es el que eligió la regla con estos datos. Con más partidos habría que volver a elegirlo.
- Como dice el curso, **σ_CV describe variabilidad, no es un intervalo de confianza**: las iteraciones comparten
  partidos.

Este análisis se hizo después de la medición final y solo con los partidos de decidir: no cambia ninguna decisión ni
toca el test.

#### 3.5.8 Preprocesamiento: imputar, escalar, codificar

- **Imputación: no imputamos posiciones.** Cuando no hay homografía o perdemos al jugador, el fotograma queda "sin
  dato". Rellenar el hueco (con la última posición o interpolando) daría números con buena pinta que no son medidas;
  el curso recuerda que *imputar no garantiza recuperar el valor original*. Las métricas de Alex se calculan solo con
  fotogramas válidos y el informe avisa si son menos del 80 %.
- **Estandarización:** las imágenes, con la media y la desviación de ImageNet (3.4); el histograma de color y las
  huellas, a norma 1.
- **Categorías:** las clases del detector (balón, portero, jugador, árbitro) son nominales; la red da una puntuación
  por clase, que es la idea del *one-hot*. En el lector de dorsales, las decenas son 11 clases (0-9 y "ninguna").

#### 3.5.9 Pipeline y fuga de información (data leakage)

**Qué es.** Hay fuga cuando lo que se evalúa influye, aunque sea indirectamente, en lo que se ajusta. El curso pone
el ejemplo de escalar con todos los datos antes de partir. Estas son las ocho fugas que encontramos o evitamos:

| # | Posible fuga | Por qué inflaría las cifras | Qué hicimos |
|---|---|---|---|
| 1 | Clips del mismo partido en decidir y en medir | El partido se "reconoce" | Separar por partido (D22); el test final, solo partidos 8 y 11 |
| 2 | El modelo de puntos v2 se entrenó con el split validation, que está en decidir | Decidiríamos con posiciones de partidos que el modelo ya vio | En decidir se usa el v1 (entrenado solo con train) (E20, E21) |
| 3 | La validación interna de YOLO comparte partido con su entrenamiento | Curvas optimistas | Las curvas solo se usan para épocas; se decide con metros en partidos nuevos |
| 4 | OSNet fútbol pudo entrenarse con clips de SoccerNet | Su ventaja podría ser memoria | A igualdad, OSNet deportes (que no usa SoccerNet) (D25) |
| 5 | El primer τ se eligió con el clip de desarrollo | Ajustado a un clip | Se volvió a elegir con los 4 partidos de decidir |
| 6 | Etiquetas automáticas del modelo de puntos | Si salieran del test, entrenaríamos con él | Solo de los splits train y validation, nunca del test (D21) |
| 7 | Mirar el test varias veces | Acabar eligiendo por él | Registro de miradas y medición final única (E22) |
| 8 | Comparar trackers con detecciones distintas | Ganaría el que tuvo mejores cajas, no el mejor tracker | Mismas cajas guardadas para todos (`detecciones.npz`) |

**El pipeline.** `main.py` encadena las fases siempre igual y cada una solo aprende de lo que le corresponde: los
modelos de redes vienen ya entrenados, y K-Means y KNN de los equipos se ajustan **dentro de cada vídeo**, sin
etiquetas. No hay ningún paso que mire la verdad de SoccerNet al procesar un vídeo: la verdad solo se usa después,
para medir.

#### 3.5.10 Remuestreo

**➖ No lo usamos para equilibrar clases**, que es el uso del curso: no entrenamos clasificadores con clases
desequilibradas. Sí usamos **remuestreo con reemplazo de partidos** (bootstrap) para dar un intervalo de confianza
a una cifra, pero solo cuando hay 5 o más partidos: con 2 o 4 no significa nada, y entonces damos el resultado de
cada partido por separado (bitácora 4.6).

#### 3.5.11 Grid search y la regla de selección

**Qué es.** Grid search prueba todas las combinaciones de unas listas de valores; con *a* × *b* valores y *K* folds
cuesta *a* · *b* · *K* ajustes. La **regla de selección** (arg max de la media, con desempates fijados antes) decide.

**Nuestras búsquedas**, todas exhaustivas porque había pocas opciones (no hizo falta random search):

| Búsqueda | Rejilla | Combinaciones | Evaluaciones (× 68 clips) |
|---|---|---|---|
| Seguidor con McByte (D27) | τ × {0,9; 1; 1,15; 1,3} · hueco {0,5 s; 2 s; sin límite} · confiar {sí, no} | 4 × 3 × 2 = **24** | 1.632 (~45 min, 10 procesos) |
| Unir trozos (D28) | τ {0,25…0,65} · hueco {3 s; 10 s; sin límite} + sin unir | 5 × 3 + 1 = **16** | 1.088 (~29 min) |
| Tracker (D26) | 6 algoritmos (selección de modelo, no de hiperparámetros) | **6** | 408 (~20 min) |
| Color para los equipos (D24) | `hsv`, `hs`, `vonkries` | **3** | 204 |
| Huellas (E15) | 5 redes × con/sin color | **10** | 18.433 consultas |

**La regla, la misma en todas las decisiones desde E20**, escrita en la bitácora antes de ejecutar:

```mermaid
flowchart TB
    A["Todas las combinaciones"] --> B{"¿Menos de un 5 %<br/>de otro jugador?"}
    B -->|"no"| X["descartada"]
    B -->|"sí"| C["arg max del % bien"]
    C --> D{"¿Otra a menos<br/>de 1 punto?"}
    D -->|"sí"| E["desempate fijado antes<br/>(menos cambios de número /<br/>más uniones bien hechas)"]
    D -->|"no"| F["ganadora"]
    E --> F
    F --> G{"¿Saca ≥ 1 punto a la referencia<br/>y es mejor en ≥ 3 de 4 partidos?"}
    G -->|"sí"| H["✅ se adopta"]
    G -->|"no"| I["se queda la referencia<br/>(más sencilla)"]
```

El último paso es nuestro: **no cambiar por una mejora pequeña o que solo aparece en la media**. Una mejora de
medio punto en 68 clips de 4 partidos puede ser ruido.

#### 3.5.12 Cerrar decisiones, refit y evaluar una vez

**Refit.** El curso: *tras seleccionar, se reentrena el procedimiento elegido con todo desarrollo y se evalúa en
prueba*. Es lo que hicimos con el modelo de puntos (E18): con la receta elegida (backbone congelado, 30 épocas, sin
volteo ni mosaico) lo reentrenamos con train + validation (115 clips) y solo se midió en el test independiente.

**Evaluar una vez** (E22), con la medición apuntada en el registro antes de lanzarla:

| | En decidir (con lo que elegimos) | En el test independiente (una vez) |
|---|---|---|
| Seguidor: antes de E20 → final | 39,7 → **48,1 %** (+8,4) | 37,3 → **45,5 %** (+8,2) |
| De otro jugador (final) | 4,8 % | 4,8 % |

- ✅ **La mejora se mantiene** (+8,4 en decidir, +8,2 en partidos nuevos): las decisiones no estaban hechas a
  medida de los partidos de decidir.
- ⚠️ **El nivel absoluto baja** (48,1 → 45,5 %). Es lo que el curso llama una puntuación "gastada": la usamos para
  elegir, así que es optimista. La cifra honesta es la del test.

**Un contraejemplo que también enseña: el umbral de cortes de cámara (E24).** Elegimos el umbral del detector de
cortes con los 4 partidos de decidir: 0,159, que encontraba 60 de 64 cortes **sin ninguno falso**. Pero quedaba pegado
al mayor salto dentro de un plano que había en esos datos (0,158), sin margen. Medido una vez en el test: **14 cortes
falsos** (precisión del 68 %), porque en partidos nuevos había saltos de hasta 0,201. Es sobreajuste en su forma más
simple: un solo número ajustado al límite de los datos vistos. No lo adoptamos y tampoco elegimos otro valor mirando el
test (D29): se mantiene el umbral anterior, 0,35, que no da cortes falsos y cuyos fallos apenas hacen daño.

#### Checklist del curso, aplicada a nuestro proyecto

| Punto del checklist (Tema 5) | Nosotros |
|---|---|
| Test separado antes de empezar y sin tocar hasta el final | ⚠️ Separado al principio, pero mirado 4 veces antes de la medición final. Corregido con el registro de miradas y una medición final en partidos limpios |
| Métrica y regla de selección (con desempates) fijadas de antemano | ✅ Desde E15, escritas antes de cada ajuste |
| Toda la preparación dentro de un pipeline | ✅ `main.py`; el único riesgo (modelo v2) se evitó usando el v1 en decidir |
| Misma partición para todos los candidatos | ✅ Mismos 68 clips y, para los trackers, las mismas detecciones |
| Media y todas las sₖ guardadas | ✅ Resultados por partido en cada decisión y validación cruzada por partidos |
| Umbral elegido con validación | ✅ Todos los τ con decidir; ninguno con el test |
| Refit con todo desarrollo y evaluación única en test | ✅ Modelo v2 y E22 |
| Semillas, particiones y configuración guardadas | ✅ Conjuntos en código (`clips_del_conjunto`), semilla de K-Means, todo en git. ⚠️ El entrenamiento en GPU no es exactamente repetible |

---

## 4. Redes neuronales y aprendizaje profundo

### 4.1 Temas 1-2 · Neuronas, activaciones, salidas y pérdidas

**Qué es.** Una neurona calcula una suma ponderada de sus entradas más un sesgo y le aplica una activación no lineal;
las capas apiladas construyen representaciones cada vez más útiles (Tema 1). Las redes que usamos son esto mismo a
gran escala: YOLOv8x tiene unos 68 millones de pesos.

**Activaciones.** El curso ve cuatro: identidad, sigmoide, tanh y ReLU. En nuestras redes:

| Red | Activación en las capas ocultas | Relación con las del curso |
|---|---|---|
| ResNet-18, OSNet | ReLU | La del curso |
| YOLOv8 | SiLU = z · σ(z) | Una ReLU "suave" construida con la sigmoide |
| DINOv2 | GELU | Otra ReLU suave, típica de los Transformers |

**La capa de salida depende de la tarea** (Tema 1, "elegir la capa de salida"):

| Red | Qué predice | Salida | Por qué |
|---|---|---|---|
| Detector | ¿Es balón, portero, jugador o árbitro? | Sigmoide por clase | Una probabilidad independiente por clase |
| Detector | Dónde está la caja | Regresión (4 números) | Es un valor continuo |
| Modelo de puntos | Dónde está cada uno de los 32 puntos | Regresión (x, y) | Valor continuo |
| Modelo de puntos | ¿Se ve ese punto? | **Sigmoide** | Es la "confianza" que filtramos con ≥ 0,5 antes de RANSAC |
| Lector de dorsales | Cifra de las decenas / de las unidades | Softmax (11 y 10 clases) | Clases excluyentes; P(23) = P(2) · P(3) |
| ResNet-18, OSNet | (al entrenarse) clase de ImageNet / identidad de la persona | Softmax | **Nosotros quitamos esta salida** y usamos el vector anterior (4.4) |

**Pérdidas** (Tema 2). Al reentrenar el modelo de puntos, YOLO-pose optimiza varias pérdidas a la vez; las dos que
seguimos en las curvas son:

- **`pose_loss`**: cuánto se alejan los 32 puntos predichos de los reales, normalizado por el tamaño del objeto
  (basado en la similitud OKS). Es una pérdida de regresión. Bajó de 5,8 a 0,57 en entrenamiento.
- **`kobj_loss`**: si acierta qué puntos se ven y cuáles no. Es la **entropía cruzada binaria** (log-loss) del Tema 2
  de ML aplicada a la sigmoide de visibilidad.

En el lector de dorsales, la pérdida es la entropía cruzada multiclase de las dos salidas softmax, con *label
smoothing* 0,1 (las etiquetas de SoccerNet tienen ruido: ponen el dorsal aunque no se vea).

**Backpropagation.** El gradiente de la pérdida viaja hacia atrás capa a capa con la regla de la cadena (Tema 2).
Cuando **congelamos el backbone**, el gradiente se detiene ahí y esas capas no cambian (4.4).

### 4.2 Tema 3 · Entrenar en código

**El entrenamiento del modelo de puntos, con las palabras del Tema 3:**

| Concepto | Nuestro valor | Por qué |
|---|---|---|
| Imágenes de entrenamiento | 3.365 (E9) · 115 clips (v2, E18) | Etiquetas automáticas de SoccerNet (E9) |
| Batch (lote) | 8 | Es lo que cabe en 4 GB de GPU: el congelado usa 3,1 GB; el completo pedía 6,6 GB con lote 8 y hubo que bajar a 2 |
| Iterations por epoch | ⌈3.365 / 8⌉ = **421** | La fórmula del curso |
| Epochs | 30 | Las curvas muestran que más épocas no ayudarían (3.5.3) |
| Tamaño de imagen | 640 px | El del modelo original |
| Tiempo | 1,9 h (E9) · 3,8 h (v2) | GPU de portátil |

- **Acumular gradientes** (Tema 3, "limpiar o acumular gradientes"). Ultralytics trabaja por defecto con un lote
  nominal de 64 imágenes: con lote 8, suma los gradientes de 8 lotes antes de actualizar los pesos. Así se simula un
  lote grande con poca memoria. Por eso el completo con lote 2 no cambia tanto el tamaño efectivo del lote.
- **Optimizador** (Tema 3, SGD, momentum y Adam). Con la opción por defecto (`optimizer='auto'`), Ultralytics elige
  **AdamW** para entrenamientos cortos como los nuestros, con η ≈ 0,002 (aparece en la línea `optimizer:` al empezar
  a entrenar). Adam ajusta el tamaño del paso **por componente**, como explica el curso; la "W" es el *weight decay*
  (la regularización L2 del Tema 4 de ML).
- **Aumento de datos con cuidado.** Ultralytics cambia aleatoriamente color, escala y posición de cada imagen para
  que la red no memorice. Desactivamos tres cambios (volteo, mosaico y giro) porque **cambian el significado de las
  etiquetas** (4.3).

**El bucle de entrenamiento del curso, en nuestro código** (`tools/entrenar_dorsales.py`, el lector de dorsales,
preparado pero no entrenado, D23):

| Paso del bucle (Tema 3) | Nuestra línea |
|---|---|
| Barajar el orden en cada epoch | `orden = np.random.permutation(len(tr))` |
| Forward con un mini-batch | `d, u = red(x)` |
| Pérdida que corresponde a la salida | `F.cross_entropy(d, ...) + F.cross_entropy(u, ...)` |
| Limpiar los gradientes | `opt.zero_grad(set_to_none=True)` |
| Backward (autograd calcula) | `escala.scale(loss).backward()` |
| El optimizador actualiza | `escala.step(opt)` con `AdamW(lr=3e-4, weight_decay=1e-4)` |
| Evaluar en validación con parámetros fijos | `medir(va, predecir(red, x_va, ...))` |
| Guardar el mejor checkpoint | `torch.save(...)` si mejora (bien − mal) en validación |

- **Evaluar con parámetros fijos.** Nuestros extractores de huellas ponen la red en `model.eval()` y calculan con
  `torch.no_grad()`: exactamente los dos controles que distingue el curso (modo evaluación, y no guardar el grafo
  para ahorrar memoria).
- **Checkpoint y early stopping son cosas distintas** (Tema 3). Ultralytics guarda `best.pt` (la época con mejor
  resultado en su validación interna) y `last.pt` (la última); usamos `best.pt`. Además pusimos `patience = 8` (parar
  tras 8 épocas sin mejorar), pero **no llegó a saltar**: la validación seguía mejorando al final (en el v2, el mejor
  mAP50-95 fue en la época 28 de 30).
- **Memoria.** Las huellas se guardan en media precisión (float16), la mitad de memoria; el lector de dorsales
  entrena con precisión mixta (`autocast`).

### 4.3 Tema 4 · Redes convolucionales

**Por qué convoluciones.** Un filtro pequeño que recorre toda la imagen detecta el mismo patrón en cualquier sitio
(conexiones locales y pesos compartidos). Un jugador es un jugador esté donde esté: eso es la **equivariance** del
curso (si el jugador se mueve, su respuesta se mueve con él).

**YOLOv8: detectar a varias escalas.**

```mermaid
flowchart LR
    I["Imagen<br/>1280 px"] --> B["Backbone (CNN)<br/>convoluciones con stride:<br/>la resolución baja ×2 en cada etapa"]
    B --> N["Cuello<br/>mezcla mapas finos (detalle)<br/>y gruesos (contexto)"]
    N --> P3["Cabeza stride 8<br/>objetos pequeños"]
    N --> P4["Cabeza stride 16<br/>objetos medianos"]
    N --> P5["Cabeza stride 32<br/>objetos grandes"]
    P3 & P4 & P5 --> S["Cajas + clase<br/>(sigmoide)"]
```

**Por qué 1280 px de entrada (y no 640).** Un jugador lejano mide unos 23 × 58 píxeles en el vídeo original. Dentro de
la red a 1280 px mide ~15 × 39, y en la escala más fina (stride 8) ocupa unas **2 × 5 celdas**. A 640 px mediría
~8 × 19 píxeles: **una celda de ancho**, demasiado poco para verlo bien. Es la cuenta del curso de stride y tamaño
de salida aplicada a nuestro problema.

**Receptive field en OSNet.** El curso calcula que *L* convoluciones 3 × 3 apiladas ven una región de
(1 + 2L) × (1 + 2L). OSNet (la red de re-identificación) tiene en cada bloque **cuatro caminos a la vez** con 1, 2, 3
y 4 convoluciones 3 × 3: ven regiones de **3 × 3, 5 × 5, 7 × 7 y 9 × 9**, y una "puerta" aprende cuánto pesa cada
camino. Así mezcla detalles pequeños (botas, una franja de la camiseta) con la forma de todo el cuerpo. De ahí su
nombre, *omni-scale*. Tiene unos **2,2 millones** de parámetros, frente a los 11,7 de ResNet-18: el curso ya avisa de
que *más capas no significa más parámetros*. Que funcione mejor para nosotros se debe sobre todo a **con qué datos se
entrenó** (4.4): la misma OSNet entrenada con peatones no sirve.

**ResNet-18 sobre nuestros recortes.** El curso la dibuja con imágenes de 224 × 224; nosotros le pasamos recortes de
jugador de 224 × 112 (son más altos que anchos). Tras cinco reducciones a la mitad queda un mapa de 7 × 4 × 512, y el
**global average pooling** lo resume en el vector de 512 números que usamos como huella.

**Equivariance frente a invariance: por qué NO volteamos al entrenar.** El aumento de datos suele voltear las
imágenes para que la red sea invariante a izquierda y derecha. Aquí sería un error:

| Tarea | Si volteamos la imagen… | Decisión |
|---|---|---|
| Puntos del campo | La "esquina izquierda" pasa a estar a la derecha con la misma etiqueta | `fliplr = 0` |
| Dorsales | Un 21 volteado no es un 21 | Sin volteo |
| Puntos del campo | El mosaico pega trozos de 4 imágenes y rompe la geometría del campo | `mosaic = 0` |

No toda invariance es buena: hay que pensar qué significan las etiquetas.

### 4.4 Tema 5 · Transfer learning y representation learning

Es el tema que sostiene todo el sistema: **no entrenamos ninguna red desde cero**.

| Red | Preentrenada en (tarea origen) | La usamos para (tarea destino) | Cómo |
|---|---|---|---|
| YOLOv8x | Ajustada por Roboflow a fútbol (balón, portero, jugador, árbitro) | Detectar personas | Tal cual (pesos fijos) |
| YOLOv8x-pose | Roboflow: 32 puntos del campo | Los mismos puntos en las cámaras de SoccerNet | **Fine-tuning con el backbone congelado** |
| ResNet-18 | ImageNet (1000 clases de objetos) | Huellas para re-identificar | Feature extraction (sin la última capa) · ❌ sustituida |
| OSNet | Re-identificación: peatones (MSMT17), deportes (SportsMOT), fútbol (SoccerNet) | Huellas para re-identificar y unir trozos | Feature extraction · ✅ OSNet deportes |
| DINOv2 | 142 millones de imágenes, sin etiquetas | Huellas para re-identificar | Feature extraction · ❌ descartada |
| ResNet-18 + 2 cabezas nuevas | ImageNet | Leer dorsales | Fine-tuning completo · ⏸️ preparado (D23) |
| Llama 3.1 | Texto masivo | Redactar el informe | Prompt, pesos fijos (4.5) |

#### Feature extraction o fine-tuning: el modelo de puntos (D10)

El curso da una orientación (diagrama 5.18): **con pocos datos y una tarea parecida a la de origen, abrir pocas
capas**. Nuestro caso: 3.365 imágenes (pocas para ~69 millones de pesos) y la **misma** tarea (los mismos 32
puntos), solo que con otras cámaras. La orientación dice "abrir poco", y eso hicimos:

```mermaid
flowchart LR
    I["Imagen"] --> BB["Backbone<br/>(capas 0-9)<br/>🔒 CONGELADO<br/>no recibe gradiente"]
    BB --> NK["Cuello<br/>🔓 se entrena"]
    NK --> HD["Cabeza: 32 puntos<br/>🔓 se entrena"]
    HD --> L["Pérdida"]
    L -.->|"backward"| HD
    L -.->|"backward"| NK
    L -.-x|"se detiene"| BB
```

Y como pide el curso (*comprobar si adaptar ayuda*), lo comprobamos en datos aparte, con la métrica del objetivo:

| Estrategia | Error mediano en 10 clips no vistos |
|---|---|
| Sin adaptar (el modelo de Roboflow) | 7,80 m |
| Abrir todo (fine-tuning completo) | 1,26 m |
| **Abrir solo cuello y cabeza (backbone congelado)** | **1,14 m** |

El curso, con las flores, encontró que el fine-tuning corregía 1 imagen de 72 y advertía de que eso no basta para
afirmar nada. A nosotros el congelado nos ganó en 7 de 10 clips y en las curvas se ve por qué (3.5.3).

#### Embeddings y representación

**Qué es.** Un embedding es el vector que representa una entrada: cada recorte de jugador se convierte en un punto de
un espacio de 512 dimensiones (la "huella"). Si la red es buena, los recortes de la misma persona quedan cerca.

**PCA para mirar el espacio.** El curso usa PCA para proyectar los embeddings a 2D (y avisa de que se pierde
información). Lo hicimos con los equipos:

![PCA de las huellas](figuras/equipos_pca.png)

*Con la ResNet sola (izquierda) los dos equipos se solapan; con el color del torso (derecha) se separan. Las dos
primeras componentes explican el 24 % y el 47 % de la varianza.* Como dice el curso, PCA **sirve para mirar, no para
validar**: la validación fue la tabla de clasificadores de 3.2.

**Similitud coseno.** Comparamos huellas por la distancia entre vectores de norma 1, que equivale a la similitud
coseno del curso (3.4).

#### El seguidor es un sistema de reconocimiento facial

El curso termina el Tema 5 con un reconocedor de caras por galería. Nuestro seguidor del jugador es la misma
arquitectura, pieza por pieza:

```mermaid
flowchart TB
    subgraph CURSO["Reconocimiento facial (Tema 5)"]
        direction LR
        C1["Galería: varias fotos<br/>por persona"] --> C3["Comparar con la galería<br/>(coseno) y quedarse<br/>con la más parecida"]
        C2["Cara detectada<br/>en cada frame"] --> C3
        C3 --> C4{"¿similitud ≥ τ?"}
        C4 -->|"sí"| C5["identidad"]
        C4 -->|"no"| C6["Unknown"]
    end
    subgraph NUESTRO["Nuestro seguidor (E3, D27)"]
        direction LR
        N1["Galería: 5 huellas del jugador<br/>separadas 5 fotogramas"] --> N3["Distancia a la galería<br/>(norma 1 ≡ coseno)"]
        N2["Cada candidato<br/>en cada fotograma"] --> N0["Reglas físicas:<br/>¿ha podido llegar a 10 m/s?<br/>¿no estaba a la vez?"]
        N0 --> N3
        N3 --> N4{"¿distancia ≤ τ = 0,562?"}
        N4 -->|"sí"| N5["es él: su posición"]
        N4 -->|"no"| N6["sin dato"]
    end
    CURSO ~~~ NUESTRO
```

| Reconocimiento facial | Nuestro seguidor |
|---|---|
| Extractor fijo preentrenado en caras (VGGFace2) | OSNet deportes, preentrenada en re-identificación (SportsMOT), fija |
| Galería de varias fotos por persona | 5 huellas del jugador en posturas distintas |
| Añadir a alguien no exige reentrenar | Elegir a otro jugador no exige reentrenar: solo crear su galería |
| τ elegido con validation (0,555 en coseno) | τ elegido con los 4 partidos de decidir (0,562 en distancia ≈ 0,84 en coseno) |
| "Unknown" para quien no está en la galería | "Sin dato": preferimos no dar posición a dar la de otro |
| (no tiene) | Reglas físicas y del tracker que el curso no necesita: en un partido, los "impostores" son compañeros con la misma ropa |

#### Qué aporta el preentrenamiento adecuado

El curso compara la misma red con pesos aleatorios y con pesos preentrenados en caras: con los aleatorios, todas las
similitudes salen ≈ 1 y no distingue a nadie. Nosotros vimos lo mismo con **la misma arquitectura (OSNet) y distintos
datos de preentrenamiento** (prueba 1, 4 partidos, reconocer al jugador entre sus compañeros):

| Huella | Preentrenada para… | Acierto entre compañeros |
|---|---|---|
| Azar | — | 10,8 % |
| ResNet-18 + color | Clasificar objetos (ImageNet) | 44,1 % |
| OSNet + color | Re-identificar **peatones** | 45,8 % |
| DINOv2 + color | Nada concreto (modelo fundacional) | 46,9 % |
| **OSNet deportes** | Re-identificar **deportistas** | **72,0 %** |
| OSNet fútbol | Re-identificar **futbolistas** | 76,9 % |

**Lección: no basta con que la red sea "de re-identificación"; importa con qué datos aprendió.** La OSNet de
peatones no sirve (las personas en la calle se distinguen por la ropa, y aquí todos visten igual); la de deportes casi
duplica a la ResNet. Elegimos la de deportes y no la de fútbol porque no sabemos si esta vio nuestros partidos al
entrenarse (fuga 4 de 3.5.9).

#### Cambiar la cabeza: el lector de dorsales

El curso calcula los parámetros de una cabeza nueva como 512 · K + K. Nuestro lector (preparado, D23) cambia la
salida de 1000 clases de ResNet-18 por dos cabezas: decenas (K = 11) y unidades (K = 10):
512 · 11 + 11 = **5.643** y 512 · 10 + 10 = **5.130** parámetros nuevos. Dos cifras en vez de 99 clases permiten
compartir lo aprendido (el 7 del 17 y el del 27). Lo aparcamos porque los dorsales casi nunca se ven (un número de
4-5 píxeles en un plano general) y quedaba poco tiempo (bitácora E16).

**Grad-CAM: ➖ no usado.** Serviría para ver en qué zonas del recorte se fija OSNet (¿la camiseta, las botas, el
número?) y entender por qué falla con los compañeros. Queda como trabajo futuro.

### 4.5 Tema 7 · Transformers, modelos fundacionales y LLM

#### DINOv2: un Transformer que ve la imagen como tokens

**Qué es.** DINOv2 (Meta, 2023) es un **modelo fundacional** de visión: un Transformer (ViT-S/14, unos 21 millones de
parámetros) preentrenado **sin etiquetas** con 142 millones de imágenes. Trocea la imagen en cuadrados de 14 × 14
píxeles y trata cada trozo como un **token**, igual que un modelo de lenguaje trata las palabras.

```mermaid
flowchart LR
    R["Recorte del jugador<br/>224 × 112 px"] --> T["Trozos de 14 × 14 px<br/>16 × 8 = 128 tokens<br/>+ 1 token resumen"]
    T --> A["Bloques Transformer:<br/>cada token consulta a los demás<br/>(query · key → pesos → values)"]
    A --> E["Huella: el token resumen<br/>(384 números)"]
```

**Por qué lo probamos.** El profesor propuso probar modelos fundacionales además de OSNet (E15).

**Qué dio y por qué lo descartamos.** Entre compañeros acierta un 46,9 %, prácticamente como la ResNet (44,1 %), y su
AUC frente a un compañero es 0,49 (azar). Un modelo fundacional general aprende **qué hay** en la imagen ("un
futbolista de blanco"), no **quién es** cuando todos visten igual. El curso explica que un modelo fundacional se usa
con los pesos fijos o ajustándolo (*fine-tuning*); lo usamos con los pesos fijos, y ajustarlo exigiría miles de
recortes etiquetados por identidad que no teníamos. OSNet ya venía ajustada para eso.

#### El informe de Pablo: un LLM con un prompt con reglas

| Idea del Tema 7 | En la fase de informe |
|---|---|
| Un LLM genera texto **token a token** | Llama 3.1 (8.000 millones de parámetros) en local con Ollama |
| La **temperatura** controla lo aleatorio de cada token | 0,2: respuestas más estables y menos "creativas" |
| Un LLM **puede inventar** si no tiene la fuente | El prompt prohíbe inventar pases, goles o cifras, y da el JSON de métricas como **"fuente única"** |
| **RAG**: meter en el contexto los datos que el modelo debe usar | Misma idea: los números van dentro del prompt, el modelo no tiene que "recordarlos" |
| Lo que cabe en la **ventana de contexto** | El JSON de métricas es pequeño y cabe entero |

Y conecta con nuestra regla de honestidad: si menos del 80 % de los fotogramas son válidos, el prompt obliga al
modelo a decir que las métricas son parciales.

#### CLIP y zero-shot: ➖ no usados

CLIP clasifica imágenes comparándolas con frases ("una foto de…") sin ejemplos etiquetados. Podría servir para decir
si un plano es la cámara principal, un primer plano o el público, que hoy decidimos con dos reglas (homografía válida
≥ 50 % del plano y jugadores pequeños). El curso avisa de su límite: siempre elige alguna de las clases ofrecidas,
así que haría falta una opción "otra cosa" o un umbral. Queda como mejora posible para los vídeos largos.

### 4.6 Tema 6 · Voz

**➖ No aplica: no usamos el audio.** Como idea para el futuro, el audio de una retransmisión (gritos del público, la
voz del comentarista) podría marcar los momentos importantes (un gol, una ocasión) con el mismo esquema del Tema 6:
espectrograma log-mel → filtros convolucionales → resumen de la grabación → clasificador.

---

## 5. Lo que no estaba en el temario y nos hizo falta

| Técnica | Qué es | Para qué la usamos | Número clave |
|---|---|---|---|
| **Homografía** | Transformación que lleva un plano a otro (la imagen del césped al campo en metros) | Píxeles → metros | 8 parámetros por fotograma |
| **RANSAC** | Ajuste robusto: prueba con subconjuntos al azar y se queda con el que más puntos explica | Apartar puntos del campo mal detectados | Error en los puntos: 9,9 → 0,25 m (E2) |
| **IoU** | Área común de dos cajas dividida por el área que cubren entre las dos (0 = nada, 1 = idénticas) | Saber si una caja nuestra y una real son la misma persona | Pareja si IoU ≥ 0,5 |
| **Algoritmo húngaro** | Encuentra el emparejamiento uno a uno de coste mínimo | Emparejar nuestras cajas con las reales; y el tracker, cajas nuevas con tracks | — |
| **Filtro de Kalman** | Predice dónde estará cada caja (posición y velocidad) y corrige con lo que ve | El tracker sabe dónde buscar a cada jugador en el siguiente fotograma | — |
| **Compensación del movimiento de cámara** | Mide cómo se ha movido el fondo entre dos fotogramas (flujo óptico) y lo descuenta | Que el giro de la cámara no "mueva" a los jugadores | Cambios de número: 7,55 → 3,93 por jugador (E20) |
| **Histograma + distancia de Bhattacharyya** | Compara la distribución de colores de dos fotogramas (0 = iguales, 1 = nada en común) | Detectar cortes de cámara en vídeos largos | Corte si > 0,35; en un plano continuo no pasa de 0,13 |
| **Unión de cadenas** | Unir trozos de trayectoria de forma voraz (primero los más parecidos), cada uno con un antes y un después | Unir los trozos del mismo jugador (E21) | 96 % de uniones bien hechas |
| **GS-HOTA** | La métrica oficial de SoccerNet (sección 6) | Compararnos con otros sistemas | 31,2 sin dorsal |

**El tracker con compensación de cámara**, en un fotograma:

```mermaid
flowchart TB
    A["Cajas del fotograma t<br/>(YOLO)"] --> D["Asociar con los tracks<br/>(IoU + húngaro)"]
    K["Kalman: dónde estaba<br/>cada track y a qué velocidad"] --> P["Predicción en t"]
    F["Flujo óptico del fondo<br/>entre t−1 y t"] --> C["Corregir la predicción<br/>con el movimiento de la cámara"]
    P --> C --> D
    D -->|"emparejadas"| U["Actualizar el track"]
    D -->|"cajas sin track"| N["Track nuevo si se confirma<br/>3 fotogramas"]
    D -->|"tracks sin caja"| L["Perdido: se recuerda ~1,2 s"]
```

---

## 6. Diccionario de números

**Vídeo**

| Número | Qué significa |
|---|---|
| 25 fps | Fotogramas por segundo de los clips de SoccerNet |
| 750 | Fotogramas de un clip de 30 s |
| 0,35 (cortes) | Distancia de Bhattacharyya entre fotogramas seguidos a partir de la cual se considera un corte de cámara |

**Posición en el campo**

| Número | Qué significa | Mejor si |
|---|---|---|
| Error mediano (m) | La mitad de las posiciones están más cerca que esto de la real | Menor |
| p95 (m) | El 95 % de las posiciones están más cerca que esto: mide los fallos grandes | Menor |
| % a menos de 1 m | Proporción de posiciones muy buenas | Mayor |
| % con homografía | Fotogramas en los que se pudo pasar a metros | Mayor |
| Inliers | Puntos del campo que RANSAC da por buenos (mínimo 4) | Más, mejor |
| 1 m (RANSAC) | Distancia máxima para que un punto del campo cuente como bueno | — (hiperparámetro) |
| 1,5 m | Error máximo de la homografía en sus propios puntos para aceptarla | — |
| 1 s (25 fotogramas) | Tiempo máximo que se reutiliza la última homografía buena | — |
| 0,44 m | Techo: el error con los puntos del campo perfectos (lo que aportan los pies de YOLO y el cálculo) | — |

**Detectar y seguir**

| Número | Qué significa | Mejor si |
|---|---|---|
| % detectadas | De todas las personas reales en todos los fotogramas, cuántas encuentra YOLO (con IoU ≥ 0,5): el **recall del detector** | Mayor |
| 0,25 | Confianza mínima de una detección para empezar un track | — |
| 3 fotogramas | Los que hace falta ver a alguien para confirmar su track | — |
| ~1,2 s (30 fotogramas) | Lo que el tracker recuerda a un jugador perdido | — |
| Cambios de número por jugador | Cuántas veces le cambia el número a cada jugador real en 30 s (*ID switches* y cortes) | Menor |

**Huellas y re-identificación**

| Número | Qué significa | Mejor si |
|---|---|---|
| 512 (+128) | Números de la huella de una red; +128 del histograma de color del torso | — |
| Distancia | Diferencia entre dos huellas de norma 1, de 0 (idénticas) a 2 (opuestas); d² = 2 − 2·coseno | Menor = más parecidas |
| τ (tau) | Distancia máxima para aceptar "es la misma persona" | — (umbral) |
| Rank-1 entre compañeros | En cuántas consultas el más parecido de su galería es él, entre él y sus compañeros | Mayor |
| Azar (10,8 %) | El rank-1 que daría elegir al azar entre él y sus compañeros | Referencia |
| AUC | Probabilidad de que su propia huella esté más cerca que la del otro (0,5 = azar, 1 = perfecto) | Mayor |

**Seguir a un jugador** (cada jugador real con al menos 250 fotogramas detectado, ~10 s, se elige en su primer
fotograma y se sigue solo hasta el final del clip)

| Número | Qué significa | En el curso |
|---|---|---|
| % bien | Fotogramas en que damos **su** posición | Recall (TP / (TP + FP + FN)) |
| % de otro | Fotogramas en que damos la posición de otra persona | Proporción de falsos positivos |
| % sin dato | Fotogramas en que está detectado y no damos posición | Proporción de falsos negativos |
| Precisión | De las posiciones que damos, cuántas son suyas: bien / (bien + otro) | Precision |
| F1 | Media armónica de precisión y recall | F1-score |
| Galería: 5 | Huellas del jugador que se guardan como referencia, separadas 5 fotogramas | Galería del reconocimiento facial |
| 10 m/s + 3 m | Distancia máxima a la que se busca al jugador: lo que puede correr más un margen | — |
| 2 m | Si otro jugador está a menos de esto, hay "conflicto" y se mira la huella aunque el número siga | — |
| `margen_cambio` 0,21 | En un conflicto, cuánto más parecido tiene que ser el otro para cambiar de número | Margen (SVM) |
| Hasta 2 s | Tiempo máximo que puede llevar perdido para intentar recuperarlo | — |
| **Ojo:** "detectado" | El denominador son los fotogramas en que YOLO **sí** lo detecta. Si YOLO no lo ve, ese fotograma no cuenta | — |

**Unir trozos**

| Número | Qué significa |
|---|---|
| τ = 0,35 | Distancia máxima entre las huellas medias de dos trozos para unirlos (≈ coseno 0,94) |
| ≤ 3 s | Hueco máximo entre el final de un trozo y el principio del siguiente |
| Uniones bien hechas (%) | De las uniones hechas, cuántas juntan dos trozos de la misma persona real |

**Equipos**

| Número | Qué significa |
|---|---|
| % acierto equipos | Detecciones de jugadores con el equipo correcto |
| Sentido de ataque (x de 33) | Clips en que acertamos hacia qué portería ataca cada equipo |
| k = 5 | Vecinos que consulta KNN |
| 40 recortes | Ejemplos (20 por equipo) que K-Means elige para entrenar a KNN |
| ≥ 25 detecciones | Las que necesita un portero para decidir con él el sentido de ataque |

**Entrenamiento del modelo de puntos**

| Número | Qué significa | Mejor si |
|---|---|---|
| `pose_loss` | Pérdida de la posición de los 32 puntos (basada en OKS) | Menor |
| `kobj_loss` | Pérdida de "¿se ve este punto?" (entropía cruzada binaria) | Menor |
| pose mAP50 | Average Precision (área bajo la curva PR del Tema 5) contando como acierto un parecido OKS ≥ 0,5 | Mayor |
| pose mAP50-95 | Lo mismo, promediado con exigencias de OKS de 0,5 a 0,95 (más estricto) | Mayor |
| `patience` 8 | Épocas sin mejorar antes de parar (early stopping) | — |

**Métrica oficial (GS-HOTA)**

| Número | Qué significa |
|---|---|
| GS-HOTA | √(DetA · AssA), promediado con distintas exigencias. Junta encontrar a cada persona y mantenerle el número |
| DetA | Detección: aciertos / (aciertos + fallos + sobrantes). Un acierto es una persona a menos de ~5 m de la real **con los atributos correctos** |
| AssA | Asociación: si a la misma persona real le mantenemos el mismo número a lo largo del clip |
| 5 m (σ ≈ 2,04) | La tolerancia de distancia: la similitud cae con la distancia como una campana |
| Oficial / sin dorsal / solo campo | Atributos exigidos: rol + equipo + dorsal / rol + equipo / ninguno |
| 22,3 y 63,8 | Sistema base de SoccerNet y mejor sistema del reto de 2024 (con dorsal) |

**Validación cruzada**

| Número | Qué significa |
|---|---|
| sₖ | Resultado (aquí, la ganancia) en el partido apartado en la iteración k |
| Media | La nota típica de la regla de selección |
| σ_CV | Cuánto varía entre partidos. **No es un intervalo de confianza** |

---

## 7. Los resultados finales, número a número

La salida de `evaluar_soccernet.py --conjunto test_independiente` (E22), explicada línea a línea:

| Línea de la salida | Valor | Qué significa | Ojo con… |
|---|---|---|---|
| `error_mediana_m` (media de los clips) | 1,9 m | Media de los errores medianos de los 33 clips | Es la **media** de las medianas; la **mediana** de las medianas es 1,65 m. La media sube por clips malos como SNGS-191 (8,57 m) |
| `error_menos_1m_pct` | 34,6 % | Un tercio de las posiciones están a menos de 1 m | — |
| `detectadas_pct` | 75,9 % | YOLO encuentra 3 de cada 4 personas reales | El detector no se reentrenó; va del 40 % al 93 % según el clip |
| `equipos_acierto_pct` | 99,0 % | Equipo correcto en 99 de cada 100 detecciones de jugadores | Lo que mejor generaliza |
| `reid_bien_pct` / `reid_otro_pct` | 45,5 % / 4,8 % | El seguidor completo: recall y falsos positivos | El denominador son los fotogramas con el jugador detectado |
| `tracker_bien_pct` / `tracker_otro_pct` | 46,9 % / 5,4 % | Seguir solo con el número del tracker (ya unido) | Acierta algo más pero se equivoca más: el seguidor actúa de freno |
| Sentido de ataque | 27 de 33 | Clips con la dirección de ataque correcta | Falla cuando no se ve al portero |
| GS-HOTA oficial | 14,5 (DetA 5,4 · AssA 39,0) | Con dorsal exigido | DetA casi 0 porque no leemos dorsales |
| GS-HOTA sin dorsal | 31,2 (DetA 29,2 · AssA 33,8) | Rol y equipo exigidos | Antes 21,4 (con otros clips: orientativo) |
| GS-HOTA solo campo | 37,1 (DetA 39,4 · AssA 35,3) | Solo posición e identidad | — |

**Por partido** (los clips de un partido no son independientes; con 2 partidos no hay intervalo que valga):

| | Partido 8 (19 clips) | Partido 11 (14 clips, pista de atletismo) |
|---|---|---|
| Error mediano | 0,95 m | 2,21 m |
| Seguidor: bien / de otro | 39,1 % / 4,6 % | 54,2 % / 5,0 % |
| Solo el número: bien / de otro | 37,6 % / 3,8 % | 59,5 % / 7,5 % |
| Cambios de número por jugador | 4,45 | 3,51 |
| Equipos | 98,7 % | 99,4 % |

**Mucha diferencia entre clips:** el seguidor va del **9,5 %** (SNGS-138, con 4,5 m de error de posición) al **86,9 %**
(SNGS-188). La media esconde clips en los que el sistema casi no sirve; los peores coinciden con mala posición o con
muchas oclusiones.

**En una frase para la defensa:** *"Cuando damos la posición de un jugador, 9 de cada 10 veces es la suya; la tenemos
el 45 % del tiempo que está en imagen y lo detectamos, y lo medimos una sola vez en partidos que no usamos para decidir nada."*

---

## 8. Qué probamos y descartamos

| Alternativa | Tema | Por qué se descartó | Evidencia |
|---|---|---|---|
| Modelo de puntos de Roboflow sin reentrenar | RN 5 | 7,80 m de error con la cámara cerrada | E7, E8 |
| Fine-tuning completo del modelo de puntos | RN 5 · ML 5 | Overfitting: 1,26 m frente a 1,14 m; el hueco de las curvas crece | E9, D10 |
| Mínimo de 6 inliers | ML 5 | Algo más preciso, pero posición solo en el 59 % de los fotogramas | E9, D11 |
| ResNet-18 de ImageNet como huella | RN 5 | No distingue compañeros (AUC 0,48) | E15 |
| OSNet de peatones | RN 5 | Preentrenada con otros datos: 45,8 % entre compañeros | E15 |
| DINOv2 (modelo fundacional) | RN 7 | Sabe "qué" es, no "quién": 46,9 %, AUC 0,49 | E15 |
| OSNet de fútbol | ML 5 | Empate con la de deportes y riesgo de que viera nuestros partidos | D25 |
| Color del torso en las huellas de OSNet | ML 2 | Es igual para todo el equipo: con OSNet deportes, 72,0 → 68,5 % | E15 |
| Seguidor "normal" sin límite de tiempo (D18c) | ML 5 | Con 1 partido parecía bien; con 4, un 9-10 % de otro jugador | E15 |
| Color con brillo (`hsv`) y con corrección de luz (`vonkries`) | ML 2 | Sol y sombra / rompía dos partidos | E19, D24 |
| ByteTrack (también con más memoria), OC-SORT, C-BIoU, BoT-SORT | ML 5 | McByte gana con la regla fijada; BoT-SORT casi empata | E20, D26 |
| Unir más trozos (τ 0,45-0,65) | ML 5 | Hasta 57 % bien, pero 7-10 % de otro jugador | E21, D28 |
| Elegir por F1 | ML 5 | Habría aceptado casi el triple de posiciones de otro jugador | 3.5.6 |
| Rellenar los huecos de posición (imputar) | ML 5 | Daría números sin medir; mejor "sin dato" y avisar | 3.5.8 |
| Leer dorsales | RN 5 | Aparcado: casi nunca se ven y quedaba poco tiempo | E16, D23 |

---

## 9. Límites y trabajo futuro

| Límite | Cifra | Idea del curso para atacarlo |
|---|---|---|
| Pocos partidos para decidir y medir | 4 + 2 partidos | Más grupos para una validación cruzada por partidos real y bootstrap con ≥ 5 partidos (ML 5) |
| El ajuste fino de la unión no es estable | ±2,3 puntos entre partidos | Elegir τ con más partidos (ML 5) |
| Estadios poco vistos | 2,2 m frente a 0,9 m | Más variedad de datos: no extrapolar (ML 1) |
| Compañeros con la misma camiseta | AUC 0,69 | Ajustar OSNet con identidades de SoccerNet (fine-tuning, RN 5); dorsales (cabeza nueva, RN 5); mirar con Grad-CAM qué usa la red |
| El detector no se reentrenó | 76 % de personas detectadas | Fine-tuning con las cajas de SoccerNet, como el modelo de puntos (RN 5) |
| Clasificar planos en vídeos largos | Dos reglas a mano | CLIP zero-shot con opción "otra cosa" (RN 7) |
| Momentos importantes del partido | — | Audio de la retransmisión con espectrogramas (RN 6) |
| Medida del campo | Hay que darla con `--campo` | Estimarla ajustando un modelo a los puntos del campo (ML 1) |
| Tiempo real | ~3 min por 30 s de vídeo | Redes más pequeñas (menos parámetros, RN 4) |

---

## 10. Preguntas probables en la defensa

**¿Vuestro modelo está sobreajustado?**
El modelo de puntos con el backbone congelado, no: sus curvas de entrenamiento y validación van juntas, y en partidos
nuevos el error es parecido al de validación (0,90 frente a 0,80 m). El fine-tuning completo sí lo estaba, y por eso
lo descartamos (3.5.3). En las decisiones, la mejora de decidir (+8,4) se repite en el test (+8,2) (3.5.12).

**¿Por qué no hicisteis validación cruzada?**
Separamos por partido, que es la validación agrupada del Tema 5, y todos los candidatos se compararon con los mismos
68 clips exigiendo mejorar en 3 de 4 partidos. Además repetimos las dos últimas decisiones dejando fuera un partido
cada vez: el tracker sale robusto (+4,7 ± 1,0) y el ajuste fino de la unión no tanto (+2,2 ± 2,3) (3.5.7).

**¿Por qué no elegís por accuracy o por F1?**
No hay verdaderos negativos útiles, así que la accuracy no tiene sentido; y el F1 pesa igual los dos errores. Para
nosotros dar la posición de otro jugador es mucho peor que no dar nada, porque no se nota. El criterio fue máximo
recall con menos de un 5 % de falsos positivos, fijado antes (3.5.4, 3.5.6).

**Si el mAP del fine-tuning completo es mayor, ¿por qué no lo usáis?**
Porque el mAP mide píxeles en imágenes de un partido que el modelo conoce, y nuestro objetivo son metros en partidos
nuevos. Con esa métrica gana el congelado (3.5.4).

**¿Qué es τ y cómo lo elegisteis?**
El umbral de distancia entre huellas para decir "es él". Primero con FAR y FRR (como en la práctica de reconocimiento
facial) y después con el sistema entero en los 4 partidos de decidir, con una regla fijada antes (3.2, 3.5.11).

**El profesor propuso modelos fundacionales: ¿por qué no DINOv2?**
Lo probamos: reconoce al jugador entre sus compañeros un 46,9 % de las veces, como la ResNet; OSNet deportes, un
72,0 %. Un modelo general sabe qué hay en la imagen, no quién es cuando todos visten igual (4.5).

**¿Habéis mirado el test?**
Sí, cuatro veces antes de la medición final, y está apuntado. Nunca elegimos nada con él, pero por eso la medición
final se hizo una sola vez, con todo congelado y solo con los dos partidos que nadie había tocado (3.5.2).

**45,5 % parece poco.**
Es una medida muy estricta: seguir a un jugador elegido sin ayuda durante todo el clip. Lo importante es que, cuando
damos su posición, acertamos 9 de cada 10 veces. El resto del tiempo decimos "no sé" en vez de inventar (7).

**¿Por qué congelasteis el backbone?**
Pocos datos (3.365 imágenes) y la misma tarea que el modelo original: el Tema 5 recomienda abrir pocas capas. Lo
comprobamos midiendo en metros (4.4).

**¿Qué parte del sistema "aprende" y qué parte son reglas?**
Aprenden las redes (detector, puntos del campo, huellas) y los modelos de los equipos (K-Means y KNN dentro de cada
vídeo). Las reglas físicas (10 m/s, no estar dos veces a la vez) y los umbrales son hiperparámetros elegidos con
validación (3.5.1).

**¿Por qué la métrica oficial es tan baja?**
Porque exige acertar el dorsal y no los leemos: el DetA oficial es 5,4. Sin exigir el dorsal sacamos 31,2 (6, 7).

**¿Qué haríais con más tiempo?**
Más partidos para decidir y medir; ajustar OSNet con identidades de SoccerNet; reentrenar el detector; y leer
dorsales (9).

