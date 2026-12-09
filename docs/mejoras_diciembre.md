# Mejoras de diciembre: re-identificación, dorsales, vídeos largos y más estadios

> El hilo completo (por qué se hizo cada cosa y qué se decidió) está en [`bitacora.md`](bitacora.md).

> Parte de Daniel. Objetivo: que la demo con un vídeo largo (10-15 min) funcione. Hoy el seguidor
> prudente da por perdido al jugador si desaparece más de 0,5 s, y en un vídeo de televisión eso
> pasa en el primer minuto (cortes de cámara, repeticiones, el jugador sale del plano).
> Las cifras se rellenan al ejecutar cada herramienta en el PC con GPU.

## 1. Modelos de re-identificación (propuesta del profesor: OSNet y modelos fundacionales)

**Problema medido:** con ResNet-18 de ImageNet + color, la huella de un compañero de la misma camiseta
está a 0,57 de la galería del jugador y la suya a 0,58-0,63. La red no sabe distinguir personas,
solo objetos.

**Qué se compara** (`src/reid_modelos.py`, `tools/comparar_reid.py`), cada uno solo y con el color del torso:

| Modelo | Qué es |
|---|---|
| `resnet18` | ResNet-18 de ImageNet (lo que teníamos) |
| `osnet_msmt17` | OSNet x1.0 (Zhou et al., ICCV 2019), red diseñada para re-identificar personas, entrenada con MSMT17 (peatones) |
| `osnet_sportsmot` | OSNet x1.0 ajustada con SportsMOT (deportes) |
| `osnet_soccernet` | OSNet x1.0 ajustada con recortes de SoccerNet |
| `dinov2` | DINOv2 ViT-S/14 (Meta, 2023): modelo fundacional general, aprendido sin etiquetas; no es de re-ID |

Pesos de OSNet: librería `reid` de Roboflow (versión fijada a 0.1.0). DINOv2: `timm`.

**Prueba 1 (solo la huella):** cajas reales de SoccerNet (SNGS-116 a 125). Para cada jugador y momento,
¿su huella se parece más a la suya de hace 2-10 s que a la de sus compañeros? Azar ≈ 1/11.

Resultado (`python tools/comparar_reid.py`, 10 clips, azar entre compañeros 11,7 %):

| Modelo | Rank-1 entre todos | Rank-1 entre compañeros | AUC vs compañero | AUC vs rival | tau |
|---|---|---|---|---|---|
| **osnet_soccernet** | **87,1 %** | **87,5 %** | **0,842** | 0,967 | 0,558 |
| osnet_soccernet + color | 83,4 % | 84,0 % | 0,788 | 0,976 | 0,506 |
| osnet_sportsmot | 74,8 % | 75,5 % | 0,708 | 0,938 | 0,562 |
| osnet_sportsmot + color | 72,0 % | 72,5 % | 0,673 | 0,966 | 0,568 |
| osnet_msmt17 + color | 53,0 % | 53,7 % | 0,543 | 0,950 | 0,637 |
| dinov2 + color | 51,1 % | 51,7 % | 0,523 | 0,926 | 0,635 |
| osnet_msmt17 | 48,1 % | 49,3 % | 0,513 | 0,893 | 0,651 |
| dinov2 | 45,7 % | 49,1 % | 0,497 | 0,629 | 0,524 |
| resnet18 + color (lo que usábamos) | 48,4 % | 48,9 % | 0,507 | 0,941 | 0,593 |
| resnet18 | 41,0 % | 42,1 % | 0,466 | 0,710 | 0,533 |

**Lectura:**
- Un modelo de re-identificación ajustado con fútbol casi **duplica** el acierto entre compañeros
  (48,9 → 87,5 %). La AUC frente a un compañero pasa de 0,51 (azar: nuestra huella no los separaba) a 0,84.
- **Lo que importa es el dominio, no solo que sea "de re-ID"**: la misma red OSNet entrenada con peatones
  (MSMT17) apenas mejora a la ResNet (53,7 frente a 48,9 %); con deportes, 75,5 %; con fútbol, 87,5 %.
- **Un modelo fundacional general (DINOv2) no basta**: 51,7 %, como la ResNet. Sus rasgos son buenos para
  "qué objeto es", no para "qué persona concreta es" con la misma ropa.
- **El color del torso ayuda a las redes genéricas y estorba a las de deportes**: es igual para todo el
  equipo, así que no distingue compañeros y diluye lo que sí los distingue. El sistema usa cada modelo
  en su mejor variante (`COLOR_EN_REID` en `src/reid_modelos.py`). Para equipos se sigue usando el color.
- Frente a rivales todos los modelos con color van bien (AUC ≥ 0,93): el problema siempre fueron los compañeros.

**Prueba 2 (seguidor entero):** ver la etapa E15 de [`bitacora.md`](bitacora.md#e15--re-identificación-con-osnet-y-modelos-fundacionales): OSNet fútbol en modo normal, 42,4 % bien y 4,5 % de otro jugador (ResNet + color: 31,5 % y 25,5 %).

Ojo al leer `osnet_soccernet`: se ajustó con recortes de SoccerNet; no sabemos si alguno de nuestros
clips de evaluación estaba en su entrenamiento, así que su resultado podría ser optimista.

## 2. Lectura de dorsales

El dorsal es la única señal fiable para separar a dos compañeros, y la que permite recuperar al
jugador tras un corte. También lo pide la métrica oficial GS-HOTA (sin él sacábamos 11,1 frente a 21,4).

- `src/dorsales.py`: ResNet-18 con dos salidas (decenas: 0-9 o "ninguna"; unidades: 0-9). P(23) = P(2)·P(3).
  Comparte lo aprendido entre números y puede leer números poco vistos.
- Se entrena con los dorsales de SoccerNet (`tools/recortes_dorsales.py`, `tools/entrenar_dorsales.py`). SoccerNet
  pone el dorsal al track entero, también cuando no se ve: etiquetas con ruido. Por eso no se decide por
  un fotograma: cada track vota solo con los fotogramas legibles (probabilidad ≥ 0,6), con al menos 3, y
  el ganador necesita el 60 % del voto.
- Seguidor (`seguir_jugador(..., dorsales=)`): un track con otro dorsal nunca se acepta; uno con su dorsal se
  acepta aunque lleve mucho tiempo perdido o haya habido un corte.
- `main.py`: fase nueva `dorsales` (se salta si no existe `models/dorsales.pt`). `exportar_gsr` exporta el dorsal.

| Medida (SNGS-116 a 125) | Resultado |
|---|---|
| Jugadores bien leídos con cajas reales | *[pendiente]* |
| Tracks nuestros con dorsal / mal leídos | *[pendiente: `tools/evaluar_dorsales.py`]* |
| Seguidor prudente sin → con dorsal (bien / de otro) | *[pendiente]* |
| GS-HOTA oficial con dorsal | *[pendiente: `tools/gs_hota.py`]* |

## 3. Vídeos largos de televisión

- `src/planos.py`: detector de cortes de cámara por histograma de color. En plano continuo la distancia
  entre fotogramas no pasa de 0,13 y un corte da ~0,8; umbral 0,35. En cada corte se reinician el tracker
  (con números nuevos, sin repetir) y la homografía.
- Cada plano se clasifica como de la cámara principal si la homografía es válida al menos la mitad del
  tiempo y los jugadores son pequeños (≤ 25 % del alto de la imagen). Las posiciones de primeros planos,
  banquillo o público se descartan. Un vídeo de un solo plano no se toca.
- Huellas en float16 (15 min ≈ 0,65 GB en vez de 1,3 GB) y tiempo restante estimado durante el proceso.
- **Límite:** las repeticiones con la cámara principal y los fundidos suaves no se detectan.

## 4. Más estadios para el modelo de puntos

El test final mostró 4,4 m de error en un estadio que el modelo no había visto. No usábamos el split
*validation* de SoccerNet (58 clips). `tools/etiquetas_puntos_soccernet.py --split train valid` y
`tools/entrenar_puntos.py --congelar --nombre congelado_v2`. Nunca se entrena con el split test.

| Modelo de puntos | Error mediano 116-125 | Error SNGS-187 a 200 |
|---|---|---|
| congelado (train, 50 clips) | 1,18 m | 4,44 m |
| **congelado_v2 (train + valid)** | **0,80 m** | **2,22 m** |

(Mediana de los errores medianos por clip, `evaluar_homografia.py --min_inliers 4`. Detalle en la etapa E18 de la bitácora.)

Si se usa el test (126-200) para comparar v1 y v2, se dirá en la memoria que es una segunda mirada al test.
