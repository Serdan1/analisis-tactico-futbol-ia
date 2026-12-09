# Análisis táctico de fútbol con Visión Artificial e IA Generativa

Proyecto final de la asignatura de Inteligencia Artificial (UNIE). Presentación: **jueves 17 de diciembre de 2026**.

A partir del **vídeo de un partido**, el sistema sigue a un **jugador elegido con un clic**, calcula dónde ha estado
en metros, cuánto ha corrido, sus sprints y sus zonas, y una **IA generativa** (Llama 3.1, en local) redacta un
**informe escrito** que un verificador comprueba cifra a cifra.

```mermaid
flowchart LR
    V["🎥 Vídeo"] --> A["1 · VER (Dani)<br/>YOLOv8x detecta · McByte sigue<br/>puntos del campo → metros<br/>OSNet + galería reconoce al jugador"]
    A -->|"posiciones.csv"| B["2 · MEDIR (Alex)<br/>suavizado, distancia, velocidad,<br/>sprints, zonas · 6 figuras"]
    B -->|"metricas.json"| C["3 · CONTAR (Pablo)<br/>IA generativa: Llama 3.1 redacta<br/>y un verificador comprueba cada cifra"]
    C --> I["📄 informe.md"]
```

## Resultados

Medidos **una sola vez**, con todo congelado, en 33 clips de 2 partidos de SoccerNet que no se usaron para decidir
nada (etapa E22 de la bitácora):

| Qué | Cifra |
|---|---|
| Precisión al seguir al jugador (cuando damos su posición, es la suya) | **90,5 %** |
| Tiempo con su posición correcta (el resto, «sin dato» en vez de inventar) | **45,5 %** (antes 37,3 %) |
| Error mediano de posición | **1,65 m** (empezamos en 7,80 m) |
| Equipos bien separados | **99,0 %** |
| Métrica oficial GS-HOTA sin contar el dorsal | **31,2** (antes 21,4) |
| Cifras sin respaldo en el informe del ensayo final de la demo | **0** |

## Documentación

| Para… | Documento |
|---|---|
| Estudiar el proyecto entero (datos, modelos, código, IA generativa, resultados, temario y 25 preguntas) | [`docs/Guia_estudio_final.pdf`](docs/Guia_estudio_final.pdf) |
| Verlo en dos páginas | [`docs/Resumen_proyecto.pdf`](docs/Resumen_proyecto.pdf) |
| La historia completa, con cada prueba (E1-E26) y cada decisión (D1-D29) | [`docs/bitacora.md`](docs/bitacora.md) |
| Todo lo usado, explicado con el temario de ML y de redes neuronales | [`docs/memoria_final.md`](docs/memoria_final.md) |
| Las cifras de evaluación frente al estado del arte | [`docs/memoria_evaluacion.md`](docs/memoria_evaluacion.md) |
| Hacer la demo de la presentación, con su guion y qué hacer si falla | [`docs/guia_demo.md`](docs/guia_demo.md) |
| Las columnas y claves de los ficheros que unen las tres partes | [`docs/formatos.md`](docs/formatos.md) |
| El plan y la guía del inicio del proyecto (noviembre) | [`docs/Plan_de_trabajo_equipo.pdf`](docs/Plan_de_trabajo_equipo.pdf) · [`docs/Guia_estudio_proyecto_IA_futbol.pdf`](docs/Guia_estudio_proyecto_IA_futbol.pdf) |

Por el acuerdo de uso (NDA) de SoccerNet, en el repositorio no hay ninguna imagen de sus vídeos: solo gráficas con
nuestros números y fotogramas del clip de desarrollo. **Nunca se suben vídeos, datos, pesos de modelos ni `.env`**
(`data/`, `models/`, `outputs/` y `runs/` están en `.gitignore`).

## Equipo

| Persona | Parte | Entrada → salida |
|---|---|---|
| Dani ([@Serdan1](https://github.com/Serdan1)) | Visión: detección, homografía, tracker, re-identificación, equipos, integración (`main.py`) y evaluación | vídeo → `posiciones.csv` |
| Alex ([@alex6036](https://github.com/alex6036)) | Métricas, sprints, zonas y figuras | `posiciones.csv` → `metricas.json` + figuras |
| Pablo ([@pablousky4](https://github.com/pablousky4)) | IA generativa: prompt, LLM y verificador de cifras | `metricas.json` → `informe.md` |

## Cómo funciona, por dentro

`main.py` encadena 7 fases. Cada una guarda su resultado en `outputs/<clip>/` y la siguiente lo lee, así que se
puede repetir solo una parte con `--desde`:

| Fase | Qué hace | Modelo o técnica | Resultado |
|---|---|---|---|
| `video` | Detecta personas, las sigue y pasa sus pies a metros | YOLOv8x · McByte (compensa la cámara) · 32 puntos del campo (YOLOv8x-pose reentrenado) + homografía con RANSAC · detector de cortes | `posiciones_todos.csv`, `homografia.csv` |
| `huellas` | Una huella de 512 números por recorte y unión de trozos del mismo jugador | OSNet deportes · τ = 0,35 | `embeddings.npy`, `uniones.csv` |
| `equipos` | Equipo de cada jugador y hacia dónde ataca | K-Means propone, KNN (k = 5) decide · porteros | `equipos.csv`, `equipos.json` |
| `dorsales` | Lector de dorsales (código listo, sin entrenar: se salta) | — | — |
| `jugador` | Sigue al jugador elegido sin perderlo | Galería de 5 huellas + τ = 0,562, como un reconocimiento facial | `posiciones.csv`, `seguidor.csv` |
| `metricas` | Distancia, velocidad, sprints, 18 zonas, área rival (Alex) | Savitzky-Golay de 1 s | `metricas.json`, `figuras/` |
| `informe` | Informe escrito y verificación de cada cifra (Pablo) | Llama 3.1 8B en Ollama, temperatura 0,2 · verificador | `informe.md` |

Al final se escribe `resumen.json` con lo más importante de la ejecución.

## Estructura

```
├── main.py                    # ejecuta todo el sistema
├── src/
│   ├── posiciones.py          # vídeo → posiciones en metros de todos (YOLO, tracker, homografía)   (Dani)
│   ├── fase2_homografia.py    # 32 puntos del campo, homografía + RANSAC, píxeles → metros        (Dani)
│   ├── trackers_mot.py        # los 6 trackers comparados; McByte por defecto                       (Dani)
│   ├── planos.py              # cortes de cámara y planos no tácticos                               (Dani)
│   ├── reid_modelos.py        # OSNet, ResNet-18 y DINOv2; τ y reglas del seguidor                  (Dani)
│   ├── unir_trozos.py         # unir los trozos de trayectoria del mismo jugador                    (Dani)
│   ├── fase1_equipos.py       # equipos (K-Means + KNN) y sentido de ataque                         (Dani)
│   ├── fase1_tracking.py      # elegir al jugador con un clic y seguirlo (galería + τ)              (Dani)
│   ├── dorsales.py            # lector de dorsales (preparado, sin entrenar)                        (Dani)
│   ├── evaluacion_soccernet.py, exportar_gsr.py  # medir con la verdad de SoccerNet                (Dani)
│   ├── fase2_metricas.py      # distancia, velocidad, sprints, zonas, área                         (Alex)
│   ├── visualizaciones.py     # las 6 figuras                                                      (Alex)
│   ├── fase3_informe.py       # prompt, llamada al LLM y verificador de cifras                     (Pablo)
│   └── utils.py
├── tools/                     # experimentos y utilidades (evaluar, comparar trackers, revisar la re-ID…)
├── tests/                     # 76 pruebas automáticas (python -m pytest -q tests)
├── examples/                  # ficheros de ejemplo para trabajar en paralelo
├── notebooks/                 # pruebas de homografía, re-ID y equipos
├── docs/                      # bitácora, memoria, guías, formatos y figuras
├── data/                      # clips y datasets (NO se suben)
├── models/                    # pesos .pt (NO se suben)
└── outputs/                   # resultados (NO se suben)
```

## Instalación

Python 3.10+ y GPU NVIDIA con CUDA (recomendado). Instala primero PyTorch con CUDA siguiendo
https://pytorch.org/get-started/locally/ y después el resto:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   ·   Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
pip install git+https://github.com/roboflow/sports.git
```

Para el informe hace falta [Ollama](https://ollama.com) con el modelo descargado (una vez, ~4,9 GB):

```bash
ollama pull llama3.1
```

Opcional: `LLM_PROVIDER=openai` y `OPENAI_API_KEY` para usar la API de OpenAI en vez de Ollama.

## Uso

```bash
python main.py --video data/clips/2e57b9_0.mp4 --clic          # todo, eligiendo al jugador con un clic
python main.py --video data/clips/2e57b9_0.mp4 --track_id 7    # todo, con el número del jugador
```

| Opción | Para qué |
|---|---|
| `--desde FASE` / `--hasta FASE` | Repetir solo unas fases (`video`, `huellas`, `equipos`, `dorsales`, `jugador`, `metricas`, `informe`) |
| `--rapido` | Media precisión en la GPU y lectura en paralelo: más rápido en vídeos largos |
| `--campo 100x64` | Medidas reales del campo si no mide 105 × 68 |
| `--frame_inicio N` | Elegir al jugador en el fotograma N en vez del primero |
| `--ataca_izquierda` / `--ataca_derecha` | Forzar el sentido de ataque si no se ve ningún portero |
| `--tau` · `--reid` · `--tracker` | Cambiar el umbral, el modelo de huellas (OSNet deportes) o el tracker (McByte) |
| `--recuperar` | **Experimental** (E26): recuperar al jugador sin límite de tiempo. No se usa para ningún resultado |

Herramientas útiles: `tools/evaluar_soccernet.py` (medir con SoccerNet), `tools/comparar_trackers.py`,
`tools/revisar_reid.py --video_control` (revisar a mano cada cambio de número) y `tools/figuras_bitacora.py`
(regenerar las gráficas). Pruebas: `python -m pytest -q tests`.

## Diagrama de uso

```mermaid
flowchart TB
    U(["👤 Usuario"]) --> P0["Preparar el entorno<br/>activar .venv · ollama pull llama3.1"]
    P0 --> Q{"¿El vídeo ya está<br/>procesado hasta equipos?"}
    Q -->|"no"| L["Parte lenta (GPU, ~3 min por 30 s)<br/>python main.py --video V --desde video --hasta equipos --rapido"]
    L --> R
    Q -->|"sí"| R["Parte rápida (~1 min)<br/>python main.py --video V --clic --desde jugador"]
    R --> C["🖱️ Clic sobre el jugador + Enter"]
    C --> S["Fase 5: lo sigue → posiciones.csv"]
    S --> M["Fase 6: métricas y 6 figuras → metricas.json"]
    M --> O{"¿Ollama abierto?"}
    O -->|"sí"| IN["Fase 7: Llama 3.1 redacta<br/>y el verificador comprueba → informe.md"]
    O -->|"no"| PT["Se guarda prompt.txt<br/>para generarlo después"]
    IN --> RES["📂 outputs/nombre_del_clip/<br/>posiciones.csv · metricas.json · figuras/ · informe.md · resumen.json"]
    PT --> RES
    RES --> OTRO{"¿Otro jugador?"}
    OTRO -->|"sí"| R
```

## Código para hacer la demo

Paso a paso, con el guion y qué hacer si algo falla: [`docs/guia_demo.md`](docs/guia_demo.md).

**1. Entrar en el entorno** (PowerShell, en la carpeta del proyecto):

```powershell
cd "C:\Users\Dani\Documents\Informatica\Ingeniería Informática\3ro\Inteligencia artifical\Prácticas\Actividad evaluable 4\analisis-tactico-futbol-ia"
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
git pull
```

**2. El día antes: la parte lenta** (unos 3 minutos con la GPU):

```powershell
python main.py --video data/clips/2e57b9_0.mp4 --desde video --hasta equipos --rapido
```

**3. Antes de empezar la presentación: «calentar» el modelo de lenguaje**

```powershell
ollama run llama3.1 "hola"
explorer outputs\2e57b9_0\figuras
```

**4. En directo: elegir al jugador y generar el informe** (~70 s; el informe tarda ~1 min, mientras Alex enseña las figuras):

```powershell
python main.py --video data/clips/2e57b9_0.mp4 --clic --desde jugador
```

**5. Enseñar los resultados**

```powershell
start outputs\2e57b9_0\figuras\trayectoria.png
start outputs\2e57b9_0\figuras\heatmap.png
start outputs\2e57b9_0\figuras\zonas.png
notepad outputs\2e57b9_0\informe.md
```

Si algo falla: vídeo de respaldo `demo_respaldo.mp4` en el escritorio.
