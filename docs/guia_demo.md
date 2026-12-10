# Guía de la demo (presentación del 17 de diciembre)

Esta guía es para que cualquiera de los tres pueda hacer la demo sin conocer el código por dentro.
Dura **2 minutos** dentro de los 15 de la presentación (diapositiva «Demo en directo»).

---

## 1. Cómo funciona el sistema, en una página

El programa es `main.py`. Recibe un vídeo y hace **7 fases seguidas**. Cada fase guarda su resultado
en `outputs/<clip>/` y la siguiente lo lee. Por eso se puede **empezar desde la mitad** (`--desde`)
reutilizando lo que ya está calculado: es el truco de la demo.

```mermaid
flowchart TB
    V["clip .mp4"] --> F1
    subgraph LENTO["Lento (minutos, GPU) · se hace ANTES de la clase"]
        F1["1 video<br/>YOLO detecta personas · McByte les pone número<br/>puntos del campo → homografía (píxeles → metros)"]
        F2["2 huellas<br/>OSNet: un vector de 512 números por persona<br/>+ unión de trozos del mismo jugador"]
        F3["3 equipos<br/>color de camiseta → K-Means + KNN<br/>sentido de ataque"]
        F1 --> F2 --> F3
    end
    subgraph RAPIDO["Rápido (segundos) · se hace EN DIRECTO"]
        F5["5 jugador<br/>clic sobre un jugador → seguidor con galería<br/>→ posiciones.csv"]
        F6["6 metricas (Alex)<br/>suavizado, distancia, velocidad, sprints, zonas<br/>→ metricas.json + figuras"]
        F7["7 informe (Pablo)<br/>Llama 3.1 en Ollama + verificador de cifras<br/>→ informe.md"]
        F5 --> F6 --> F7
    end
    F3 --> F5
```

(La fase 4, dorsales, se salta sola porque no tenemos `models/dorsales.pt`: sale un aviso, es normal.)

| Archivo en `outputs/2e57b9_0/` | Qué es | Quién lo enseña |
|---|---|---|
| `posiciones_todos.csv` | todas las personas, fotograma a fotograma, en metros | Daniel |
| `equipos.csv` | a qué equipo pertenece cada número | Daniel |
| `posiciones.csv` | **el jugador elegido**: frame, x, y en metros | Daniel |
| `metricas.json` | distancia, velocidades, sprints, zonas… | Alex |
| `figuras/*.png` | trayectoria, mapa de calor, zonas, velocidad… | Alex |
| `informe.md` | el informe escrito por el modelo de lenguaje | Pablo |

---

## 2. El día antes (en el portátil que se lleve a clase)

Abre PowerShell y entra en el entorno:

```powershell
cd "C:\Users\Dani\Documents\Informatica\Ingeniería Informática\3ro\Inteligencia artifical\Prácticas\Actividad evaluable 4\analisis-tactico-futbol-ia"
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
git pull
```

**Paso A. Calcular la parte lenta** (unos 3 minutos con la GPU). Solo las fases 1-3, sin elegir jugador:

```powershell
python main.py --video data/clips/2e57b9_0.mp4 --desde video --hasta equipos --rapido
```

`--desde video` obliga a rehacerlo todo con el sistema final (McByte + unión de trozos), aunque haya
resultados antiguos en `outputs/2e57b9_0/` de versiones anteriores.

Al terminar deben existir `outputs/2e57b9_0/posiciones_todos.csv`, `equipos.csv` y `huellas.json`.

**Paso B. Comprobar Ollama** (el modelo de lenguaje de Pablo):

```powershell
ollama list            # debe aparecer llama3.1
ollama run llama3.1 "hola"   # la primera vez tarda en cargar; luego ya va rápido
```

Si `llama3.1` no aparece: `ollama pull llama3.1` (descarga de unos 5 GB; hacerlo en casa, no en la clase).

**Paso C. Ensayar la demo completa** (sección 3) al menos **dos veces**, cronometrando.

**Paso D. Grabar el vídeo de respaldo** mientras se ensaya, con la Herramienta Recortes de Windows 11
(`Win + Shift + R`, se elige la pantalla entera). Graba toda la pantalla, así que salen PowerShell, la
ventana del clic, las figuras y el informe. (La barra de juegos, `Win + Alt + R`, solo graba una ventana:
no sirve, porque en la demo se cambia de ventana). Guárdalo como `demo_respaldo.mp4` en el escritorio.
**No se sube a GitHub** (sale el clip de Roboflow).

**Paso E. Dejar preparado lo que se va a abrir**, para no buscar carpetas delante del profesor:

- Una ventana de PowerShell ya dentro del entorno (el `.venv` activado), con la letra grande
  (`Ctrl` + rueda del ratón).
- Una ventana del Explorador abierta en `outputs\2e57b9_0\`.
- El vídeo de respaldo en el escritorio.

---

## 3. La demo en clase, paso a paso (2 minutos)

| Tiempo | Quién | Qué se hace | Qué se dice |
|---|---|---|---|
| 0:00 | Daniel | Escribe el comando (abajo) y pulsa Enter | «Este clip de 30 s ya lo hemos pasado por YOLO, porque la detección tarda unos 3 minutos. Ahora elijo al jugador.» |
| 0:15 | Daniel | Se abre el primer fotograma: **clic** sobre un jugador (se marca en verde) y **Enter** | «Le hago clic y el sistema lo seguirá todo el clip, aunque el tracker le cambie el número.» |
| 0:30 | Daniel | En la consola salen las fases 5 y 6 (unos 15 s) | «Aquí calcula su posición en metros en cada fotograma: es posiciones.csv.» |
| 0:45 | Alex | **Mientras la fase 7 trabaja** (el informe tarda ~55 s), abre `figuras\trayectoria.png`, `heatmap.png` y `zonas.png` | «Las figuras ya están: por dónde se ha movido, dónde ha estado más tiempo y qué % del tiempo en cada zona.» |
| 1:40 | Pablo | Cuando sale `Informe guardado`, abre `informe.md` | «Este es el informe que escribe Llama 3.1 en local. Solo puede usar los números de metricas.json, y el verificador ha comprobado cada cifra: no ha salido ningún aviso.» |

El informe tarda **unos 55 s** aunque el modelo esté «calentado»: Llama 3.1 (8 000 millones de parámetros)
no cabe entero en los 4 GB de la GPU y parte se calcula en el procesador. Por eso Alex habla mientras tanto.

Alex: enseñad trayectoria, mapa de calor y zonas, **no** la gráfica de velocidad: la posición «tiembla» de
fotograma a fotograma y la curva tiene picos que no son físicos (es la limitación que cuenta la diapositiva
de métricas).

El comando de la demo:

```powershell
python main.py --video data/clips/2e57b9_0.mp4 --clic --desde jugador
```

- `--desde jugador`: empieza en la fase 5 y reutiliza las fases 1-3 ya calculadas.
- `--clic`: abre la ventana para elegir al jugador con el ratón.
- Elegid un jugador **grande y bien visible**, no uno en una esquina: se sigue mejor y las figuras quedan más claras.
  Ensayad con el mismo jugador para saber qué va a salir.

---

## 4. Qué puede fallar y qué hacer

| Síntoma | Por qué pasa | Qué hacer (sin dar explicaciones largas) |
|---|---|---|
| `Falta outputs\2e57b9_0\equipos.csv` | No se hizo el paso A en este portátil | Pasar al vídeo de respaldo |
| `⚠ El LLM no ha respondido` | Ollama no está abierto | Las métricas y figuras **sí** están. Pablo abre `prompt.txt` y explica: «este es el prompt; con Ollama abierto genera el informe». Luego el vídeo de respaldo |
| La ventana del clic no aparece | Ha quedado detrás de PowerShell | `Alt + Tab` |
| Se ha hecho clic en el jugador equivocado | — | Clic otra vez (cambia la selección) y luego Enter. `Esc` cancela |
| El informe tarda más de 30 s | Primera llamada: Ollama carga el modelo en memoria | Haber hecho el `ollama run llama3.1 "hola"` justo antes de empezar la presentación |
| Aviso de dorsales | No tenemos lector de dorsales entrenado | Es normal; ignorarlo |
| Cualquier otra cosa | — | «Tenemos la misma demo grabada» y poner `demo_respaldo.mp4` |

---

## 4 bis. Si el profesor trae su propio vídeo

El profesor traerá un vídeo de ~40 s, 1920 × 1080 y 25 fotogramas/s: el mismo formato que nuestro clip, así que
el sistema lo procesa igual. Lo único distinto es que **la parte lenta (fases 1-3) no está hecha**: con
`--desde jugador` daría `Falta ... equipos.csv`. Tarda unos **3,5 minutos**, más que el hueco de la demo, así que
se lanza **al empezar la presentación** y trabaja mientras hablamos.

**Nada más recibirlo** (portátil enchufado a la corriente):

```powershell
copy <ruta del vídeo del profesor> data\clips\profesor.mp4
python tools\comprobar_video.py --video data/clips/profesor.mp4
python main.py --video data/clips/profesor.mp4 --desde video --hasta equipos --rapido
```

`comprobar_video.py` tarda unos segundos: dice si OpenCV lo lee entero, su formato y cuánto tardará la parte
lenta. Si dice que no se puede abrir (códec H.265), se convierte con
`ffmpeg -i <vídeo> -c:v libx264 -crf 18 data\clips\profesor.mp4`.

Al terminar, mirar lo que imprime: el **% de fotogramas con homografía válida** y si encontró **hacia dónde ataca
cada equipo**. Si no lo encontró, en la demo se añade `--ataca_izquierda` o `--ataca_derecha`.

**En la demo** (igual que con nuestro clip):

```powershell
ollama run llama3.1 "hola"
python main.py --video data/clips/profesor.mp4 --clic --desde jugador
explorer outputs\profesor\figuras
notepad outputs\profesor\informe.md
```

| Si pasa esto | Qué hacer |
|---|---|
| En la ventana del clic no está el jugador que queremos (primer plano, repetición) | `Esc` y repetir con `--frame_inicio N` (N = segundo × 25) |
| La homografía es válida en menos del 80 % | Seguir: el informe ya lo avisa. Explicarlo: «son planos sin líneas del campo» |
| El campo no mide 105 × 68 y lo sabemos | Repetir la parte lenta con `--campo LARGOxANCHO` |
| No da tiempo a la parte lenta | Hacer la demo con nuestro clip y dejar el del profesor terminando para enseñarlo al final |

**Ensayo antes del jueves:** hacer todo esto con un clip que el portátil nunca haya procesado
(`data/clips/08fd33_0.mp4` sin su carpeta en `outputs/`), cronometrando.

---

## 5. Preguntas que pueden hacer durante la demo

- **¿Por qué no procesáis el vídeo en directo?** Porque YOLO a 1280 px tarda unos 3 minutos por cada 30 s
  de vídeo en una RTX 3050 Ti. Las fases están separadas justamente para no repetir lo lento.
- **¿Cómo sabe que es el mismo jugador si cambia de número?** Guarda 5 «fotos» (vectores de OSNet) del
  jugador elegido y compara cada candidato con ellas; si la distancia es menor que 0,562 es él. Es la misma
  idea que el reconocimiento facial del Tema de redes neuronales (galería + umbral).
- **¿Qué fiabilidad tiene?** En partidos que no usamos para decidir nada: el 45,5 % del tiempo damos su
  posición, y cuando la damos acierta el 90,5 % de las veces. Error mediano 1,65 m.
- **¿Y el vídeo largo?** Hemos procesado 9,5 minutos de un partido (37 min de cálculo): detecta los cortes de
  cámara sin falsos positivos. Los números están en la bitácora (E24).

Más preguntas y respuestas: `docs/memoria_final.md`, sección 10.
