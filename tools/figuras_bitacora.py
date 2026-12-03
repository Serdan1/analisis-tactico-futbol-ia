"""Gráficas de docs/bitacora.md a partir de los resultados medidos (sin imágenes de SoccerNet).

    python tools/figuras_bitacora.py

Los números vienen de las herramientas indicadas en cada figura (y en la bitácora);
están escritos aquí para que las gráficas se puedan rehacer sin volver a pasar los
modelos. Si se repite un experimento, se actualiza aquí el número y se ejecuta otra vez.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SALIDA = Path("docs/figuras")
AZUL, NARANJA, AQUA, AMARILLO, ROJO, GRIS, GRIS_C = ("#257de0", "#f47230", "#00b894", "#f2a600",
                                                     "#ec4647", "#8a8a8a", "#d0d0d0")
TEXTO, TEXTO2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GRIS, "axes.labelcolor": TEXTO2, "xtick.color": TEXTO2,
                     "ytick.color": TEXTO2, "axes.titlesize": 11, "axes.titleweight": "bold",
                     "axes.titlecolor": TEXTO, "grid.color": "#e6e6e6", "axes.axisbelow": True})


def guardar(fig, nombre):
    fig.tight_layout()
    fig.savefig(SALIDA / nombre, dpi=160)
    plt.close(fig)
    print("  ", SALIDA / nombre)


def coma(v, d=2):
    return f"{v:.{d}f}".replace(".", ",")


def diagnostico():
    """tools/evaluar_soccernet.py + evaluar_homografia.py, SNGS-116 a 125 (validación)."""
    etiquetas = ["Puntos de Roboflow\n(original)", "Corrección afín\n(diagnóstico)", "Reentrenado,\nfine-tuning completo",
                 "Reentrenado,\nbackbone congelado", "Puntos perfectos\n(techo)"]
    valores = [7.80, 0.82, 1.26, 1.14, 0.44]
    colores = [GRIS, GRIS_C, NARANJA, AZUL, GRIS_C]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    b = ax.bar(etiquetas, valores, color=colores, width=0.6)
    for r, v in zip(b, valores):
        ax.text(r.get_x() + r.get_width() / 2, v + 0.12, f"{coma(v)} m", ha="center", color=TEXTO, fontsize=9)
    ax.set_ylabel("error mediano (m)")
    ax.set_title("Error de posición de los jugadores · 10 clips de validación de SoccerNet")
    ax.yaxis.grid(True)
    guardar(fig, "diagnostico_homografia.png")


def camino_error():
    """tools/evaluar_homografia.py --min_inliers 4 sobre los 49 clips de test (mediana de las medianas por clip)."""
    etapas = ["Puntos de Roboflow", "Reentrenado\ncon train (50 clips)", "Reentrenado con train\n+ validation (más estadios)"]
    series = [("Validación (SNGS-116 a 125)", [8.03, 1.18, 0.80], AZUL),
              ("Test: estadios parecidos (25 clips)", [10.75, 1.47, 0.90], AQUA),
              ("Test: otro estadio (14 clips)", [7.36, 4.44, 2.22], NARANJA)]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    desplaz = {AZUL: -0.75, AQUA: 0.3, NARANJA: 0.3}     # para que no se pisen las etiquetas cercanas
    for nombre, v, c in series:
        ax.plot(range(3), v, color=c, lw=2, marker="o", ms=8, label=nombre)
        for i, y in enumerate(v[1:], 1):
            ax.text(i + 0.07, y + desplaz[c], f"{coma(y)} m", color=TEXTO, fontsize=8)
    ax.axhline(0.44, color=GRIS, ls="--", lw=1)
    ax.text(-0.15, 0.05, "techo con puntos perfectos: 0,44 m", ha="left", color=TEXTO2, fontsize=8)
    ax.set_xticks(range(3), etapas)
    ax.set_xlim(-0.2, 2.45)
    ax.set_ylim(0, 12)
    ax.set_ylabel("error mediano (m)")
    ax.set_title("Cómo ha cambiado el error de posición de los jugadores")
    ax.legend(frameon=False, fontsize=8.5)
    ax.yaxis.grid(True)
    guardar(fig, "camino_error.png")


def seguidor_modos():
    """tools/recalcular_con_modelo.py, modelo de puntos reentrenado, 10 clips de validación."""
    modos = ["Solo el número\ndel tracker", "Re-identificación\n(normal)", "Re-identificación\nprudente (final)"]
    bien = np.array([35.9, 39.1, 36.0])
    otro = np.array([2.1, 37.6, 4.3])
    nada = 100 - bien - otro
    fig, ax = plt.subplots(figsize=(8, 2.9))
    y = np.arange(3)[::-1]
    ax.barh(y, bien, color=AQUA, height=0.55, label="posición correcta", edgecolor="white", linewidth=2)
    ax.barh(y, otro, left=bien, color=ROJO, height=0.55, label="posición de OTRO jugador",
            edgecolor="white", linewidth=2)
    ax.barh(y, nada, left=bien + otro, color=GRIS_C, height=0.55, label="sin dato", edgecolor="white", linewidth=2)
    for yi, b, o in zip(y, bien, otro):
        ax.text(b / 2, yi, f"{coma(b, 1)} %", ha="center", va="center", color=TEXTO, fontsize=9)
        ax.text(b + o / 2 if o > 8 else b + o + 3, yi, f"{coma(o, 1)} %", ha="center", va="center",
                color=TEXTO, fontsize=9)
    ax.set_yticks(y, modos)
    ax.set_xlim(0, 100)
    ax.set_xlabel("% del tiempo que el jugador real está en la imagen")
    ax.set_title("Seguir a un jugador concreto · 10 clips de validación")
    ax.legend(ncols=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.32))
    guardar(fig, "seguidor_modos.png")


def reid_prueba1():
    """tools/comparar_reid.py (prueba 1), cajas reales de SNGS-116 a 125."""
    datos = [("ResNet-18", 42.1, "general"), ("ResNet-18 + color (lo de antes)", 48.9, "antes"),
             ("DINOv2 (fundacional)", 49.1, "general"), ("DINOv2 + color", 51.7, "general"),
             ("OSNet peatones", 49.3, "reid"), ("OSNet peatones + color", 53.7, "reid"),
             ("OSNet deportes + color", 72.5, "reid"), ("OSNet deportes", 75.5, "reid"),
             ("OSNet fútbol + color", 84.0, "reid"), ("OSNet fútbol", 87.5, "elegido")]
    datos.sort(key=lambda d: d[1])
    color = {"general": GRIS_C, "antes": GRIS, "reid": AZUL, "elegido": NARANJA}
    fig, ax = plt.subplots(figsize=(8, 4.2))
    y = np.arange(len(datos))
    ax.barh(y, [d[1] for d in datos], color=[color[d[2]] for d in datos], height=0.62)
    for yi, d in zip(y, datos):
        ax.text(d[1] + 1, yi, f"{coma(d[1], 1)} %", va="center", color=TEXTO, fontsize=9)
    ax.axvline(11.7, color=TEXTO2, ls="--", lw=1)
    ax.text(12.5, -0.9, "azar: 11,7 %", color=TEXTO2, fontsize=8)
    ax.set_yticks(y, [d[0] for d in datos])
    ax.set_xlim(0, 100)
    ax.set_ylim(-1.3, len(datos) - 0.4)
    ax.set_xlabel("¿el más parecido es él y no un compañero de su equipo? (rank-1, %)")
    ax.set_title("Reconocer a un jugador entre sus compañeros (misma camiseta)")
    ax.xaxis.grid(True)
    guardar(fig, "reid_prueba1.png")


def reid_prueba2():
    """tools/comparar_reid.py --seguimiento, SNGS-116 a 125, tau de la prueba 1."""
    filas = [("Solo el número del tracker", 35.9, 2.1),
             ("ResNet + color · normal", 31.5, 25.5), ("ResNet + color · prudente", 28.6, 1.7),
             ("OSNet deportes · normal", 30.5, 6.0), ("OSNet deportes · prudente", 22.4, 0.6),
             ("OSNet fútbol · normal", 42.4, 4.5), ("OSNet fútbol · prudente", 29.8, 0.7)]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    y = np.arange(len(filas))[::-1]
    bien = np.array([f[1] for f in filas]); otro = np.array([f[2] for f in filas])
    ax.barh(y, bien, color=AQUA, height=0.6, edgecolor="white", linewidth=2, label="posición correcta")
    ax.barh(y, otro, left=bien, color=ROJO, height=0.6, edgecolor="white", linewidth=2,
            label="posición de OTRO jugador")
    ax.barh(y, 100 - bien - otro, left=bien + otro, color=GRIS_C, height=0.6, edgecolor="white", linewidth=2,
            label="sin dato")
    for yi, b, o in zip(y, bien, otro):
        ax.text(b / 2, yi, f"{coma(b, 1)} %", ha="center", va="center", fontsize=8, color=TEXTO)
        ax.text(b + o + 1.5, yi, f"{coma(o, 1)} %", ha="left", va="center", fontsize=8, color=TEXTO)
    ax.set_yticks(y, [f[0] for f in filas])
    ax.set_xlim(0, 100)
    ax.set_xlabel("% del tiempo que el jugador real está en la imagen")
    ax.set_title("Seguidor entero con cada huella · 10 clips de validación")
    ax.legend(ncols=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    guardar(fig, "reid_prueba2.png")


def ajuste_seguidor():
    """tools/ajustar_seguidor.py, osnet_soccernet sin color, SNGS-116 a 125 (24 combinaciones)."""
    # (tau, hueco, confiar, bien, otro)
    r = [(0.502, "0,5 s", 0, 22.4, 0.5), (0.502, "0,5 s", 1, 32.4, 1.6), (0.502, "2 s", 0, 25.0, 0.9),
         (0.502, "2 s", 1, 36.7, 2.3), (0.502, "sin límite", 0, 33.4, 3.0), (0.502, "sin límite", 1, 46.6, 11.0),
         (0.558, "0,5 s", 0, 26.5, 0.8), (0.558, "0,5 s", 1, 32.9, 3.0), (0.558, "2 s", 0, 30.6, 1.1),
         (0.558, "2 s", 1, 38.2, 4.7), (0.558, "sin límite", 0, 41.2, 4.7), (0.558, "sin límite", 1, 48.7, 15.4),
         (0.642, "0,5 s", 0, 30.9, 1.2), (0.642, "0,5 s", 1, 33.6, 3.3), (0.642, "2 s", 0, 35.7, 3.4),
         (0.642, "2 s", 1, 38.5, 8.7), (0.642, "sin límite", 0, 44.8, 11.9), (0.642, "sin límite", 1, 46.2, 23.1),
         (0.725, "0,5 s", 0, 33.5, 1.6), (0.725, "0,5 s", 1, 34.2, 3.1), (0.725, "2 s", 0, 39.5, 6.8),
         (0.725, "2 s", 1, 39.8, 11.1), (0.725, "sin límite", 0, 44.7, 19.2), (0.725, "sin límite", 1, 43.4, 28.6)]
    color = {"0,5 s": AZUL, "2 s": NARANJA, "sin límite": AQUA}
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.axvspan(5, 30, color="#f6f6f6", zorder=0)
    ax.axvline(5, color=TEXTO2, ls="--", lw=1)
    ax.text(29.5, 21.5, "más de un 5 % de otro jugador: fuera del criterio", fontsize=8, color=TEXTO2,
            ha="right", va="bottom")
    for hueco, c in color.items():
        for confiar, marca in ((0, "o"), (1, "^")):
            pts = [x for x in r if x[1] == hueco and x[2] == confiar]
            ax.scatter([x[4] for x in pts], [x[3] for x in pts], color=c, marker=marca, s=55,
                       edgecolor="white", linewidth=1.5, zorder=3,
                       label=f"perdido máx. {hueco} · {'confiar en el tracker' if confiar else 'sin confiar'}")
    ax.scatter([4.7], [41.2], s=260, facecolor="none", edgecolor=TEXTO, linewidth=1.5, zorder=4)
    ax.annotate("elegida: tau 0,558, sin límite\n41,2 % bien · 4,7 % otro", (4.7, 41.2), xytext=(13, 31),
                fontsize=8, color=TEXTO, arrowprops=dict(arrowstyle="-", color=TEXTO2))
    ax.scatter([2.1], [32.9], marker="s", s=60, color=GRIS, zorder=3, label="solo el tracker")
    ax.set_xlabel("posición de OTRO jugador (%)")
    ax.set_ylabel("posición correcta (%)")
    ax.set_xlim(0, 30)
    ax.set_title("Ajuste del seguidor con OSNet fútbol · 24 combinaciones")
    ax.legend(frameon=False, fontsize=7.5, loc="upper center", ncols=2, bbox_to_anchor=(0.5, -0.16))
    ax.grid(True)
    fig.set_size_inches(8, 5.2)
    guardar(fig, "ajuste_seguidor.png")


def test_final_reid():
    """tools/evaluar_soccernet.py --saltar 10 (--reid osnet_soccernet), 39 clips de test, media de clips."""
    grupos = ["Estadios parecidos\n(SNGS-126 a 150, 25 clips)", "Otro estadio\n(SNGS-187 a 200, 14 clips)",
              "Los 39 clips"]
    tracker = [(30.2, 2.9), (43.3, 5.3), (34.9, 3.7)]
    resnet = [(29.8, None), (45.2, None), (35.3, 6.0)]
    osnet = [(38.8, 4.9), (36.6, 2.2), (38.0, 3.9)]
    x = np.arange(3); w = 0.26
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for k, (serie, nombre, c) in enumerate([(tracker, "solo el tracker", GRIS), (resnet, "ResNet + color, prudente", AZUL),
                                            (osnet, "OSNet fútbol, ajustado", NARANJA)]):
        xs = x + (k - 1) * w
        ax.bar(xs, [s[0] for s in serie], w * 0.92, color=c, label=nombre)
        for xi, (b, o) in zip(xs, serie):
            ax.text(xi, b + 0.8, coma(b, 1), ha="center", fontsize=8, color=TEXTO)
            if o is not None:
                ax.text(xi, 2, f"otro\n{coma(o, 1)}", ha="center", fontsize=7, color="white")
    ax.set_xticks(x, grupos)
    ax.set_ylim(0, 55)
    ax.set_ylabel("posición correcta (%, media de clips)")
    ax.set_title("Seguir a un jugador en el test final")
    ax.legend(frameon=False, ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    ax.yaxis.grid(True)
    guardar(fig, "test_final_reid.png")


def mas_estadios():
    """tools/evaluar_homografia.py --min_inliers 4, mediana de los errores medianos por clip."""
    grupos = ["Validación\n(SNGS-116 a 125)", "Test: estadios parecidos\n(SNGS-126 a 150)",
              "Test: otro estadio\n(SNGS-187 a 200)"]
    v1 = [1.18, 1.47, 4.44]
    v2 = [0.80, 0.90, 2.22]
    x = np.arange(3)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.bar(x - 0.18, v1, 0.34, color=AZUL, label="reentrenado con train (50 clips)")
    ax.bar(x + 0.18, v2, 0.34, color=NARANJA, label="reentrenado con train + validation (más estadios)")
    for xi, a, b in zip(x, v1, v2):
        ax.text(xi - 0.18, a + 0.08, f"{coma(a)} m", ha="center", fontsize=8, color=TEXTO)
        ax.text(xi + 0.18, b + 0.08, f"{coma(b)} m", ha="center", fontsize=8, color=TEXTO)
    ax.set_xticks(x, grupos)
    ax.set_ylabel("error mediano (m)")
    ax.set_ylim(0, 5)
    ax.set_title("Modelo de puntos con más estadios (el de Roboflow: 8-11 m)")
    ax.legend(frameon=False, ncols=2, loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=8.5)
    ax.yaxis.grid(True)
    guardar(fig, "mas_estadios.png")


def curvas_entrenamiento():
    """runs/puntos/<modelo>/results.csv de Ultralytics, copiados en docs/datos/."""
    import pandas as pd
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, (nombre, titulo) in zip(axs, [("congelado_v2", "Backbone congelado, train + validation"),
                                          ("completo", "Fine-tuning completo, train (E9)")]):
        d = pd.read_csv(Path("docs/datos") / f"entrenamiento_puntos_{nombre}.csv")
        ax.plot(d.epoch, d["train/pose_loss"], color=AZUL, lw=2, label="pérdida en entrenamiento")
        ax.plot(d.epoch, d["val/pose_loss"], color=NARANJA, lw=2, label="pérdida en validación (clips aparte)")
        ax.set_title(titulo, fontsize=10)
        ax.set_xlabel("época")
        ax.yaxis.grid(True)
    axs[0].set_ylabel("pérdida de los puntos (pose)")
    axs[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Congelado: entrenamiento y validación van juntos · Completo: el hueco crece (sobreajuste)", fontsize=11,
                 fontweight="bold", color=TEXTO)
    guardar(fig, "curvas_entrenamiento.png")


def color_equipos():
    """tools/comparar_color_equipos.py, 68 clips de decidir: acierto medio de equipos por partido."""
    partidos = ["Partido 2", "Partido 3\n(sol y sombra)", "Partido 5", "Partido 7"]
    modos = [("Con brillo (original)", [99.2, 86.2, 99.3, 99.7], GRIS),
             ("Solo tono y saturación (elegido)", [99.2, 92.5, 99.2, 99.6], NARANJA),
             ("Luz corregida con el césped", [88.6, 98.4, 81.7, 99.6], AZUL)]
    x = np.arange(4); w = 0.26
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for k, (nombre, v, c) in enumerate(modos):
        xs = x + (k - 1) * w
        ax.bar(xs, v, w * 0.92, color=c, label=nombre)
        for xi, y in zip(xs, v):
            ax.text(xi, y + 0.6, coma(y, 1), ha="center", fontsize=7.5, color=TEXTO)
    ax.set_xticks(x, partidos)
    ax.set_ylim(70, 103)
    ax.set_ylabel("equipos bien (%, media de clips)")
    ax.set_title("Separar equipos según cómo se mide el color · 4 partidos de decidir")
    ax.legend(frameon=False, ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8.5)
    ax.yaxis.grid(True)
    guardar(fig, "color_equipos.png")


def medidas_campo():
    """tests/test_medidas_campo.py y simulación de la bitácora: plantilla de 105 x 68 sobre otro campo."""
    campos = ["103 x 67", "101 x 68\n(como Anfield)", "100 x 64", "110 x 75"]
    mediana = [1.2, 2.0, 3.2, 4.3]
    maximo = [2.2, 4.3, 5.9, 6.4]
    x = np.arange(4)
    fig, ax = plt.subplots(figsize=(7.5, 3.3))
    ax.bar(x - 0.18, mediana, 0.34, color=AZUL, label="error mediano")
    ax.bar(x + 0.18, maximo, 0.34, color=NARANJA, label="error máximo")
    for xi, m, M in zip(x, mediana, maximo):
        ax.text(xi - 0.18, m + 0.1, coma(m, 1), ha="center", fontsize=8, color=TEXTO)
        ax.text(xi + 0.18, M + 0.1, coma(M, 1), ha="center", fontsize=8, color=TEXTO)
    ax.set_xticks(x, [c + " m" if "\n" not in c else c.replace("\n", " m\n") for c in campos])
    ax.set_ylabel("error (m)")
    ax.set_title("Error si se supone 105 x 68 m y el campo real mide otra cosa")
    ax.legend(frameon=False)
    ax.yaxis.grid(True)
    guardar(fig, "medidas_campo.png")


def suavizado():
    """src/fase2_metricas.py con 3 ventanas de Savitzky-Golay, clips 2e57b9_0 y 08fd33_0."""
    ventanas = ["11 fotogramas\n(0,4 s)", "25 fotogramas\n(1 s)", "51 fotogramas\n(2 s)"]
    vmax = {"2e57b9_0": [33.8, 27.8, 24.2], "08fd33_0": [36.0, 24.9, 21.2]}
    x = np.arange(3)
    fig, ax = plt.subplots(figsize=(7.5, 3.3))
    ax.bar(x - 0.18, vmax["2e57b9_0"], 0.34, color=AZUL, label="clip 2e57b9_0")
    ax.bar(x + 0.18, vmax["08fd33_0"], 0.34, color=NARANJA, label="clip 08fd33_0")
    ax.axhline(36, color=ROJO, ls="--", lw=1)
    ax.text(2.45, 36.6, "tope de velocidad creíble (36 km/h)", ha="right", fontsize=8, color=TEXTO2)
    ax.set_xticks(x, ventanas)
    ax.set_ylim(0, 42)
    ax.set_ylabel("velocidad máxima (km/h)")
    ax.set_title("Velocidad máxima según la ventana de suavizado")
    ax.legend(frameon=False, ncols=2, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    ax.yaxis.grid(True)
    guardar(fig, "suavizado.png")


def trackers():
    """tools/comparar_trackers.py, 68 clips de decidir: seguidor con re-ID (D25) y cambios de número."""
    nombres = ["ByteTrack\n(antes)", "ByteTrack\nmemoria 3,6 s", "OC-SORT", "C-BIoU", "BoT-SORT", "McByte\n(elegido)"]
    bien = [39.7, 39.6, 39.3, 41.8, 43.8, 44.8]
    otro = [4.4, 4.8, 4.1, 4.8, 3.8, 4.4]
    cambios = [7.55, 7.64, 4.40, 4.12, 3.97, 3.93]
    camara = [False, False, False, False, True, True]
    colores = [NARANJA if n.startswith("McByte") else (AZUL if c else GRIS) for n, c in zip(nombres, camara)]
    x = np.arange(len(nombres))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    a1.bar(x, bien, 0.62, color=colores)
    for xi, b, o in zip(x, bien, otro):
        a1.text(xi, b + 0.5, f"{coma(b, 1)}\n({coma(o, 1)} otro)", ha="center", fontsize=7.5, color=TEXTO)
    a1.set_xticks(x, nombres, fontsize=8)
    a1.set_ylim(30, 49)
    a1.set_ylabel("tiempo con la posición correcta (%)")
    a1.set_title("Seguir a un jugador (seguidor con re-ID)")
    a1.yaxis.grid(True)
    a2.bar(x, cambios, 0.62, color=colores)
    for xi, c in zip(x, cambios):
        a2.text(xi, c + 0.12, coma(c, 2), ha="center", fontsize=8, color=TEXTO)
    a2.set_xticks(x, nombres, fontsize=8)
    a2.set_ylim(0, 8.8)
    a2.set_ylabel("cambios de número por jugador (30 s)")
    a2.set_title("Cuántas veces pierde a cada jugador")
    a2.yaxis.grid(True)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=GRIS, label="sin compensar la cámara"),
                        Patch(color=AZUL, label="compensa el movimiento de la cámara"),
                        Patch(color=NARANJA, label="elegido (compensa la cámara)")],
               frameon=False, ncols=3, loc="lower center", fontsize=8.5)
    fig.suptitle("6 trackers sobre las mismas detecciones · 68 clips, 4 partidos de decidir",
                 fontweight="bold", color=TEXTO, fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(SALIDA / "trackers.png", dpi=160); plt.close(fig); print("  ", SALIDA / "trackers.png")


def union_trozos():
    """tools/ajustar_union.py, 68 clips de decidir: seguidor bien frente a otro jugador según cuánto se une."""
    # (tau, hueco, bien, otro, uniones bien %)
    datos = [(0.65, "sin límite", 57.4, 9.6, 71.8), (0.55, "sin límite", 57.2, 8.4, 77.6),
             (0.65, "10 s", 57.1, 10.3, 68.8), (0.55, "10 s", 56.8, 8.6, 76.1),
             (0.45, "sin límite", 56.0, 7.1, 85.4), (0.45, "10 s", 55.3, 6.8, 85.1),
             (0.35, "sin límite", 52.7, 5.3, 93.4), (0.35, "10 s", 52.2, 5.1, 94.1),
             (0.65, "3 s", 49.4, 8.2, 66.5), (0.45, "3 s", 49.0, 5.3, 86.5), (0.55, "3 s", 49.0, 6.4, 75.6),
             (0.25, "sin límite", 48.8, 4.9, 98.9), (0.25, "10 s", 48.7, 4.9, 98.8),
             (0.35, "3 s", 48.1, 4.8, 96.3), (0.25, "3 s", 46.8, 4.8, 100.0)]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.axvspan(5, 11, color="#f6f6f6", zorder=0)
    ax.axvline(5, color=ROJO, ls="--", lw=1)
    ax.text(5.1, 58.6, "límite fijado: 5 % de otro jugador", fontsize=8, color=TEXTO2, va="top")
    for tau, hueco, b, o, ub in datos:
        elegido = (tau, hueco) == (0.35, "3 s")
        ax.scatter(o, b, s=70 if elegido else 34, color=NARANJA if elegido else (AZUL if o < 5 else GRIS),
                   edgecolor="white", linewidth=1.5, zorder=3)
    etiquetas = {(0.35, "3 s"): ("tau 0,35, hasta 3 s (elegida)", (-150, -3)),
                 (0.25, "sin límite"): ("tau 0,25, 10 s o sin límite", (-142, 2)),
                 (0.25, "3 s"): ("tau 0,25, 3 s", (-72, -3)),
                 (0.65, "sin límite"): ("tau 0,65, sin límite", (-40, 8))}
    for tau, hueco, b, o, ub in datos:
        if (tau, hueco) in etiquetas:
            texto, desp = etiquetas[(tau, hueco)]
            ax.annotate(texto, (o, b), xytext=desp, textcoords="offset points", fontsize=7.5, color=TEXTO)
    ax.scatter(4.8, 46.3, s=60, marker="s", color=TEXTO, zorder=3)
    ax.annotate("sin unir (antes)", (4.8, 46.3), xytext=(-82, -4), textcoords="offset points", fontsize=7.5, color=TEXTO)
    ax.set_xlim(1.5, 10.8); ax.set_ylim(45, 59)
    ax.set_xlabel("tiempo con la posición de OTRO jugador (%)")
    ax.set_ylabel("tiempo con la posición correcta (%)")
    ax.set_title("Unir más trozos sube los aciertos… y los errores · 68 clips de decidir")
    ax.grid(True)
    guardar(fig, "union_trozos.png")


def medicion_final():
    """E22: test independiente (partidos 8 y 11), antes (mirada 4) y ahora (sistema final). Media de los clips."""
    grupos = ["Partido 8\n(19 clips)", "Partido 11\n(14 clips, otro estadio)", "Los dos\n(33 clips)"]
    antes_bien, antes_otro = [34.9, 40.4, 37.3], [3.2, 2.4, 2.9]
    ahora_bien, ahora_otro = [39.1, 54.2, 45.5], [4.6, 5.0, 4.8]
    x = np.arange(len(grupos)); w = 0.36
    fig, ax = plt.subplots(figsize=(8, 4))
    b1 = ax.bar(x - w / 2 - 0.01, antes_bien, w, color=GRIS, label="antes (ByteTrack, sin unir; mirada 4)")
    b2 = ax.bar(x + w / 2 + 0.01, ahora_bien, w, color=NARANJA, label="sistema final (McByte, D27, unión D28)")
    for barras, otros in ((b1, antes_otro), (b2, ahora_otro)):
        for r, b, o in zip(barras, [r.get_height() for r in barras], otros):
            ax.text(r.get_x() + r.get_width() / 2, b + 0.8, f"{coma(b, 1)} %\n({coma(o, 1)} % otro)",
                    ha="center", fontsize=8, color=TEXTO)
    ax.set_xticks(x, grupos)
    ax.set_ylim(0, 64)
    ax.set_ylabel("tiempo con la posición correcta (%)")
    ax.set_title("Medición final en partidos no usados para decidir: seguir a un jugador")
    ax.yaxis.grid(True)
    ax.legend(frameon=False, loc="upper left", fontsize=8.5)
    guardar(fig, "medicion_final.png")


# (tau, recuperar hasta, confiar en el tracker, bien %, otro %) · tools/ajustar_seguidor.py con McByte, 68 clips
AJUSTE_MCBYTE = [(0.562, "0,5 s", False, 29.5, 1.0), (0.562, "0,5 s", True, 42.9, 3.3), (0.562, "2 s", False, 31.5, 1.3),
                 (0.562, "2 s", True, 46.3, 4.8), (0.562, "sin límite", False, 37.9, 4.1),
                 (0.562, "sin límite", True, 54.5, 13.9), (0.625, "0,5 s", False, 35.4, 1.5),
                 (0.625, "0,5 s", True, 44.1, 3.5), (0.625, "2 s", False, 38.3, 3.2), (0.625, "2 s", True, 47.8, 6.9),
                 (0.625, "sin límite", False, 44.7, 8.1), (0.625, "sin límite", True, 53.9, 19.2),
                 (0.719, "0,5 s", False, 41.0, 2.8), (0.719, "0,5 s", True, 44.8, 4.4), (0.719, "2 s", False, 44.3, 7.0),
                 (0.719, "2 s", True, 48.2, 11.6), (0.719, "sin límite", False, 48.9, 16.2),
                 (0.719, "sin límite", True, 51.2, 26.6), (0.812, "0,5 s", False, 43.4, 4.2),
                 (0.812, "0,5 s", True, 44.9, 5.7), (0.812, "2 s", False, 46.4, 12.5), (0.812, "2 s", True, 47.4, 16.9),
                 (0.812, "sin límite", False, 47.4, 24.3), (0.812, "sin límite", True, 47.3, 32.8)]
# (tau de unión, hueco máximo, bien %, otro %) · tools/ajustar_union.py, 68 clips; None = sin unir
UNION = [(0.65, "sin límite", 57.4, 9.6), (0.55, "sin límite", 57.2, 8.4), (0.65, "10 s", 57.1, 10.3),
         (0.55, "10 s", 56.8, 8.6), (0.45, "sin límite", 56.0, 7.1), (0.45, "10 s", 55.3, 6.8),
         (0.35, "sin límite", 52.7, 5.3), (0.35, "10 s", 52.2, 5.1), (0.65, "3 s", 49.4, 8.2), (0.45, "3 s", 49.0, 5.3),
         (0.55, "3 s", 49.0, 6.4), (0.25, "sin límite", 48.8, 4.9), (0.25, "10 s", 48.7, 4.9), (0.35, "3 s", 48.1, 4.8),
         (0.25, "3 s", 46.8, 4.8), (None, "", 46.3, 4.8)]


def _pr(bien, otro):
    r = bien / 100
    p = bien / (bien + otro)
    return r, p, 2 * p * r / (p + r)


def curvas_pr():
    """Las dos búsquedas de E20-E21 vistas como en el Tema 5 de ML: recall (x) frente a precision (y)."""
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.3), sharey=True)
    paneles = [("Ajuste del seguidor con McByte (24 combinaciones)", AJUSTE_MCBYTE, 3, 4, (0.562, "2 s", True)),
               ("Unir trozos (15 combinaciones + sin unir)", UNION, 2, 3, (0.35, "3 s"))]
    rr = np.linspace(0.25, 0.62, 200)
    for ax, (titulo, datos, ib, io, elegido) in zip(axs, paneles):
        for f1 in (0.55, 0.60, 0.65, 0.70):                      # curvas de igual F1
            p = f1 * rr / (2 * rr - f1)
            ok = (p > 0) & (p <= 1)
            ax.plot(rr[ok], p[ok], color=GRIS_C, lw=0.9, ls="--", zorder=1)
            r_arriba = f1 * 0.985 / (2 * 0.985 - f1)                  # donde la curva cruza precision 0,985
            ax.text(r_arriba, 0.99, f"F1 {coma(f1)}", fontsize=7, color=TEXTO2, ha="center", va="bottom")
        ax.plot(rr, rr / (rr + 0.05), color=ROJO, lw=1.2, zorder=2)    # otro = 5 %: por encima se cumple
        ax.text(0.27, 0.64, "límite: 5 % de otro jugador\n(por encima de la línea roja se cumple)", fontsize=7.5,
                color=ROJO, va="top")
        pts = [(_pr(d[ib], d[io]), d) for d in datos]
        f1max = max(pts, key=lambda x: x[0][2])
        for (r, p, f1), d in pts:
            es = tuple(d[:len(elegido)]) == elegido
            ref = d[0] is None
            ax.scatter(r, p, s=80 if es else (60 if ref else 26), zorder=4,
                       color=NARANJA if es else (TEXTO if ref else (AZUL if d[io] < 5 else GRIS)),
                       marker="s" if ref else "o", edgecolor="white", linewidth=1.2)
        (r, p, f1), d = f1max
        ax.scatter(r, p, s=150, facecolor="none", edgecolor=ROJO, linewidth=1.5, zorder=5)
        ax.annotate(f"máximo F1 ({coma(f1)})\n{coma(d[ib], 1)} % bien, {coma(d[io], 1)} % otro", (r, p),
                    xytext=(-118, -34), textcoords="offset points", fontsize=7.5, color=ROJO,
                    arrowprops=dict(arrowstyle="-", color=ROJO, lw=0.8))
        (r, p, f1), d = next(x for x in pts if tuple(x[1][:len(elegido)]) == elegido)
        ax.annotate(f"elegido con el criterio\n(F1 {coma(f1)}, precisión {coma(100 * p, 1)} %)", (r, p),
                    xytext=(0.272, 0.76), textcoords="data", fontsize=7.5, color=NARANJA,
                    arrowprops=dict(arrowstyle="-", color=NARANJA, lw=0.8))
        ax.set_xlim(0.26, 0.64); ax.set_ylim(0.55, 1.0)
        ax.set_xlabel("recall = tiempo con la posición correcta")
        ax.set_title(titulo, fontsize=10)
        ax.grid(True)
    axs[0].scatter(0.445, 0.445 / 0.505, s=60, marker="s", color=TEXTO, zorder=4)
    axs[0].annotate("McByte solo", (0.445, 0.445 / 0.505), xytext=(6, -12), textcoords="offset points",
                    fontsize=7.5, color=TEXTO)
    axs[1].annotate("sin unir", (0.463, 0.906), xytext=(-8, -14), textcoords="offset points", fontsize=7.5,
                    color=TEXTO, ha="right")
    axs[0].set_ylabel("precision = de las posiciones dadas,\n¿cuántas son del jugador?")
    fig.suptitle("Elegir por F1 habría aceptado muchos más errores: por eso el criterio fue «máximo recall con "
                 "menos de un 5 % de otro»", fontsize=10.5, fontweight="bold", color=TEXTO)
    guardar(fig, "curvas_pr.png")


def logo_decisiones():
    """tools/validacion_cruzada_partidos.py: cada partido de decidir se aparta una vez (Leave-One-Group-Out)."""
    import pandas as pd
    d = pd.read_csv(Path("docs/datos") / "logo_decisiones.csv")
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    titulos = {"D26 tracker": "D26 · ¿qué tracker?", "D28 unión": "D28 · ¿unir trozos? ¿con qué tau?"}
    for ax, (dec, g) in zip(axs, d.groupby("decision", sort=False)):
        x = np.arange(len(g))
        s = g.ganancia_puntos.to_numpy()
        m, sd = s.mean(), s.std()
        ax.axhspan(m - sd, m + sd, color=AZUL, alpha=0.10, zorder=0)
        ax.axhline(m, color=AZUL, lw=1.5)
        ax.axhline(0, color=GRIS, lw=0.8)
        ax.scatter(x, s, s=70, color=NARANJA, edgecolor="white", linewidth=1.5, zorder=3)
        for xi, si, el in zip(x, s, g.elegido_con_los_otros_3):
            import re
            nombre = el.replace(" · ", ", ").replace("3.0", "3 s").replace("10.0", "10 s")
            nombre = re.sub(r"(\d)\.(\d)", r"\1,\2", nombre)
            ax.annotate(f"{coma(si, 1)}\n{nombre}", (xi, si),
                        xytext=(0, 9), textcoords="offset points", ha="center", fontsize=7.5, color=TEXTO)
        ax.text(len(g) - 0.55, m, f"media {coma(m, 1)}\n± σ_CV {coma(sd, 1)}", color=AZUL, fontsize=8, va="center")
        ax.set_xticks(x, [f"partido {p}\napartado" for p in g.partido_apartado])
        ax.set_xlim(-0.5, len(g) + 0.2)
        ax.set_title(titulos.get(dec, dec))
        ax.yaxis.grid(True)
    axs[0].set_ylabel("puntos ganados en el partido apartado\n(frente a ByteTrack / sin unir)")
    axs[0].set_ylim(-2, 9.5)
    fig.suptitle("Validación cruzada por partidos: se elige con 3 partidos y se mide en el cuarto",
                 fontsize=10.5, fontweight="bold", color=TEXTO)
    guardar(fig, "logo_decisiones.png")


def cada_fotograma():
    """E22: qué pasa en cada fotograma en que el jugador está detectado. Media de clips del test independiente."""
    filas = [("Partido 8 · antes", 34.9, 3.2), ("Partido 8 · final", 39.1, 4.6),
             ("Partido 11 · antes", 40.4, 2.4), ("Partido 11 · final", 54.2, 5.0)]
    fig, ax = plt.subplots(figsize=(9.2, 3.1))
    y = np.arange(len(filas))[::-1]
    for yi, (et, b, o) in zip(y, filas):
        n = 100 - b - o
        ax.barh(yi, b, color=AZUL, height=0.6)
        ax.barh(yi, o, left=b, color=ROJO, height=0.6)
        ax.barh(yi, n, left=b + o, color=GRIS_C, height=0.6)
        ax.text(b / 2, yi, f"{coma(b, 1)} %", ha="center", va="center", color="white", fontsize=8.5)
        ax.text(b + o + n / 2, yi, f"{coma(n, 1)} %", ha="center", va="center", color=TEXTO, fontsize=8.5)
        ax.text(101, yi, f"{coma(o, 1)} % de otro", ha="left", va="center", color=ROJO, fontsize=8.5)
    ax.set_yticks(y, [f[0] for f in filas])
    ax.set_xlim(0, 100)
    ax.set_xlabel("% de los fotogramas en que el jugador está en la imagen y detectado")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=AZUL, label="bien (verdadero positivo)"),
                       Patch(color=ROJO, label="de otro jugador (falso positivo)"),
                       Patch(color=GRIS_C, label="sin dato (falso negativo)")],
              frameon=False, ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.30), fontsize=8.5)
    ax.spines["right"].set_visible(False)
    ax.set_title("Seguir a un jugador en el test independiente: qué damos en cada fotograma")
    guardar(fig, "cada_fotograma.png")


def reid_distancias():
    """comparar_reid.py --conjunto decidir (prueba 1, 18.433 consultas en 4 partidos): medianas de distancia."""
    # (modelo, d mismo, d compañero, d rival, AUC frente a compañero, AUC frente a rival)
    filas = [("ResNet-18 + color\n(ImageNet)", 0.504, 0.492, 0.722, 0.479, 0.914),
             ("DINOv2 + color\n(fundacional)", 0.561, 0.550, 0.783, 0.493, 0.887),
             ("OSNet deportes\n(re-ID, SportsMOT)", 0.521, 0.604, 0.770, 0.687, 0.938),
             ("OSNet fútbol\n(re-ID, SoccerNet)", 0.430, 0.545, 0.748, 0.715, 0.935)]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for i, (nombre, dm, dc, dr, auc_c, auc_r) in enumerate(filas[::-1]):
        ax.plot([min(dm, dc, dr), max(dm, dc, dr)], [i, i], color=GRIS_C, lw=2, zorder=1)
        ax.scatter(dm, i, s=80, color=AZUL, zorder=3, edgecolor="white", linewidth=1.2)
        ax.scatter(dc, i, s=80, color=NARANJA, zorder=3, edgecolor="white", linewidth=1.2)
        ax.scatter(dr, i, s=80, color=GRIS, zorder=3, edgecolor="white", linewidth=1.2)
        ax.text(0.83, i, f"AUC compañero {coma(auc_c)} · rival {coma(auc_r)}", va="center", fontsize=8.5,
                color=TEXTO)
    ax.set_yticks(range(len(filas)), [f[0] for f in filas[::-1]], fontsize=8.5)
    ax.set_xlim(0.38, 1.12)
    ax.set_xlabel("distancia a la galería (mediana) · más a la izquierda = más parecido")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=AZUL, label="el mismo jugador"),
                       Line2D([], [], marker="o", ls="", color=NARANJA, label="el compañero más parecido"),
                       Line2D([], [], marker="o", ls="", color=GRIS, label="el rival más parecido")],
              frameon=False, ncols=3, loc="upper center", bbox_to_anchor=(0.42, -0.2), fontsize=8.5)
    ax.set_title("¿Separa la huella al jugador de sus compañeros? (4 partidos de decidir)")
    ax.xaxis.grid(True)
    guardar(fig, "reid_distancias.png")


if __name__ == "__main__":
    SALIDA.mkdir(parents=True, exist_ok=True)
    for f in (diagnostico, camino_error, seguidor_modos, reid_prueba1, reid_prueba2, ajuste_seguidor, test_final_reid, mas_estadios, curvas_entrenamiento, color_equipos, medidas_campo, suavizado, trackers, union_trozos, medicion_final, curvas_pr, logo_decisiones, cada_fotograma,
              reid_distancias):
        f()
