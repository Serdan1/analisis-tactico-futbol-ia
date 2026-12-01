"""¿Qué medida del color separa mejor los equipos, también con sol y sombra en el mismo campo?

    python tools/comparar_color_equipos.py                    # conjunto "decidir" (4 partidos)

Por qué: en el partido 3 (split validation) media cancha está al sol y media a la sombra, y los
equipos salieron "verde claro" y "verde oscuro": K-Means separó la luz, no las camisetas
(53 % de acierto en SNGS-058, lo mismo que al azar). El histograma HSV del torso incluye el
brillo, y el sol cambia el brillo más que la diferencia entre dos camisetas.

Para cada clip y cada modo de color (src.fase1_tracking.COLOR_MODOS) se rehace SOLO la parte
de color de las huellas (la red no cambia) y se repite la separación de equipos entera
(equipos_automaticos: K-Means propone, KNN decide), comparando con la verdad de SoccerNet.

Criterio fijado ANTES de ver los resultados: el modo con mejor acierto en el PEOR partido
(lo que se busca es que no falle en ninguno); a igualdad, la mejor media.
Salida: outputs/color_equipos_por_clip.csv y outputs/color_equipos_por_partido.csv
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dorsales import fotogramas  # noqa: E402
from src.evaluacion_soccernet import (TRANSFORMACIONES, cargar_verdad, clips_del_conjunto,  # noqa: E402
                                      emparejar, evaluar_equipos, evaluar_posiciones, info_clip)
from src.fase1_equipos import equipos_automaticos  # noqa: E402
from src.fase1_tracking import COLOR_MODOS, color_torso  # noqa: E402

ORIGEN = Path("data/soccernet/SN-GSR-2025")


def colores(video, todos: pd.DataFrame, modos) -> dict:
    """Color del torso de cada fila de posiciones_todos con cada modo (se lee el vídeo una vez)."""
    out = {m: np.zeros((len(todos), 128), np.float32) for m in modos}
    t = todos.reset_index(drop=True)
    por_frame = t.groupby("frame").indices
    for f, im in fotogramas(video, sorted(por_frame)):
        for i in por_frame[f]:
            c = t.loc[i, ["x1", "y1", "x2", "y2"]].to_numpy(int)
            for m in modos:
                out[m][i] = color_torso(im, *c, modo=m)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conjunto", default="decidir")
    ap.add_argument("--clips", nargs="*")
    ap.add_argument("--modos", nargs="+", default=list(COLOR_MODOS), choices=list(COLOR_MODOS))
    ap.add_argument("--base", nargs="+", default=["outputs/puntos_congelado_mi4", "outputs"])
    a = ap.parse_args()

    clips = a.clips or clips_del_conjunto(a.conjunto)
    filas = []
    for k, clip in enumerate(clips, 1):
        base = next((Path(b) / clip for b in a.base if (Path(b) / clip / "embeddings.npy").exists()), None)
        video = Path("data/clips") / f"{clip}.mp4"
        if base is None or not video.exists():
            print(f"  ⚠ {clip}: faltan huellas o vídeo (evaluar_soccernet.py)"); continue
        t0 = time.time()
        todos = pd.read_csv(base / "posiciones_todos.csv")
        embs = np.load(base / "embeddings.npy").astype(np.float32)
        verdad = cargar_verdad(ORIGEN / clip / "Labels-GameState.json")
        res, m = evaluar_posiciones(todos, verdad, emparejar(todos, verdad))
        sx = TRANSFORMACIONES[res["transformacion"]][0]
        partido = str(info_clip(ORIGEN / clip / "Labels-GameState.json").get("game_id"))
        cols = colores(video, todos, a.modos)
        fila = dict(clip=clip, partido=partido)
        for modo in a.modos:
            e = embs.copy()
            e[:, -128:] = cols[modo] / np.sqrt(2)          # misma escala que en calcular_embeddings
            try:
                eq, sentido, _ = equipos_automaticos(video, todos, e)
                r = evaluar_equipos(m, eq, sentido, sx)
                fila[f"{modo}_pct"] = r.get("acierto_pct")
                fila[f"{modo}_colores"] = " / ".join(sorted(r.get("colores", {})))
            except ValueError as err:
                fila[f"{modo}_pct"] = np.nan
                fila[f"{modo}_colores"] = str(err)
        filas.append(fila)
        print(f"  [{k}/{len(clips)}] {clip} (partido {partido}): " +
              " · ".join(f"{m} {fila[f'{m}_pct']}" for m in a.modos) + f"  ({time.time() - t0:.0f} s)", flush=True)

    df = pd.DataFrame(filas)
    if df.empty:
        return 1
    Path("outputs").mkdir(exist_ok=True)
    df.to_csv("outputs/color_equipos_por_clip.csv", index=False)
    cols = [f"{m}_pct" for m in a.modos]
    por_partido = df.groupby("partido")[cols].agg(["mean", "min"]).round(1)
    por_partido.to_csv("outputs/color_equipos_por_partido.csv")
    pd.set_option("display.width", 200)
    print("\nAcierto de equipos por partido (media y peor clip):")
    print(por_partido.to_string())
    medias = df.groupby("partido")[cols].mean()
    resumen = pd.DataFrame({"peor_partido": medias.min(), "media_partidos": medias.mean()}).round(1)
    print("\nResumen (criterio: mejor PEOR partido; a igualdad, mejor media):")
    print(resumen.sort_values(["peor_partido", "media_partidos"], ascending=False).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
