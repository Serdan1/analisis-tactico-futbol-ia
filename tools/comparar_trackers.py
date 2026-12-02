"""Comparar trackers en el conjunto "decidir" (tarea #16, punto 2 del plan).

Tres pasos; cada uno reutiliza lo que ya está hecho, así que se puede parar y seguir otro día:

    python tools/comparar_trackers.py --detectar     # 1. GPU: YOLO + homografía de cada clip (~3-4 h)
    python tools/comparar_trackers.py --huellas      # 2. GPU: huella OSNet de cada detección (~30 min)
    python tools/comparar_trackers.py                # 3. CPU: cada tracker sobre las mismas detecciones
    python tools/comparar_trackers.py --exportar mcbyte
        # posiciones y huellas con ese tracker en outputs/reid/mcbyte/, para reajustar el seguidor con
        # tools/ajustar_seguidor.py --conjunto decidir --etiqueta mcbyte --modelo osnet_sportsmot

Por qué así: YOLO es lo lento. Se pasa una vez, se guardan las cajas ANTES del tracker
(detecciones.npz) y luego cada tracker se prueba sobre exactamente las mismas cajas, la misma
homografía y las mismas huellas: lo único que cambia es el tracker.

Modelo de puntos: v1 (models/puntos_congelado.pt) a propósito. El v2 se entrenó con el split
validation de SoccerNet, que son 3 de los 4 partidos de "decidir"; con v1 ningún partido de
"decidir" se ha visto al entrenar.

Qué se mide en cada clip (con la verdad de SoccerNet):
  - cambios de número por jugador (lo que el tracker quiere reducir)
  - seguir a cada jugador: solo el tracker, y el seguidor con re-ID y las reglas de D25
Salida: outputs/trackers/comparacion_clips.csv y comparacion_partidos.csv, y un resumen.
El criterio para elegir está escrito en docs/bitacora.md (E20) ANTES de ver los resultados.
"""
import argparse
import json
import warnings
import os
import sys
import time
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)   # avisos de supervision, repetidos en cada proceso

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluacion_soccernet import (cambios_de_numero, cargar_verdad, clips_del_conjunto,  # noqa: E402
                                      emparejar, evaluar_posiciones, evaluar_seguimiento, info_clip)
from src.trackers_mot import NECESITAN_FOTOGRAMAS, TRACKERS, cargar_cache, rehacer_seguimiento  # noqa: E402

ORIGEN = Path("data/soccernet/SN-GSR-2025")
SALIDA = Path("outputs/trackers")
MODELO_REID = "osnet_sportsmot"                     # el elegido en D25


def detectar(clips, modelo_campo, device):
    from src.posiciones import procesar_video
    from tools.evaluar_soccernet import a_mp4
    for k, clip in enumerate(clips, 1):
        dest = SALIDA / clip
        if (dest / "detecciones.npz").exists():
            continue
        dest.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        todos, diag = procesar_video(a_mp4(clip), device=device, modelo_campo=modelo_campo, progreso=False,
                                     guardar_detecciones=dest / "detecciones.npz")
        todos.to_csv(dest / "posiciones_bytetrack.csv", index=False)     # referencia: lo de siempre
        diag.to_csv(dest / "homografia.csv", index=False)
        print(f"  [{k}/{len(clips)}] {clip}: {len(todos)} filas · {time.time() - t0:.0f} s", flush=True)


def huellas(clips, device):
    from src.fase1_tracking import calcular_embeddings
    from src.reid_modelos import crear_extractor
    ext = crear_extractor(MODELO_REID, device)
    for k, clip in enumerate(clips, 1):
        dest = SALIDA / clip
        if (dest / "huellas_det.npy").exists() or not (dest / "detecciones.npz").exists():
            continue
        det = cargar_cache(dest / "detecciones.npz")["det"]
        cajas = det[["frame", "x1", "y1", "x2", "y2"]].copy()
        cajas[["x1", "y1", "x2", "y2"]] = cajas[["x1", "y1", "x2", "y2"]].round().astype(int)
        np.save(dest / "huellas_det.npy",
                calcular_embeddings(ORIGEN / clip / "img1", cajas, ext, con_color=False, progreso=False))
        print(f"  [{k}/{len(clips)}] {clip}: {len(det)} huellas", flush=True)


def exportar(clips, nombre):
    """posiciones_todos.csv + embeddings.npy con ese tracker, con el formato de comparar_reid.py --seguimiento."""
    for k, clip in enumerate(clips, 1):
        c = SALIDA / clip
        if not (c / "huellas_det.npy").exists():
            continue
        dest = Path("outputs/reid") / nombre / MODELO_REID / clip
        dest.mkdir(parents=True, exist_ok=True)
        todos = rehacer_seguimiento(cargar_cache(c / "detecciones.npz"), nombre,
                                    video=ORIGEN / clip / "img1" if nombre in NECESITAN_FOTOGRAMAS else None)
        h = np.load(c / "huellas_det.npy")
        embs = np.zeros((len(todos), h.shape[1] + 128), h.dtype)   # + 128 de color vacío: huella_reid lo quita
        ok = todos.i_det.to_numpy() >= 0
        embs[ok, :h.shape[1]] = h[todos.i_det.to_numpy()[ok]]
        todos.drop(columns="i_det").to_csv(dest / "posiciones_todos.csv", index=False)
        np.save(dest / "embeddings.npy", embs)
        print(f"  [{k}/{len(clips)}] {clip}", flush=True)


def un_clip(clip: str, nombres) -> list[dict]:
    """Todos los trackers en un clip (en un proceso aparte)."""
    from src.reid_modelos import reglas_seguidor
    c = SALIDA / clip
    cache = cargar_cache(c / "detecciones.npz")
    huellas_det = np.load(c / "huellas_det.npy")
    verdad = cargar_verdad(ORIGEN / clip / "Labels-GameState.json")
    reglas = reglas_seguidor(MODELO_REID)
    tau = reglas.pop("tau")
    filas = []
    for nombre in nombres:
        t0 = time.time()
        todos = rehacer_seguimiento(cache, nombre, video=ORIGEN / clip / "img1"
                                    if nombre in NECESITAN_FOTOGRAMAS else None)
        embs = np.zeros((len(todos), huellas_det.shape[1]), huellas_det.dtype)
        ok = todos.i_det.to_numpy() >= 0
        embs[ok] = huellas_det[todos.i_det.to_numpy()[ok]]
        _, m = evaluar_posiciones(todos, verdad, emparejar(todos, verdad))
        tr = cambios_de_numero(m)
        _, det = evaluar_seguimiento(todos, embs, m, tau, seguir_kw=reglas)
        fila = dict(clip=clip, tracker=nombre, tracks=int(todos.track_id.nunique()),
                    jugadores_reales=tr["jugadores_reales"], cambios=tr["cambios_de_numero"],
                    sin_huella=int((~ok).sum()), segundos=round(time.time() - t0, 1))
        for metodo, pref in (("solo_tracker", "tracker"), ("reid", "reid")):
            g = det[det.metodo == metodo] if not det.empty else det
            for col in ("bien", "otro", "sin_dato"):
                fila[f"{pref}_{col}"] = int(g[col].sum()) if len(g) else 0
        filas.append(fila)
    return filas


def resumir(df: pd.DataFrame, por) -> pd.DataFrame:
    g = df.groupby(por).sum(numeric_only=True)
    r = pd.DataFrame(index=g.index)
    r["cambios_por_jugador"] = (g.cambios / g.jugadores_reales.clip(lower=1)).round(2)
    for pref in ("tracker", "reid"):
        tot = (g[f"{pref}_bien"] + g[f"{pref}_otro"] + g[f"{pref}_sin_dato"]).clip(lower=1)
        r[f"{pref}_bien_pct"] = (100 * g[f"{pref}_bien"] / tot).round(1)
        r[f"{pref}_otro_pct"] = (100 * g[f"{pref}_otro"] / tot).round(1)
    r["reid_precision_pct"] = (100 * g.reid_bien / (g.reid_bien + g.reid_otro).clip(lower=1)).round(1)
    return r.reset_index()


def main():
    from concurrent.futures import ProcessPoolExecutor, as_completed
    ap = argparse.ArgumentParser()
    ap.add_argument("--conjunto", default="decidir",
                    choices=["decidir", "test_independiente", "validation", "test"])
    ap.add_argument("--detectar", action="store_true", help="paso 1: YOLO + homografía (GPU)")
    ap.add_argument("--huellas", action="store_true", help="paso 2: huellas OSNet de cada detección (GPU)")
    ap.add_argument("--exportar", choices=list(TRACKERS),
                    help="guardar posiciones y huellas con ese tracker en outputs/reid/<tracker>/ (para ajustar_seguidor)")
    ap.add_argument("--trackers", nargs="+", default=list(TRACKERS), choices=list(TRACKERS))
    ap.add_argument("--modelo_campo", default="models/puntos_congelado.pt",
                    help="v1 a propósito: no ha visto ningún partido de 'decidir'")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--procesos", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()

    clips = clips_del_conjunto(a.conjunto)
    print(f"Conjunto {a.conjunto}: {len(clips)} clips")
    if a.detectar:
        detectar(clips, a.modelo_campo, a.device); return 0
    if a.huellas:
        huellas(clips, a.device); return 0
    if a.exportar:
        exportar(clips, a.exportar); return 0

    listos = [c for c in clips if (SALIDA / c / "huellas_det.npy").exists()]
    if len(listos) < len(clips):
        print(f"  ⚠ faltan {len(clips) - len(listos)} clips: ejecuta antes --detectar y --huellas")
    if not listos:
        return 1
    filas, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=a.procesos) as ex:
        futuros = {ex.submit(un_clip, c, a.trackers): c for c in listos}
        for k, fut in enumerate(as_completed(futuros), 1):
            try:
                filas += fut.result()
            except Exception as e:                       # un clip raro no para todo
                print(f"  ✗ {futuros[fut]}: {type(e).__name__}: {e}")
            quedan = (time.time() - t0) / k * (len(listos) - k) / 60
            print(f"  [{k}/{len(listos)}] {futuros[fut]} · ~{quedan:.0f} min restantes", flush=True)
    df = pd.DataFrame(filas)
    SALIDA.mkdir(parents=True, exist_ok=True)
    df.to_csv(SALIDA / f"comparacion_clips_{a.conjunto}.csv", index=False)   # lo caro, guardado ya
    partido = {c: info_clip(ORIGEN / c / "Labels-GameState.json").get("game_id") for c in listos}
    df["partido"] = df["clip"].map(partido)          # df.clip es un método de pandas, no la columna
    df.to_csv(SALIDA / f"comparacion_clips_{a.conjunto}.csv", index=False)
    por_partido = resumir(df, ["tracker", "partido"])
    por_partido.to_csv(SALIDA / f"comparacion_partidos_{a.conjunto}.csv", index=False)
    total = resumir(df, "tracker")

    # ¿en cuántos partidos mejora a ByteTrack? (seguidor con re-ID, % bien)
    base = por_partido[por_partido.tracker == "bytetrack"].set_index("partido").reid_bien_pct
    total["partidos_mejor_que_bytetrack"] = [
        int((por_partido[por_partido.tracker == t].set_index("partido").reid_bien_pct > base).sum())
        if t != "bytetrack" else None for t in total.tracker]
    pd.set_option("display.width", 200)
    print(f"\n{len(listos)} clips de {df.partido.nunique()} partidos ({time.time() - t0:.0f} s)\n")
    print(total.sort_values("reid_bien_pct", ascending=False).to_string(index=False))
    print(f"\nPor partido en {SALIDA / f'comparacion_partidos_{a.conjunto}.csv'}")
    json.dump(total.to_dict("records"), open(SALIDA / f"resumen_{a.conjunto}.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2, default=str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
