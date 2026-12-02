"""Unir los trozos de cada jugador (punto 3): elegir tau y hueco máximo en el conjunto "decidir".

    python tools/ajustar_union.py

Usa las posiciones y huellas de McByte que dejó `comparar_trackers.py --exportar mcbyte`
(outputs/reid/mcbyte/osnet_sportsmot/SNGS-XXX/): no vuelve a pasar YOLO ni la red.
Para cada combinación (tau de unión × hueco máximo) y cada clip:
  1. se unen los trozos (src/unir_trozos.py);
  2. se mide con la verdad de SoccerNet:
     - uniones bien: las dos partes son la misma persona real
     - cambios de número por jugador
     - seguir a un jugador solo con el número (ya unido) y con el seguidor de D27
"sin unir" es la referencia (lo de ahora). El criterio para elegir está en docs/bitacora.md (E21).
Salida: outputs/reid/mcbyte/union.csv y union_partidos.csv
"""
import argparse
import itertools
import os
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluacion_soccernet import (cambios_de_numero, cargar_verdad, clips_del_conjunto,  # noqa: E402
                                      emparejar, evaluar_posiciones, evaluar_seguimiento, info_clip)
from src.reid_modelos import huella_reid, reglas_seguidor  # noqa: E402
from src.unir_trozos import unir_trozos  # noqa: E402

ORIGEN = Path("data/soccernet/SN-GSR-2025")
MODELO = "osnet_sportsmot"
BASE = Path("outputs/reid/mcbyte")


def un_clip(clip: str, combinaciones) -> list[dict]:
    c = BASE / MODELO / clip
    todos = pd.read_csv(c / "posiciones_todos.csv")
    embs = huella_reid(np.load(c / "embeddings.npy"), MODELO)
    verdad = cargar_verdad(ORIGEN / clip / "Labels-GameState.json")
    reglas = reglas_seguidor(MODELO)
    tau_seg = reglas.pop("tau")
    # quién es cada trozo del tracker (persona real mayoritaria), para saber si una unión está bien
    _, m0 = evaluar_posiciones(todos, verdad, emparejar(todos, verdad))
    duenyo = m0.groupby("track_id").gt_id.agg(lambda s: s.value_counts().index[0])
    filas = []
    for tau, hueco in combinaciones:
        if tau is None:
            unido, uniones = todos, pd.DataFrame(columns=["de", "a"])
        else:
            unido, uniones = unir_trozos(todos, embs, tau=tau, max_hueco_s=hueco)
        ok = [duenyo.get(u.de) is not None and duenyo.get(u.de) == duenyo.get(u.a) for u in uniones.itertuples()]
        sabidas = [duenyo.get(u.de) is not None and duenyo.get(u.a) is not None for u in uniones.itertuples()]
        _, m = evaluar_posiciones(unido, verdad, emparejar(unido, verdad))
        tr = cambios_de_numero(m)
        _, det = evaluar_seguimiento(unido, embs, m, tau_seg, seguir_kw=reglas)
        fila = dict(clip=clip, tau_union=tau if tau is not None else "sin unir",
                    max_hueco_s=hueco if hueco is not None else "sin límite",
                    uniones=len(uniones), uniones_evaluables=int(sum(sabidas)), uniones_bien=int(sum(ok)),
                    jugadores_reales=tr["jugadores_reales"], cambios=tr["cambios_de_numero"])
        for metodo, pref in (("solo_tracker", "numero"), ("reid", "seguidor")):
            g = det[det.metodo == metodo] if not det.empty else det
            for col in ("bien", "otro", "sin_dato"):
                fila[f"{pref}_{col}"] = int(g[col].sum()) if len(g) else 0
        filas.append(fila)
    return filas


def resumir(df, por):
    g = df.groupby(por, sort=False).sum(numeric_only=True)
    r = pd.DataFrame(index=g.index)
    r["uniones"] = g.uniones
    r["uniones_bien_pct"] = (100 * g.uniones_bien / g.uniones_evaluables.clip(lower=1)).round(1)
    r["cambios_por_jugador"] = (g.cambios / g.jugadores_reales.clip(lower=1)).round(2)
    for pref in ("numero", "seguidor"):
        tot = (g[f"{pref}_bien"] + g[f"{pref}_otro"] + g[f"{pref}_sin_dato"]).clip(lower=1)
        r[f"{pref}_bien_pct"] = (100 * g[f"{pref}_bien"] / tot).round(1)
        r[f"{pref}_otro_pct"] = (100 * g[f"{pref}_otro"] / tot).round(1)
    return r.reset_index()


def main():
    from concurrent.futures import ProcessPoolExecutor, as_completed
    ap = argparse.ArgumentParser()
    ap.add_argument("--conjunto", default="decidir")
    ap.add_argument("--taus", nargs="+", type=float, default=[0.25, 0.35, 0.45, 0.55, 0.65])
    ap.add_argument("--huecos", nargs="+", default=["3", "10", "none"])
    ap.add_argument("--procesos", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    huecos = [None if h.lower() == "none" else float(h) for h in a.huecos]
    combinaciones = [(None, None)] + list(itertools.product(a.taus, huecos))
    clips = [c for c in clips_del_conjunto(a.conjunto) if (BASE / MODELO / c / "embeddings.npy").exists()]
    if not clips:
        print("✗ Faltan las posiciones de McByte: python tools/comparar_trackers.py --exportar mcbyte"); return 1
    print(f"{len(clips)} clips · {len(combinaciones)} combinaciones (la primera, sin unir) · {a.procesos} a la vez")
    filas, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=a.procesos) as ex:
        futuros = {ex.submit(un_clip, c, combinaciones): c for c in clips}
        for k, fut in enumerate(as_completed(futuros), 1):
            try:
                filas += fut.result()
            except Exception as e:
                print(f"  ✗ {futuros[fut]}: {type(e).__name__}: {e}")
            print(f"  [{k}/{len(clips)}] {futuros[fut]} · ~{(time.time() - t0) / k * (len(clips) - k) / 60:.0f} min "
                  "restantes", flush=True)
    df = pd.DataFrame(filas)
    df.to_csv(BASE / "union_clips.csv", index=False)
    df["partido"] = df["clip"].map({c: info_clip(ORIGEN / c / "Labels-GameState.json").get("game_id") for c in clips})
    claves = ["tau_union", "max_hueco_s"]
    total = resumir(df, claves)
    por_partido = resumir(df, claves + ["partido"])
    por_partido.to_csv(BASE / "union_partidos.csv", index=False)
    base = por_partido[por_partido.tau_union == "sin unir"].set_index("partido").seguidor_bien_pct
    total["partidos_mejor"] = [
        int((g.set_index("partido").seguidor_bien_pct > base).sum())
        for _, g in por_partido.groupby(claves, sort=False)]
    total.to_csv(BASE / "union.csv", index=False)
    pd.set_option("display.width", 220)
    print(f"\n{len(clips)} clips de {df.partido.nunique()} partidos ({time.time() - t0:.0f} s)\n")
    print(total.sort_values("seguidor_bien_pct", ascending=False).to_string(index=False))
    print(f"\nTabla en {BASE / 'union.csv'} · por partido en {BASE / 'union_partidos.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
