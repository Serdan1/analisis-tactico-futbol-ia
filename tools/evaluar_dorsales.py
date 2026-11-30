"""Evaluar la lectura de dorsales con NUESTRAS cajas y tracks, y su efecto en el seguidor (mejora A).

    python tools/evaluar_dorsales.py                                   # SNGS-116 a 125
    python tools/evaluar_dorsales.py --base outputs --clips SNGS-126 ...

Para cada clip:
1. Lee el dorsal de cada track (src.dorsales.dorsales_por_track) y lo guarda en
   <base>/<clip>/dorsales.csv (lo usan el seguidor y la exportación a GS-HOTA).
2. Compara con la verdad: cada track nuestro se empareja con el jugador real con
   el que más coincide (IoU >= 0,5). ¿Hemos leído su dorsal? ¿Bien o mal?
3. Repite la evaluación del seguidor prudente con y sin dorsales.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dorsales import MODELO_DORSALES, LectorDorsales, dorsales_por_track  # noqa: E402
from src.evaluacion_soccernet import cargar_verdad, emparejar, evaluar_clip  # noqa: E402
from src.reid_modelos import COLOR_EN_REID, tau_de  # noqa: E402

ORIGEN = Path("data/soccernet/SN-GSR-2025")


def comparar_con_verdad(todos, verdad, dors) -> dict:
    p = emparejar(todos, verdad)
    p["track_id"] = todos.loc[p.i_nuestro, "track_id"].to_numpy()
    p["dorsal_real"] = verdad.loc[p.i_verdad, "dorsal"].to_numpy()
    real = p.groupby("track_id").dorsal_real.agg(lambda s: s.mode().iloc[0] if s.notna().any() else None)
    d = dors.set_index("track_id").join(real.rename("dorsal_real"), how="inner")
    d = d[d.dorsal_real.notna()]
    leidos = d[d.dorsal.notna()]
    bien = (leidos.dorsal.astype(int) == leidos.dorsal_real.astype(int)).sum()
    # Por tiempo: fracción de detecciones de jugadores reales cuyo track tiene un dorsal leído bien
    det = p[p.dorsal_real.notna()].merge(dors[["track_id", "dorsal"]], on="track_id", how="left")
    det_bien = (det.dorsal.notna() & (det.dorsal.astype("Float64") == det.dorsal_real.astype(float))).mean()
    return dict(tracks=len(d), leidos=len(leidos), bien=int(bien), mal=int(len(leidos) - bien),
                tiempo_con_dorsal_bien_pct=round(100 * float(det_bien), 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="outputs/puntos_congelado_mi4")
    ap.add_argument("--clips", nargs="+", default=[f"SNGS-{n}" for n in range(116, 126)])
    ap.add_argument("--modelo", default=MODELO_DORSALES)
    ap.add_argument("--cada", type=int, default=2)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    lector = LectorDorsales(a.modelo, a.device)
    tau, modelo = tau_de("resnet18"), "resnet18"
    filas = []
    for clip in a.clips:
        carpeta = Path(a.base) / clip
        if not (carpeta / "posiciones_todos.csv").exists():
            print(f"  ⚠ falta {carpeta}/posiciones_todos.csv"); continue
        if (carpeta / "huellas.json").exists():
            modelo = json.load(open(carpeta / "huellas.json"))["modelo"]
            tau = tau_de(modelo) or tau
        todos = pd.read_csv(carpeta / "posiciones_todos.csv")
        dors = dorsales_por_track(ORIGEN / clip / "img1", todos, lector, cada=a.cada, progreso=False)
        dors.to_csv(carpeta / "dorsales.csv", index=False)
        verdad = cargar_verdad(ORIGEN / clip / "Labels-GameState.json")
        r = dict(clip=clip, **comparar_con_verdad(todos, verdad, dors))
        gt = ORIGEN / clip / "Labels-GameState.json"
        dic = {int(t): int(d) for t, d in zip(dors.track_id, dors.dorsal) if pd.notna(d)}
        for nombre, kw in [("sin_dorsal", {}), ("con_dorsal", {"dorsales": dic})]:
            s = evaluar_clip(carpeta, gt, tau=tau, usar_color=COLOR_EN_REID.get(modelo, True), seguir_kw=dict(max_hueco_s=0.5, margen_cambio=0.3 * tau / 0.80,
                                                                   **kw)).get("seguimiento", {}).get("reid", {})
            r[f"{nombre}_bien_pct"], r[f"{nombre}_otro_pct"] = s.get("bien_pct"), s.get("otro_pct")
        filas.append(r)
        print(f"  {clip}: {r['leidos']}/{r['tracks']} tracks con dorsal ({r['mal']} mal) · seguidor prudente "
              f"{r['sin_dorsal_bien_pct']} % → {r['con_dorsal_bien_pct']} % bien, "
              f"{r['sin_dorsal_otro_pct']} % → {r['con_dorsal_otro_pct']} % de otro", flush=True)
    df = pd.DataFrame(filas)
    if df.empty:
        return 1
    df.to_csv(Path(a.base) / "dorsales_evaluacion.csv", index=False)
    tot = df[["tracks", "leidos", "bien", "mal"]].sum()
    print(f"\n✓ Tracks con dorsal leído: {tot.leidos}/{tot.tracks} ({100 * tot.leidos / tot.tracks:.0f} %), "
          f"de ellos mal: {tot.mal} ({100 * tot.mal / max(tot.leidos, 1):.0f} %)")
    print(f"  Tiempo con el dorsal bien leído: {df.tiempo_con_dorsal_bien_pct.mean():.1f} % (media de clips)")
    print(f"  Seguidor prudente: bien {df.sin_dorsal_bien_pct.mean():.1f} % → {df.con_dorsal_bien_pct.mean():.1f} %, "
          f"de otro {df.sin_dorsal_otro_pct.mean():.1f} % → {df.con_dorsal_otro_pct.mean():.1f} %")
    print(f"  dorsales.csv guardado en cada clip: tools/gs_hota.py --base {a.base} ya exporta los dorsales")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
