"""Ajustar el seguidor para un modelo de re-identificación (validación SNGS-116 a 125).

    python tools/ajustar_seguidor.py                          # osnet_soccernet, sin color
    python tools/ajustar_seguidor.py --modelo osnet_sportsmot

Por qué: el tau de tools/comparar_reid.py (prueba 1) se calibra para "reconocer entre
compañeros", no para seguir. En la prueba 2 eso dejaba al seguidor por debajo del
tracker solo. Aquí se prueban, con el seguidor entero y la verdad de SoccerNet:
  - tau: el calibrado × 0,9 / 1,0 / 1,15 / 1,3
  - tiempo máximo perdido antes de no recuperarlo: 0,5 s / 2 s / sin límite
  - confiar en el tracker (no soltar su número si nadie está cerca): no / sí

Reutiliza outputs/reid/<modelo>/SNGS-XXX/ de comparar_reid.py --seguimiento (no vuelve a
pasar las redes). Se elige con estos clips (validación); el test final es aparte.
Salida: outputs/reid/ajuste_<modelo>.csv
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluacion_soccernet import (cargar_verdad, emparejar, evaluar_posiciones,  # noqa: E402
                                      evaluar_seguimiento)
from src.reid_modelos import COLOR_EN_REID, RUTA_TAUS, huella_reid, variante  # noqa: E402

ORIGEN = Path("data/soccernet/SN-GSR-2025")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", default="osnet_soccernet")
    ap.add_argument("--clips", nargs="+", default=[f"SNGS-{n}" for n in range(116, 126)])
    ap.add_argument("--conjunto", choices=["decidir", "test_independiente", "test_final", "validation", "test"],
                    help="clips de un conjunto separado por partido (ver src.evaluacion_soccernet.clips_del_conjunto)")
    ap.add_argument("--etiqueta", default="", help="la misma subcarpeta de outputs/reid/ que en comparar_reid.py")
    ap.add_argument("--factores_tau", nargs="+", type=float, default=[0.9, 1.0, 1.15, 1.3])
    ap.add_argument("--huecos", nargs="+", default=["0.5", "2", "none"])
    a = ap.parse_args()

    base_reid = Path("outputs/reid") / a.etiqueta if a.etiqueta else Path("outputs/reid")
    if a.conjunto:
        from src.evaluacion_soccernet import clips_del_conjunto
        a.clips = clips_del_conjunto(a.conjunto)
    taus = json.loads(Path(RUTA_TAUS).read_text(encoding="utf-8"))
    tau0 = float(taus[variante(a.modelo)])
    print(f"Modelo {a.modelo} ({'con' if COLOR_EN_REID.get(a.modelo, True) else 'sin'} color) · tau calibrado {tau0}")
    clips = []
    for clip in a.clips:
        c = base_reid / a.modelo / clip
        if not (c / "embeddings.npy").exists():
            print(f"  ⚠ falta {c}/embeddings.npy: ejecuta comparar_reid.py --seguimiento --modelos {a.modelo}")
            continue
        todos = pd.read_csv(c / "posiciones_todos.csv")
        verdad = cargar_verdad(ORIGEN / clip / "Labels-GameState.json")
        _, m = evaluar_posiciones(todos, verdad, emparejar(todos, verdad))
        clips.append((clip, todos, huella_reid(np.load(c / "embeddings.npy"), a.modelo), m))
    if not clips:
        return 1

    huecos = [None if h.lower() == "none" else float(h) for h in a.huecos]
    filas = []
    t0 = time.time()
    for f, hueco, confiar in itertools.product(a.factores_tau, huecos, (False, True)):
        tau = round(tau0 * f, 3)
        kw = dict(max_hueco_s=hueco, margen_cambio=0.3 * tau / 0.80, confiar_tracker=confiar)
        bien = otro = nada = 0
        trk_bien = trk_otro = trk_nada = 0
        for clip, todos, embs, m in clips:
            _, det = evaluar_seguimiento(todos, embs, m, tau, seguir_kw=kw)
            if det.empty:
                continue
            r = det[det.metodo == "reid"]; s = det[det.metodo == "solo_tracker"]
            bien += r.bien.sum(); otro += r.otro.sum(); nada += r.sin_dato.sum()
            trk_bien += s.bien.sum(); trk_otro += s.otro.sum(); trk_nada += s.sin_dato.sum()
        tot = bien + otro + nada
        filas.append(dict(factor_tau=f, tau=tau, max_hueco_s=hueco if hueco is not None else "sin límite",
                          confiar_tracker=confiar, bien_pct=round(100 * bien / tot, 1),
                          otro_pct=round(100 * otro / tot, 1), precision_pct=round(100 * bien / max(bien + otro, 1), 1),
                          tracker_bien_pct=round(100 * trk_bien / (trk_bien + trk_otro + trk_nada), 1)))
        print(f"  tau {tau} · hueco {hueco} · confiar {confiar}: bien {filas[-1]['bien_pct']} %, "
              f"otro {filas[-1]['otro_pct']} % ({time.time() - t0:.0f} s)", flush=True)
    df = pd.DataFrame(filas)
    df.to_csv(base_reid / f"ajuste_{a.modelo}.csv", index=False)
    pd.set_option("display.width", 200)
    print("\nOrdenado por posición correcta (solo configuraciones con menos de un 5 % de otro jugador):")
    print(df[df.otro_pct < 5].sort_values("bien_pct", ascending=False).head(10).to_string(index=False))
    print(f"\nTabla completa en {base_reid / f'ajuste_{a.modelo}.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
