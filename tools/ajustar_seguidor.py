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


def combinaciones(tau0, factores, huecos):
    for f, hueco, confiar in itertools.product(factores, huecos, (False, True)):
        tau = round(tau0 * f, 3)
        yield (f, tau, hueco, confiar), dict(max_hueco_s=hueco, margen_cambio=0.3 * tau / 0.80,
                                             confiar_tracker=confiar)


def un_clip(carpeta: str, clip: str, modelo: str, tau0: float, factores, huecos) -> dict:
    """Todas las combinaciones en un clip (se ejecuta en un proceso aparte). Devuelve las sumas por combinación."""
    c = Path(carpeta)
    todos = pd.read_csv(c / "posiciones_todos.csv")
    verdad = cargar_verdad(ORIGEN / clip / "Labels-GameState.json")
    _, m = evaluar_posiciones(todos, verdad, emparejar(todos, verdad))
    embs = huella_reid(np.load(c / "embeddings.npy"), modelo)
    sumas = {}
    for clave, kw in combinaciones(tau0, factores, huecos):
        _, det = evaluar_seguimiento(todos, embs, m, clave[1], seguir_kw=kw)
        if det.empty:
            continue
        r = det[det.metodo == "reid"]; s = det[det.metodo == "solo_tracker"]
        sumas[clave] = np.array([r.bien.sum(), r.otro.sum(), r.sin_dato.sum(),
                                 s.bien.sum(), s.otro.sum(), s.sin_dato.sum()], float)
    return sumas


def main():
    import os
    from concurrent.futures import ProcessPoolExecutor, as_completed
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", nargs="+", default=["osnet_soccernet"],
                    help="uno o varios modelos (se ajustan uno detrás de otro)")
    ap.add_argument("--clips", nargs="+", default=[f"SNGS-{n}" for n in range(116, 126)])
    ap.add_argument("--conjunto", choices=["decidir", "test_independiente", "test_final", "validation", "test"],
                    help="clips de un conjunto separado por partido (ver src.evaluacion_soccernet.clips_del_conjunto)")
    ap.add_argument("--etiqueta", default="", help="la misma subcarpeta de outputs/reid/ que en comparar_reid.py")
    ap.add_argument("--factores_tau", nargs="+", type=float, default=[0.9, 1.0, 1.15, 1.3])
    ap.add_argument("--huecos", nargs="+", default=["0.5", "2", "none"])
    ap.add_argument("--procesos", type=int, default=max(1, (os.cpu_count() or 2) - 2),
                    help="clips a la vez (núcleos del procesador); por defecto todos menos 2")
    a = ap.parse_args()

    base_reid = Path("outputs/reid") / a.etiqueta if a.etiqueta else Path("outputs/reid")
    if a.conjunto:
        from src.evaluacion_soccernet import clips_del_conjunto
        a.clips = clips_del_conjunto(a.conjunto)
    taus = json.loads(Path(RUTA_TAUS).read_text(encoding="utf-8"))
    huecos = [None if h.lower() == "none" else float(h) for h in a.huecos]
    n_comb = len(a.factores_tau) * len(huecos) * 2

    for modelo in a.modelo:
        tau0 = float(taus[variante(modelo)])
        print(f"Modelo {modelo} ({'con' if COLOR_EN_REID.get(modelo, True) else 'sin'} color) · tau calibrado {tau0}"
              f" · {n_comb} combinaciones · {a.procesos} clips a la vez")
        trabajos = [(str(base_reid / modelo / clip), clip) for clip in a.clips
                    if (base_reid / modelo / clip / "embeddings.npy").exists()]
        if len(trabajos) < len(a.clips):
            print(f"  ⚠ faltan huellas de {len(a.clips) - len(trabajos)} clips: "
                  f"comparar_reid.py --seguimiento --modelos {modelo}")
        if not trabajos:
            continue
        total, t0 = {}, time.time()
        with ProcessPoolExecutor(max_workers=a.procesos) as ex:
            futuros = {ex.submit(un_clip, carpeta, clip, modelo, tau0, a.factores_tau, huecos): clip
                       for carpeta, clip in trabajos}
            for k, fut in enumerate(as_completed(futuros), 1):
                for clave, v in fut.result().items():
                    total[clave] = total.get(clave, 0) + v
                quedan = (time.time() - t0) / k * (len(trabajos) - k) / 60
                print(f"  [{k}/{len(trabajos)}] {futuros[fut]} listo · ~{quedan:.0f} min restantes", flush=True)
        filas = []
        for (f, tau, hueco, confiar), v in sorted(total.items(), key=lambda kv: (kv[0][0], str(kv[0][2]), kv[0][3])):
            bien, otro, nada, tb, to, tn = v
            tot = bien + otro + nada
            filas.append(dict(factor_tau=f, tau=tau, max_hueco_s=hueco if hueco is not None else "sin límite",
                              confiar_tracker=confiar, bien_pct=round(100 * bien / tot, 1),
                              otro_pct=round(100 * otro / tot, 1),
                              precision_pct=round(100 * bien / max(bien + otro, 1), 1),
                              tracker_bien_pct=round(100 * tb / (tb + to + tn), 1),
                              tracker_otro_pct=round(100 * to / (tb + to + tn), 1)))
        df = pd.DataFrame(filas)
        df.to_csv(base_reid / f"ajuste_{modelo}.csv", index=False)
        pd.set_option("display.width", 200)
        print(f"\n{modelo} · las 10 mejores con menos de un 5 % de otro jugador ({time.time() - t0:.0f} s):")
        print(df[df.otro_pct < 5].sort_values("bien_pct", ascending=False).head(10).to_string(index=False))
        print(f"Tabla completa en {base_reid / f'ajuste_{modelo}.csv'}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
