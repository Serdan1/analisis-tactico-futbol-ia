"""Elegir el umbral del detector de cortes de cámara con los partidos de "decidir" (paso 5).

    python tools/ajustar_cortes.py                    # decidir: elige el umbral con el criterio fijado
    python tools/ajustar_cortes.py --medir 0.25       # medir UNA vez ese umbral en el test independiente

Es un clasificador binario con un solo número (Tema 2 de ML): para cada par de fotogramas seguidos, la distancia
de Bhattacharyya entre sus histogramas de color; si pasa del umbral, "hay corte". Los ejemplos salen solos de los
clips de SoccerNet: dentro de un clip no hay cortes (negativos) y entre el último fotograma de un clip y el primero
del siguiente clip del mismo partido sí (positivos), igual que en el vídeo que monta tools/unir_clips.py.

Criterio fijado ANTES de ver resultados (bitácora, E24):
  1. ningún corte falso en los partidos de decidir;
  2. dentro de eso, el umbral que detecta más cortes;
  3. si hay un rango de umbrales igual de buenos, su punto medio (margen a los dos lados).
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluacion_soccernet import clips_del_conjunto, info_clip  # noqa: E402
from src.planos import DetectorCortes  # noqa: E402

ORIGEN = Path("data/soccernet/SN-GSR-2025")


def histogramas_clip(clip: str):
    """Distancias dentro del clip y los histogramas de su primer y último fotograma."""
    det = DetectorCortes()
    imgs = sorted((ORIGEN / clip / "img1").glob("*.jpg"))
    hs = [det.histograma(cv2.imread(str(p))) for p in imgs]
    dentro = [float(cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA)) for a, b in zip(hs, hs[1:])]
    return clip, dentro, hs[0], hs[-1]


def distancias(clips, procesos):
    partido = {c: str(info_clip(ORIGEN / c / "Labels-GameState.json").get("game_id")) for c in clips}
    with ProcessPoolExecutor(max_workers=procesos) as ex:
        res = {c: (d, h0, h1) for c, d, h0, h1 in ex.map(histogramas_clip, clips)}
    filas = []
    for c in clips:
        filas += [dict(partido=partido[c], clip=c, tipo="dentro", d=x) for x in res[c][0]]
    for p in sorted(set(partido.values())):
        cs = sorted(c for c in clips if partido[c] == p)          # el mismo orden que unir_clips.py
        for a, b in zip(cs, cs[1:]):
            d = float(cv2.compareHist(res[a][2], res[b][1], cv2.HISTCMP_BHATTACHARYYA))
            filas.append(dict(partido=p, clip=f"{a}→{b}", tipo="corte", d=d))
    return pd.DataFrame(filas)


def resumen(df, umbral):
    cortes, dentro = df[df.tipo == "corte"], df[df.tipo == "dentro"]
    tp, fp = int((cortes.d > umbral).sum()), int((dentro.d > umbral).sum())
    return dict(umbral=round(umbral, 3), cortes=len(cortes), detectados=tp,
                recall_pct=round(100 * tp / max(len(cortes), 1), 1), cortes_falsos=fp,
                precision_pct=round(100 * tp / max(tp + fp, 1), 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--medir", type=float, help="umbral ya elegido: medirlo una vez en el test independiente")
    ap.add_argument("--procesos", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    conjunto = "test_independiente" if a.medir is not None else "decidir"
    clips = clips_del_conjunto(conjunto)
    print(f"{conjunto}: {len(clips)} clips · {a.procesos} procesos")
    df = distancias(clips, a.procesos)
    Path("outputs").mkdir(exist_ok=True)
    df.to_csv(f"outputs/cortes_distancias_{conjunto}.csv", index=False)
    cortes, dentro = df[df.tipo == "corte"].d, df[df.tipo == "dentro"].d
    print(f"  {len(cortes)} cortes entre clips · {len(dentro)} pares de fotogramas dentro de un plano")
    print(f"  dentro de un plano: máximo {dentro.max():.3f}, percentil 99,9 {dentro.quantile(.999):.3f}")
    print(f"  cortes: mínimo {cortes.min():.3f}, mediana {cortes.median():.3f}")
    if a.medir is not None:
        print("\nMedición única en el test independiente:")
        print(pd.DataFrame([resumen(df, a.medir), resumen(df, 0.35)]).to_string(index=False))
        return 0
    tabla = pd.DataFrame([resumen(df, u) for u in np.arange(0.10, 0.80, 0.01)])
    print("\n" + tabla[tabla.umbral.isin([0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5])].to_string(index=False))
    sin_falsos = tabla[tabla.cortes_falsos == 0]
    mejores = sin_falsos[sin_falsos.detectados == sin_falsos.detectados.max()]
    # rango real de umbrales sin falsos y con esos aciertos: de la mayor distancia dentro de un plano
    # al menor corte que hay que detectar
    if mejores.empty or int(mejores.detectados.iloc[0]) == 0:
        print("\n✗ Ningún umbral detecta cortes sin dar alguno falso"); return 1
    alto = float(np.sort(cortes)[::-1][int(mejores.detectados.iloc[0]) - 1])
    elegido = (dentro.max() + alto) / 2
    print(f"\nCon el criterio fijado: umbral {elegido:.3f} (entre {dentro.max():.3f} y {alto:.3f})")
    print(pd.DataFrame([resumen(df, elegido)]).to_string(index=False))
    print("\nPor partido:\n" + df[df.tipo == "corte"].assign(detectado=lambda x: x.d > elegido)
          .groupby("partido").detectado.agg(["sum", "count"]).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
