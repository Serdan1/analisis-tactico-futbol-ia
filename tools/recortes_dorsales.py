"""Recortes de la zona del dorsal desde SoccerNet GSR, para entrenar el lector (mejora A).

    python tools/recortes_dorsales.py                       # train (+ valid si está descargado)
    python tools/recortes_dorsales.py --cada 5              # más recortes

SoccerNet trae el dorsal de cada jugador (atributo "jersey" del track). Se recorta
el torso de cada caja real con src.dorsales.zona_dorsal (el mismo recorte que
usará el lector) y se guarda con su número.

Partes:
  train : clips de los splits train y valid, menos los últimos --val_clips
  val   : esos últimos clips (para elegir la mejor época; clips enteros aparte)
  eval  : SNGS-116 a 125 del split test, solo para medir (nunca para entrenar)

Salida en data/dorsales/ (no se sube a GitHub):
  <parte>/<clip>_<frame>_<id>.jpg  y  etiquetas.csv
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dorsales import fotogramas, zona_dorsal  # noqa: E402
from src.evaluacion_soccernet import cargar_verdad  # noqa: E402

ORIGEN = Path("data/soccernet/SN-GSR-2025")
DESTINO = Path("data/dorsales")
EVAL = [f"SNGS-{n}" for n in range(116, 126)]


def recortar_clip(clip: str, parte: str, cada: int, min_alto: int) -> list[dict]:
    v = cargar_verdad(ORIGEN / clip / "Labels-GameState.json")
    v = v[v.rol.isin(["jugador", "portero"]) & v.dorsal.notna() & (v.y2 - v.y1 >= min_alto) & (v.frame % cada == 0)]
    filas = []
    por_frame = v.groupby("frame").indices
    v = v.reset_index(drop=True)
    for f, im in fotogramas(ORIGEN / clip / "img1", sorted(por_frame)):
        for i in por_frame[f]:
            r = v.iloc[i]
            try:
                dorsal = int(r.dorsal)
            except ValueError:
                continue
            if not 0 <= dorsal <= 99:
                continue
            rec = zona_dorsal(im, int(r.x1), int(r.y1), int(r.x2), int(r.y2))
            if rec is None:
                continue
            nombre = f"{parte}/{clip}_{f:04d}_{int(r.gt_id)}.jpg"
            cv2.imwrite(str(DESTINO / nombre), rec, [cv2.IMWRITE_JPEG_QUALITY, 92])
            filas.append(dict(ruta=nombre, clip=clip, frame=f, gt_id=int(r.gt_id), dorsal=dorsal,
                              alto_px=int(r.y2 - r.y1), parte=parte))
    return filas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cada", type=int, default=10, help="1 de cada N fotogramas")
    ap.add_argument("--min_alto", type=int, default=40, help="alto mínimo de la caja en píxeles")
    ap.add_argument("--val_clips", type=int, default=8)
    a = ap.parse_args()

    info = json.load(open(ORIGEN / "sequences_info.json"))
    entreno = [s["name"] for k in ("train", "validation") for s in info[k]
               if (ORIGEN / s["name"] / "Labels-GameState.json").exists()]
    evaluacion = [c for c in EVAL if (ORIGEN / c / "Labels-GameState.json").exists()]
    if not entreno:
        print("✗ No hay clips de train ni de valid: tools/descargar_soccernet.py --split train"); return 1
    val = set(entreno[-a.val_clips:])
    shutil.rmtree(DESTINO, ignore_errors=True)
    for p in ("train", "val", "eval"):
        (DESTINO / p).mkdir(parents=True, exist_ok=True)

    filas = []
    tareas = [(c, "val" if c in val else "train") for c in entreno] + [(c, "eval") for c in evaluacion]
    for k, (clip, parte) in enumerate(tareas, 1):
        nuevas = recortar_clip(clip, parte, a.cada, a.min_alto)
        filas += nuevas
        print(f"  [{k}/{len(tareas)}] {clip} ({parte}): {len(nuevas)} recortes", flush=True)
    df = pd.DataFrame(filas)
    df.to_csv(DESTINO / "etiquetas.csv", index=False)
    print(f"\n✓ {len(df)} recortes en {DESTINO}: " + ", ".join(f"{p} {n}" for p, n in df.parte.value_counts().items()))
    print(f"  {df.dorsal.nunique()} dorsales distintos. Siguiente: python tools/entrenar_dorsales.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
