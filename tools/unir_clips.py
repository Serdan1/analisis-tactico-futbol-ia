"""Montar un vídeo largo uniendo los clips de 30 s de un partido de SoccerNet (para probar la demo larga, paso 5).

    python tools/unir_clips.py --partido 8
    python main.py --video data/videos/partido8_unido.mp4 --hasta equipos

Entre un clip y el siguiente hay un salto de escena, así que el vídeo sirve para probar la detección de cortes
(E17) y el comportamiento del sistema con muchos minutos seguidos. No tiene repeticiones ni primeros planos de una
retransmisión real.

Además del vídeo se guarda <nombre>_segmentos.csv: en qué fotograma empieza y acaba cada clip, para poder comparar
los cortes que detecta el sistema con los reales y medir cada trozo con la verdad de SoccerNet.

⚠ Son imágenes de SoccerNet: el vídeo se queda en data/ (ignorado por git), nunca en el repositorio.
"""
import argparse
import sys
from pathlib import Path

import cv2
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluacion_soccernet import info_clip  # noqa: E402

ORIGEN = Path("data/soccernet/SN-GSR-2025")


def clips_del_partido(partido: str, origen: Path = ORIGEN) -> list[str]:
    clips = []
    for c in sorted(p.name for p in origen.glob("SNGS-*")):
        etiquetas = origen / c / "Labels-GameState.json"
        if etiquetas.exists() and str(info_clip(etiquetas).get("game_id")) == str(partido):
            clips.append(c)
    return clips


def _leer_en_paralelo(rutas, lote=64):
    """Lee las imágenes con todos los núcleos, en orden y por lotes (sin cargar el clip entero en memoria)."""
    import os
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as ex:
        for i in range(0, len(rutas), lote):
            yield from ex.map(lambda r: cv2.imread(str(r)), rutas[i:i + lote])


def unir(carpetas: list[Path], destino: Path, fps: int = 25) -> pd.DataFrame:
    """Escribe un mp4 con las imágenes de cada carpeta seguidas. Devuelve los segmentos."""
    destino.parent.mkdir(parents=True, exist_ok=True)
    out, tam, filas, n = None, None, [], 0
    for carpeta in carpetas:
        imgs = sorted(Path(carpeta).glob("*.jpg"))
        if not imgs:
            print(f"  ⚠ sin imágenes en {carpeta}, se salta")
            continue
        inicio = n
        for img in _leer_en_paralelo(imgs):
            if out is None:
                tam = (img.shape[1], img.shape[0])
                out = cv2.VideoWriter(str(destino), cv2.VideoWriter_fourcc(*"mp4v"), fps, tam)
            if (img.shape[1], img.shape[0]) != tam:
                img = cv2.resize(img, tam)
            out.write(img)
            n += 1
        filas.append(dict(clip=Path(carpeta).parent.name, frame_inicio=inicio, frame_fin=n - 1,
                          t_inicio_s=round(inicio / fps, 2), t_fin_s=round((n - 1) / fps, 2)))
    if out is not None:
        out.release()
    return pd.DataFrame(filas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--partido", required=True, help="game_id de SoccerNet (p. ej. 8)")
    ap.add_argument("--max_clips", type=int, default=None, help="usar solo los primeros N clips")
    ap.add_argument("--salida", default=None, help="por defecto data/videos/partido<N>_unido.mp4")
    a = ap.parse_args()

    clips = clips_del_partido(a.partido)
    if not clips:
        print(f"✗ No hay clips descargados del partido {a.partido} en {ORIGEN}"); return 1
    clips = clips[:a.max_clips] if a.max_clips else clips
    destino = Path(a.salida or f"data/videos/partido{a.partido}_unido.mp4")
    print(f"Partido {a.partido}: {len(clips)} clips ({clips[0]} … {clips[-1]}) → {destino}")
    seg = unir([ORIGEN / c / "img1" for c in clips], destino)
    ruta_seg = destino.with_name(destino.stem + "_segmentos.csv")
    seg.to_csv(ruta_seg, index=False)
    dur = seg.frame_fin.max() + 1 if len(seg) else 0
    print(f"✓ {dur} fotogramas ({dur / 25 / 60:.1f} min) · {len(seg) - 1} cortes reales · segmentos en {ruta_seg}")
    print(f"Siguiente: python main.py --video {destino.as_posix()} --hasta equipos")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
