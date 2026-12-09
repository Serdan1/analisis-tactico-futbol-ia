"""Revisar a mano si la re-identificación ha seguido al jugador correcto (E26).

Con --recuperar (experimental) el seguidor vuelve a coger al jugador aunque lleve mucho tiempo
fuera de la imagen. Sin etiquetas del vídeo no hay forma automática de saber si acertó, así que
se hace como con un conjunto de test etiquetado a mano: se revisa CADA cambio de número (cruces y recuperaciones).

    python tools/revisar_reid.py --video data/videos/X.mp4            # 1. hoja de revisión
    (abrir outputs/X/revision_reid.csv y poner s / n en la columna correcto)
    python tools/revisar_reid.py --video data/videos/X.mp4 --resumen  # 2. cuánto acierta

La hoja (revision_reid_*.jpg) pone, para cada cambio, el jugador JUSTO ANTES y el
que el sistema cogió al volver, con la distancia a la galería (d), la del segundo candidato (d2)
y los fotogramas que dependen de esa decisión.

⚠ Las hojas son fotogramas del vídeo: se quedan en outputs/ (ignorado por git).
"""
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

HUECO_S = 2.0          # recuperación = volver a tenerlo tras más de 2 s sin verlo; si no, cruce
POR_HOJA = 12
ALTO = 180


def eventos(seg: pd.DataFrame) -> pd.DataFrame:
    """Una fila por cada vez que el seguidor pasa a OTRO número del tracker.

    Son las decisiones de re-identificación: un cambio en un cruce (hueco corto) o una
    recuperación tras perderlo (hueco de más de 2 s). Si el tracker solo sigue con el mismo
    número no hay nada que decidir (el tracker solo se equivoca ~2 % de las veces).
    Para cada una: el último fotograma visto antes, los fotogramas que dependen de ella y
    la velocidad que haría falta para ir de una posición a la otra (más de ~9 m/s es imposible).
    """
    v = seg[seg.valido == 1].reset_index(drop=True)
    cambia = v.index[(v.track_id != v.track_id.shift()) & (v.index > 0)].tolist()
    filas = []
    for j, i in enumerate(cambia):
        fin = cambia[j + 1] if j + 1 < len(cambia) else len(v)
        r, antes = v.loc[i], v.loc[i - 1]
        d2 = r.get("d_segundo", np.nan)
        dt = max(float(r.t_s - antes.t_s), 0.04)
        vel = float(np.hypot(r.x_m - antes.x_m, r.y_m - antes.y_m)) / dt
        filas.append(dict(n=j + 1, tipo="recuperación" if dt > HUECO_S else "cruce",
                          frame=int(r.frame), t=f"{int(r.t_s // 60):02d}:{r.t_s % 60:04.1f}",
                          track=int(r.track_id), frame_antes=int(antes.frame), track_antes=int(antes.track_id),
                          hueco_s=round(dt, 1), vel_ms=round(vel, 1), d=round(float(r.distancia), 3),
                          d2=round(float(d2), 3) if pd.notna(d2) else np.nan,
                          margen=round(float(d2 - r.distancia), 3) if pd.notna(d2) else np.nan,
                          fotogramas=int(fin - i), correcto=""))
    primer_tramo = int(cambia[0]) if cambia else len(v)
    return pd.DataFrame(filas), primer_tramo


def recorte(cap, cajas, frame, track):
    import cv2
    fila = cajas[(cajas.frame == frame) & (cajas.track_id == track)]
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
    ok, img = cap.read()
    if not ok or fila.empty:
        return np.full((ALTO, ALTO // 2, 3), 60, np.uint8)
    x1, y1, x2, y2 = fila[["x1", "y1", "x2", "y2"]].iloc[0].astype(int)
    h, w = y2 - y1, x2 - x1
    x1, y1 = max(0, x1 - w // 4), max(0, y1 - h // 8)
    x2, y2 = min(img.shape[1], x2 + w // 4), min(img.shape[0], y2 + h // 8)
    c = img[y1:y2, x1:x2]
    return cv2.resize(c, (max(1, int(c.shape[1] * ALTO / max(1, c.shape[0]))), ALTO))


def hojas(video, salida, ev, seg, cajas):
    import cv2
    cap = cv2.VideoCapture(str(video))
    v = seg[seg.valido == 1]
    t0 = int(v.track_id.iloc[0])
    gal = [recorte(cap, cajas, int(f), t0) for f in v[v.track_id == t0].frame.iloc[::5][:5]]
    texto = lambda im, s, y: cv2.putText(im, s, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    rutas = []
    for p in range(0, max(1, len(ev)), POR_HOJA):
        filas = []
        cab = np.zeros((ALTO + 40, 1100, 3), np.uint8)
        x = 8
        for g in gal:
            if x + g.shape[1] < cab.shape[1]:
                cab[32:32 + ALTO, x:x + g.shape[1]] = g
                x += g.shape[1] + 6
        texto(cab, "GALERIA: el jugador elegido al principio", 22)
        filas.append(cab)
        for r in ev.iloc[p:p + POR_HOJA].itertuples():
            fila = np.zeros((ALTO + 40, 1100, 3), np.uint8)
            a = recorte(cap, cajas, r.frame_antes, r.track_antes)
            b = recorte(cap, cajas, r.frame, r.track)
            fila[32:32 + ALTO, 8:8 + a.shape[1]] = a[:, :min(a.shape[1], 400)]
            xb = 8 + min(a.shape[1], 400) + 40
            fila[32:32 + ALTO, xb:xb + b.shape[1]] = b[:, :min(b.shape[1], 1100 - xb)]
            aviso = "  VELOCIDAD IMPOSIBLE" if r.vel_ms > 9 else ""
            texto(fila, f"#{r.n} {r.tipo.replace('ó', 'o')}  {r.t}  antes -> despues ({r.hueco_s:.1f} s)  d={r.d:.2f}  d2={r.d2}"
                        f"  {r.vel_ms} m/s  cubre {r.fotogramas} fot.{aviso}", 22)
            filas.append(fila)
        ruta = salida / f"revision_reid_{p // POR_HOJA + 1}.jpg"
        cv2.imwrite(str(ruta), np.vstack(filas))
        rutas.append(ruta)
    return rutas


def video_control(video, salida, seg, cajas, ev):
    """Vídeo con el jugador seguido en un recuadro: verde normal, rojo 3 s tras cada cambio de número."""
    import cv2
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ruta = salida / "revision_reid.mp4"
    out = cv2.VideoWriter(str(ruta), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    caja = seg[seg.valido == 1].merge(cajas, on=["frame", "track_id"]).set_index("frame")
    avisos = {int(r.frame): r for r in ev.itertuples()}
    rojo_hasta, aviso = -1, ""
    f = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if f in avisos:
            r = avisos[f]
            rojo_hasta, aviso = f + int(3 * fps), f"#{r.n} {r.tipo.replace('ó', 'o')}: ahora es el {r.track} (d={r.d:.2f})"
        color = (0, 0, 255) if f <= rojo_hasta else (0, 220, 0)
        if f in caja.index:
            x1, y1, x2, y2 = caja.loc[f, ["x1", "y1", "x2", "y2"]].astype(int)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
        else:
            cv2.putText(img, "sin dato (no lo ve o no esta seguro)", (30, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 200, 255), 2)
        if f <= rojo_hasta:
            cv2.putText(img, aviso, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 3)
        cv2.putText(img, f"{int(f / fps // 60):02d}:{f / fps % 60:04.1f}", (w - 170, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        out.write(img)
        f += 1
    out.release()
    return ruta


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - m, c + m


def resumen(salida, primer_tramo):
    ev = pd.read_csv(salida / "revision_reid.csv", dtype={"correcto": str})
    marc = ev[ev.correcto.str.strip().str.lower().isin(["s", "n"])]
    ok = marc.correcto.str.strip().str.lower() == "s"
    lo, hi = wilson(int(ok.sum()), len(marc))
    print(f"Cambios de número revisados: {len(marc)} de {len(ev)}")
    if len(marc):
        print(f"  Correctas: {ok.sum()} de {len(marc)} = {ok.mean():.0%}  (IC 95 %: {lo:.0%} - {hi:.0%})")
        f_ok, f_tot = marc.fotogramas[ok].sum(), marc.fotogramas.sum()
        print(f"  Fotogramas que dependen de ellas: {f_ok} de {f_tot} en el jugador correcto ({f_ok / f_tot:.0%})")
        mal = marc[~ok]
        if len(mal):
            print(f"  Las erróneas tenían d media {mal.d.mean():.2f} y margen medio {mal.margen.mean():.2f};"
                  f" las buenas, d {marc[ok].d.mean():.2f} y margen {marc[ok].margen.mean():.2f}")
    print(f"  Antes de la primera pérdida: {primer_tramo} fotogramas con el seguimiento normal (sin recuperar).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--salida", default="outputs")
    ap.add_argument("--resumen", action="store_true", help="calcular el acierto con la columna correcto ya rellenada")
    ap.add_argument("--video_control", action="store_true",
                    help="además, un vídeo con el jugador seguido recuadrado (rojo tras cada cambio de número)")
    a = ap.parse_args()
    salida = Path(a.salida) / Path(a.video).stem
    seg = pd.read_csv(salida / "seguidor.csv")
    ev, primer_tramo = eventos(seg)
    if a.resumen:
        return resumen(salida, primer_tramo)
    ruta_csv = salida / "revision_reid.csv"
    if ruta_csv.exists():
        print(f"⚠ {ruta_csv} ya existe: no lo sobrescribo (bórralo si quieres empezar de cero).")
    else:
        ev.to_csv(ruta_csv, index=False)
    n_imp = int((ev.vel_ms > 9).sum()) if len(ev) else 0
    print(f"{len(ev)} cambios de número que revisar ({(ev.tipo == 'recuperación').sum() if len(ev) else 0} recuperaciones)"
          f" · {primer_tramo} fotogramas antes del primero · {n_imp} con velocidad imposible (> 9 m/s)")
    if len(ev):
        cajas = pd.read_csv(salida / "posiciones_todos.csv", usecols=["frame", "track_id", "x1", "y1", "x2", "y2"])
        for r in hojas(a.video, salida, ev, seg, cajas):
            print(f"  hoja: {r}")
        if a.video_control:
            print(f"  vídeo: {video_control(a.video, salida, seg, cajas, ev)}")
        print(f"Abre las hojas y escribe s (sí es él) o n (no es él) en la columna 'correcto' de {ruta_csv};"
              f" luego: python tools/revisar_reid.py --video {a.video} --resumen")


if __name__ == "__main__":
    main()
