"""Unir los trozos de un mismo jugador en todo el clip (punto 3 del plan).

El tracker (McByte) parte la vida de cada jugador en ~5 trozos en 30 s: cada vez que lo pierde, le da un
número nuevo. El seguidor (seguir_jugador) solo mira hacia delante y como mucho 2 s. Aquí se mira el clip
entero de una vez y se unen dos trozos A -> B (A termina antes de que empiece B) si:

1. no están nunca en la imagen a la vez (una persona no puede estar en dos sitios);
2. son de la misma clase (jugador con jugador; nunca un árbitro con un jugador);
3. la distancia entre el final de A y el principio de B se puede correr en ese tiempo
   (10 m/s + 3 m de margen, como el seguidor); sin posición en metros, solo huecos de 1 s o menos;
4. el hueco entre los dos no pasa de `max_hueco_s`;
5. sus huellas medias se parecen (distancia <= `tau`).

Se unen primero las parejas más parecidas ("goloso"): cada trozo tiene como mucho un trozo antes y uno
después, así que el resultado son cadenas. Al unir, se compara también la huella media de las dos cadenas
enteras, para que una cadena no vaya "derivando" poco a poco hacia otro jugador.

Resultado: posiciones_todos.csv con `track_id` = número de la cadena y `track_original` = el del tracker.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

VEL_MAX_MS, MARGEN_M, SIN_POSICION_MAX_S = 10.0, 3.0, 1.0
# Elegido en E21 (D28) con los 68 clips de decidir, McByte y huellas OSNet deportes, con el criterio fijado antes.
# Solo vale para esas huellas: con otro modelo de re-ID las distancias tienen otra escala y no se une.
UNION = {"osnet_sportsmot": dict(tau=0.35, max_hueco_s=3.0)}


def _clase(todos: pd.DataFrame) -> pd.Series:
    c = todos.groupby("track_id").clase.agg(lambda s: s.value_counts().index[0])
    return c.replace({"portero": "jugador"})           # el detector confunde a menudo portero y jugador


def resumen_trozos(todos: pd.DataFrame, embs: np.ndarray) -> pd.DataFrame:
    """Una fila por trozo: inicio, fin, primera y última posición válida, clase y huella media."""
    t = todos.reset_index(drop=True)
    e = np.asarray(embs, np.float32)
    filas = []
    clase = _clase(t)
    for tid, g in t.groupby("track_id"):
        g = g.sort_values("frame")
        v = g[g.valido == 1]
        h = e[g.index.to_numpy()]
        h = h[np.linalg.norm(h, axis=1) > 0.5]          # filas sin huella (todo ceros) fuera
        media = h.mean(0) if len(h) else np.zeros(e.shape[1], np.float32)
        n = np.linalg.norm(media)
        filas.append(dict(track_id=int(tid), ini=int(g.frame.iloc[0]), fin=int(g.frame.iloc[-1]),
                          n=len(g), clase=clase[tid],
                          f_ini_v=int(v.frame.iloc[0]) if len(v) else -1,
                          x_ini=float(v.x_m.iloc[0]) if len(v) else np.nan,
                          y_ini=float(v.y_m.iloc[0]) if len(v) else np.nan,
                          f_fin_v=int(v.frame.iloc[-1]) if len(v) else -1,
                          x_fin=float(v.x_m.iloc[-1]) if len(v) else np.nan,
                          y_fin=float(v.y_m.iloc[-1]) if len(v) else np.nan,
                          huella=media / n if n > 0 else media, n_huellas=len(h)))
    return pd.DataFrame(filas)


def _posible(a, b, fps: float, max_hueco_s: float | None) -> bool:
    """¿Puede el jugador del trozo a (anterior) ser el del trozo b (posterior)?"""
    if a.fin >= b.ini or a.clase != b.clase:
        return False
    hueco = (b.ini - a.fin) / fps
    if max_hueco_s is not None and hueco > max_hueco_s:
        return False
    if a.f_fin_v < 0 or b.f_ini_v < 0 or np.isnan(a.x_fin) or np.isnan(b.x_ini):
        return hueco <= SIN_POSICION_MAX_S
    t = max(b.f_ini_v - a.f_fin_v, 1) / fps
    return float(np.hypot(b.x_ini - a.x_fin, b.y_ini - a.y_fin)) <= VEL_MAX_MS * t + MARGEN_M


def unir_en_pipeline(todos: pd.DataFrame, embs_reid: np.ndarray, modelo: str):
    """Para main.py: une con las reglas de D28 partiendo SIEMPRE de los números del tracker.

    Devuelve (todos, uniones) o (todos sin tocar, None) si no hay reglas para ese modelo.
    Repetir la fase no une dos veces: si ya hay track_original, se vuelve a él antes.
    """
    t = todos.copy()
    if "track_original" in t.columns:
        t["track_id"] = t.pop("track_original")
    if modelo not in UNION:
        return t, None
    fps = float(t.frame.max() / t.t_s.max()) if "t_s" in t.columns and t.t_s.max() > 0 else 25.0
    return unir_trozos(t, embs_reid, fps=fps, **UNION[modelo])


def unir_trozos(todos: pd.DataFrame, embs: np.ndarray, tau: float, max_hueco_s: float | None = 10.0,
                fps: float = 25.0, min_huellas: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Devuelve (todos con track_id unido y track_original, tabla de uniones hechas)."""
    tr = resumen_trozos(todos, embs)
    tr = tr[tr.n_huellas >= min_huellas].sort_values("ini").reset_index(drop=True)
    H = np.stack(tr.huella.to_numpy()) if len(tr) else np.zeros((0, 1))
    # candidatos: (distancia, i anterior, j posterior)
    cand = []
    filas = list(tr.itertuples())
    for i, a in enumerate(filas):
        for j in range(i + 1, len(filas)):
            b = filas[j]
            if b.ini <= a.fin:
                continue
            if max_hueco_s is not None and (b.ini - a.fin) / fps > max_hueco_s:
                continue
            d = float(np.linalg.norm(H[i] - H[j]))
            if d <= tau and _posible(a, b, fps, max_hueco_s):
                cand.append((d, i, j))
    cand.sort()
    siguiente, anterior = {}, {}
    cadena = list(range(len(tr)))                       # cadena de cada trozo (unión de conjuntos)
    suma = {k: H[k] * tr.n_huellas[k] for k in range(len(tr))}
    peso = {k: float(tr.n_huellas[k]) for k in range(len(tr))}
    miembros = {k: [k] for k in range(len(tr))}

    def raiz(k):
        while cadena[k] != k:
            cadena[k] = cadena[cadena[k]]
            k = cadena[k]
        return k

    uniones = []
    for d, i, j in cand:
        if i in siguiente or j in anterior:
            continue
        ri, rj = raiz(i), raiz(j)
        if ri == rj:
            continue
        # las dos cadenas enteras no pueden estar en la imagen a la vez
        ii = [(tr.ini[k], tr.fin[k]) for k in miembros[ri]]
        jj = [(tr.ini[k], tr.fin[k]) for k in miembros[rj]]
        if any(a0 <= b1 and b0 <= a1 for a0, a1 in ii for b0, b1 in jj):
            continue
        mi, mj = suma[ri] / peso[ri], suma[rj] / peso[rj]
        d_cad = float(np.linalg.norm(mi / max(np.linalg.norm(mi), 1e-9) - mj / max(np.linalg.norm(mj), 1e-9)))
        if d_cad > tau:
            continue
        siguiente[i], anterior[j] = j, i
        cadena[rj] = ri
        suma[ri] = suma[ri] + suma.pop(rj); peso[ri] += peso.pop(rj)
        miembros[ri] += miembros.pop(rj)
        uniones.append(dict(de=int(tr.track_id[i]), a=int(tr.track_id[j]), distancia=round(d, 4),
                            distancia_cadenas=round(d_cad, 4), hueco_s=round((tr.ini[j] - tr.fin[i]) / fps, 2)))
    nuevo = {int(tr.track_id[k]): int(tr.track_id[raiz(k)]) for k in range(len(tr))}
    out = todos.copy()
    out["track_original"] = out.track_id
    out["track_id"] = out.track_id.map(lambda t: nuevo.get(int(t), int(t)))
    return out, pd.DataFrame(uniones, columns=["de", "a", "distancia", "distancia_cadenas", "hueco_s"])
