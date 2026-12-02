"""Trackers intercambiables y repetir el seguimiento sin volver a pasar YOLO (tarea #16).

El tracker pone un número a cada persona y lo mantiene entre fotogramas. Con ByteTrack, en los
4 partidos de decidir cada jugador cambia de número ~8 veces en 30 s (sale del plano, queda
tapado, la cámara gira). La librería `trackers` trae otros:

- bytetrack     el actual (activación 0,25, 3 fotogramas para confirmar, ~1,2 s de memoria)
- bytetrack_90  el mismo, recordando a los perdidos 90 fotogramas (~3,6 s) en vez de 30
- ocsort        OC-SORT: corrige la predicción de movimiento tras una oclusión
- botsort       BoT-SORT: compensa el movimiento de la cámara (necesita los fotogramas)
- cbiou         C-BIoU: cajas "ampliadas" para movimientos rápidos, pensado para deportes
- mcbyte        McByte: ByteTrack con compensación de cámara (necesita los fotogramas)

Para que la comparación sea justa todos usan las mismas detecciones (las de YOLO, guardadas
en detecciones.npz por procesar_video) y, donde se puede, el mismo umbral de activación (0,25)
y los mismos 3 fotogramas para confirmar un track: así lo que cambia es el algoritmo.
"""
from __future__ import annotations


import numpy as np
import pandas as pd
import supervision as sv

TRACKER_POR_DEFECTO = "mcbyte"      # elegido en E20 (D26) con 4 partidos y el criterio fijado antes
TRACKERS = ("bytetrack", "bytetrack_90", "ocsort", "botsort", "cbiou", "mcbyte")
NECESITAN_FOTOGRAMAS = {"botsort", "mcbyte"}
CLASES = {1: "portero", 2: "jugador", 3: "arbitro"}


def crear_tracker(nombre: str, fps: float):
    import trackers as T
    comunes = dict(frame_rate=fps, minimum_consecutive_frames=3)
    if nombre == "bytetrack":
        return T.ByteTrackTracker(track_activation_threshold=0.25, **comunes)
    if nombre == "bytetrack_90":
        return T.ByteTrackTracker(track_activation_threshold=0.25, lost_track_buffer=90, **comunes)
    if nombre == "ocsort":
        return T.OCSORTTracker(**comunes)
    if nombre == "botsort":
        return T.BoTSORTTracker(track_activation_threshold=0.25, enable_cmc=True, **comunes)
    if nombre == "cbiou":
        return T.CBIoUTracker(track_activation_threshold=0.25, **comunes)
    if nombre == "mcbyte":
        return T.McByteTracker(track_activation_threshold=0.25, enable_cmc=True, **comunes)
    raise ValueError(f"Tracker desconocido '{nombre}'. Opciones: {', '.join(TRACKERS)}")


# ----------------------------------------------------------------------------- caché
class CacheDetecciones:
    """Lo que hace falta para repetir el seguimiento: detecciones de YOLO y homografía por fotograma."""

    def __init__(self):
        self.det, self.H = [], {}

    def anadir(self, n_frame: int, det: sv.Detections, H: np.ndarray | None, plano: int):
        for k in range(len(det)):
            self.det.append((n_frame, *det.xyxy[k], float(det.confidence[k]), int(det.class_id[k]), plano))
        if H is not None:
            self.H[n_frame] = np.asarray(H, np.float64)

    def guardar(self, ruta, fps: float, largo_m: float, ancho_m: float):
        d = np.array(self.det, np.float64).reshape(-1, 8)
        frames_h = np.array(sorted(self.H), np.int64)
        np.savez_compressed(ruta, det=d, frames_h=frames_h,
                            H=np.stack([self.H[f] for f in frames_h]) if len(frames_h) else np.zeros((0, 3, 3)),
                            fps=fps, campo=np.array([largo_m, ancho_m]))


def cargar_cache(ruta) -> dict:
    z = np.load(ruta)
    d = pd.DataFrame(z["det"], columns=["frame", "x1", "y1", "x2", "y2", "conf", "cls", "plano"])
    d[["frame", "cls", "plano"]] = d[["frame", "cls", "plano"]].astype(int)
    return dict(det=d.reset_index(drop=True), H=dict(zip(z["frames_h"].tolist(), z["H"])),
                fps=float(z["fps"]), campo=tuple(z["campo"].tolist()))


# ----------------------------------------------------------------------------- repetir
def rehacer_seguimiento(cache: dict, nombre: str, video=None) -> pd.DataFrame:
    """posiciones_todos.csv con otro tracker, a partir de las detecciones guardadas.

    Devuelve las mismas columnas que procesar_video más `i_det`: la fila de la caché de la que sale
    cada caja (para reutilizar huellas calculadas una vez para todas las detecciones).
    """
    from .fase2_homografia import dentro_del_campo, pies_de_cajas, pixel_a_metros
    det, fps = cache["det"], cache["fps"]
    largo, ancho = cache["campo"]
    tracker = crear_tracker(nombre, fps)
    por_frame = det.groupby("frame").indices
    ultimo = int(det.frame.max()) if len(det) else -1
    fotos = None
    if nombre in NECESITAN_FOTOGRAMAS:
        if video is None:
            raise ValueError(f"{nombre} compensa el movimiento de cámara: necesita el vídeo")
        from .dorsales import fotogramas
        fotos = fotogramas(video, list(range(ultimo + 1)))
    filas, plano_ant, desfase, max_id = [], 0, 0, -1
    siguiente = next(fotos, None) if fotos is not None else None
    for f in range(ultimo + 1):
        imagen = None
        if fotos is not None:                         # una imagen que falte no descuadra las demás
            while siguiente is not None and siguiente[0] < f:
                siguiente = next(fotos, None)
            if siguiente is not None and siguiente[0] == f:
                imagen = siguiente[1]
        ix = por_frame.get(f, np.array([], int))
        sub = det.loc[ix]
        plano = int(sub.plano.iloc[0]) if len(sub) else plano_ant
        if plano != plano_ant:                       # corte de cámara: números nuevos
            tracker.reset(); desfase = max_id + 1; plano_ant = plano
        d = sv.Detections(xyxy=sub[["x1", "y1", "x2", "y2"]].to_numpy(np.float32).reshape(-1, 4),
                          confidence=sub.conf.to_numpy(np.float32), class_id=sub.cls.to_numpy(int),
                          data={"i_det": np.asarray(ix, int)})
        if nombre in NECESITAN_FOTOGRAMAS:
            salida = tracker.update(d, imagen)        # sin imagen, ese fotograma va sin compensar la cámara
        else:
            salida = tracker.update(d)
        salida = salida[salida.tracker_id != -1]
        if not len(salida):
            continue
        i_det = (salida.data["i_det"] if "i_det" in salida.data
                 else _emparejar_cajas(salida.xyxy, d.xyxy, np.asarray(ix, int)))
        ids = salida.tracker_id + desfase
        max_id = max(max_id, int(ids.max()))
        H = cache["H"].get(f)
        xy = np.full((len(salida), 2), np.nan)
        ok = np.zeros(len(salida), bool)
        if H is not None:
            xy = pixel_a_metros(pies_de_cajas(salida.xyxy), H, ancho)
            ok = dentro_del_campo(xy, largo_m=largo, ancho_m=ancho)
        for k in range(len(salida)):
            x1, y1, x2, y2 = (int(round(float(c))) for c in salida.xyxy[k])
            filas.append(dict(frame=f, t_s=round(f / fps, 3), track_id=int(ids[k]),
                              clase=CLASES.get(int(salida.class_id[k]), "?"), x1=x1, y1=y1, x2=x2, y2=y2,
                              x_m=round(float(xy[k, 0]), 2) if ok[k] else np.nan,
                              y_m=round(float(xy[k, 1]), 2) if ok[k] else np.nan,
                              valido=int(ok[k]), i_det=int(i_det[k])))
    return pd.DataFrame(filas)


def _emparejar_cajas(salida_xyxy, entrada_xyxy, indices) -> np.ndarray:
    """Para trackers que devuelven cajas nuevas: la detección de entrada con más IoU (-1 si ninguna > 0,5)."""
    from .evaluacion_soccernet import iou_matriz
    if len(entrada_xyxy) == 0:
        return np.full(len(salida_xyxy), -1)
    iou = iou_matriz(np.asarray(salida_xyxy), np.asarray(entrada_xyxy))
    mejor = iou.argmax(1)
    return np.where(iou.max(1) > 0.5, indices[mejor], -1)
