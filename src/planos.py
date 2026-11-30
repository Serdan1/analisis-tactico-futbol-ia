"""Cortes de cámara y planos no tácticos, para vídeos largos de televisión (mejora B).

Un partido por televisión no es un plano continuo de la cámara principal: hay
cortes a primeros planos, al banquillo, al público y repeticiones. Sin tratarlos:
- el tracker puede "arrastrar" un número de un plano a otro (mezcla personas);
- la homografía del plano anterior se reutiliza en el nuevo (posiciones falsas);
- en un primer plano o una repetición las posiciones no son del momento actual.

1. DetectorCortes: compara el histograma de color de cada fotograma con el del
   anterior (distancia de Bhattacharyya). Un salto grande = corte de cámara.
   Al detectarlo se reinician el tracker y la homografía (números nuevos).
2. clasificar_planos: cada plano (tramo entre cortes) es "táctico" si se parece a
   la cámara principal: homografía válida la mayor parte del tiempo y jugadores
   pequeños (plano abierto). Las posiciones de los planos no tácticos no se usan.

Límite conocido: las repeticiones con la misma cámara principal (a cámara lenta)
y los fundidos suaves no se detectan.
"""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd


class DetectorCortes:
    def __init__(self, umbral: float = 0.35, tam=(160, 90)):
        # En plano continuo la distancia no pasa de 0,13 (2e57b9_0, 08fd33_0); un corte da ~0,8
        self.umbral, self.tam, self.anterior = umbral, tam, None

    def histograma(self, frame_bgr: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(cv2.resize(frame_bgr, self.tam, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
        h = cv2.calcHist([hsv], [0, 1, 2], None, [16, 8, 4], [0, 180, 0, 256, 0, 256])
        return cv2.normalize(h, h).flatten()

    def __call__(self, frame_bgr: np.ndarray) -> tuple[bool, float]:
        """¿Hay un corte entre el fotograma anterior y este? Devuelve (corte, distancia)."""
        h = self.histograma(frame_bgr)
        d = 0.0 if self.anterior is None else float(cv2.compareHist(self.anterior, h, cv2.HISTCMP_BHATTACHARYYA))
        self.anterior = h
        return d > self.umbral, round(d, 3)


def clasificar_planos(diag: pd.DataFrame, todos: pd.DataFrame, alto_frame: int, fps: float = 25.0,
                      min_valida: float = 0.5, max_alto_rel: float = 0.25, min_dur_s: float = 1.0) -> pd.DataFrame:
    """Una fila por plano: inicio, fin, duración, % homografía válida, alto mediano de los jugadores, táctico.

    diag necesita las columnas frame, valida y plano (de procesar_video).
    """
    altos = (todos.assign(alto=todos.y2 - todos.y1)[todos.clase == "jugador"]
             .groupby("frame").alto.median()) if len(todos) else pd.Series(dtype=float)
    d = diag.assign(alto=diag.frame.map(altos))
    filas = []
    for p, g in d.groupby("plano"):
        dur = len(g) / fps
        valida = g.valida.mean()
        alto_rel = g.alto.median() / alto_frame if g.alto.notna().any() else np.nan
        tactico = bool(valida >= min_valida and dur >= min_dur_s and np.isfinite(alto_rel)
                       and alto_rel <= max_alto_rel)
        filas.append(dict(plano=int(p), inicio=int(g.frame.min()), fin=int(g.frame.max()), dur_s=round(dur, 1),
                          homografia_valida_pct=round(100 * valida, 1),
                          alto_jugador_rel=round(float(alto_rel), 3) if np.isfinite(alto_rel) else np.nan,
                          tactico=tactico))
    return pd.DataFrame(filas)


def quitar_planos_no_tacticos(todos: pd.DataFrame, diag: pd.DataFrame, planos: pd.DataFrame):
    """Marca como no válidas las posiciones de los planos no tácticos (y añade 'tactico' a diag)."""
    tactico = dict(zip(planos.plano, planos.tactico))
    diag = diag.assign(tactico=diag.plano.map(tactico).fillna(False).astype(int))
    malos = set(diag.frame[diag.tactico == 0])
    todos = todos.copy()
    fuera = todos.frame.isin(malos)
    todos.loc[fuera, ["x_m", "y_m"]] = np.nan
    todos.loc[fuera, "valido"] = 0
    return todos, diag
