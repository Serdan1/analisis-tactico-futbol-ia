"""Lectura de dorsales (mejora A).

Para qué: dos compañeros con la misma camiseta no se distinguen por apariencia,
y en modo prudente el seguidor da por perdido al jugador si desaparece más de
0,5 s. El dorsal es la única señal fiable para volver a encontrarlo después de
perderlo o de un corte de cámara. También lo pide la métrica oficial GS-HOTA.

Cómo:
1. Un clasificador (ResNet-18) mira la zona del dorsal (torso) de cada caja y da
   dos probabilidades: la cifra de las decenas (0-9 o "ninguna") y la de las
   unidades (0-9). Así comparte lo aprendido entre números (el 7 del 17 y el del
   27) y puede leer números que casi no salen en el entrenamiento.
   P(dorsal = 23) = P(decenas = 2) · P(unidades = 3);  P(7) = P(ninguna) · P(7).
2. En la mayoría de fotogramas el número no se ve (jugador de frente, lejos o
   tapado). Por eso no se decide por un fotograma: cada track vota con los
   fotogramas en que el clasificador está seguro ("legibles") y solo se acepta
   un dorsal si gana con claridad.

Se entrena con las etiquetas de SoccerNet GSR (tools/recortes_dorsales.py y
tools/entrenar_dorsales.py). SoccerNet pone el dorsal al track entero, también
en los fotogramas en que no se ve: son etiquetas con ruido, y por eso importa
el umbral de "legible" y el voto.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ANCHO_REC, ALTO_REC = 64, 96          # tamaño del recorte que ve la red (ancho x alto)
NINGUNA = 10                          # clase "sin cifra de decenas" (dorsal de una cifra)
MEDIA = np.array([0.485, 0.456, 0.406], np.float32)   # ImageNet
DESV = np.array([0.229, 0.224, 0.225], np.float32)
MODELO_DORSALES = "models/dorsales.pt"


# ----------------------------------------------------------------------------- recorte
def zona_dorsal(frame_bgr: np.ndarray, x1, y1, x2, y2) -> np.ndarray | None:
    """Recorte BGR del torso (donde va el número), ya a 64 x 96. None si la caja no sirve.

    Mismo recorte para entrenar y para leer: del 5 % al 65 % de la altura de la caja
    y un 10 % de margen a los lados.
    """
    h, w = frame_bgr.shape[:2]
    bw, bh = x2 - x1, y2 - y1
    if bw < 4 or bh < 8:
        return None
    xa, xb = int(max(0, x1 - 0.1 * bw)), int(min(w, x2 + 0.1 * bw))
    ya, yb = int(max(0, y1 + 0.05 * bh)), int(min(h, y1 + 0.65 * bh))
    if xb - xa < 4 or yb - ya < 4:
        return None
    return cv2.resize(frame_bgr[ya:yb, xa:xb], (ANCHO_REC, ALTO_REC), interpolation=cv2.INTER_AREA)


def a_tensor(recortes_bgr: list[np.ndarray]) -> np.ndarray:
    """Lista de recortes BGR 64x96 -> array (N, 3, 96, 64) normalizado como ImageNet."""
    x = np.stack([cv2.cvtColor(r, cv2.COLOR_BGR2RGB) for r in recortes_bgr]).astype(np.float32) / 255.0
    return ((x - MEDIA) / DESV).transpose(0, 3, 1, 2).copy()


# ----------------------------------------------------------------------------- números
def codificar(dorsal: int) -> tuple[int, int]:
    """23 -> (2, 3);  7 -> (NINGUNA, 7)."""
    dorsal = int(dorsal)
    if not 0 <= dorsal <= 99:
        raise ValueError(f"dorsal fuera de rango: {dorsal}")
    return (dorsal // 10, dorsal % 10) if dorsal >= 10 else (NINGUNA, dorsal)


def probs_numero(p_dec: np.ndarray, p_uni: np.ndarray) -> np.ndarray:
    """(N, 11) y (N, 10) -> (N, 100): probabilidad de cada dorsal 0-99.

    Los dorsales "0X" (decenas = 0) no existen: su probabilidad se reparte al
    renormalizar. El 0 tampoco se usa en fútbol profesional, pero se deja.
    """
    p_dec, p_uni = np.atleast_2d(p_dec), np.atleast_2d(p_uni)
    p = np.zeros((len(p_dec), 100), np.float64)
    p[:, :10] = p_dec[:, [NINGUNA]] * p_uni                      # 0-9
    p[:, 10:] = (p_dec[:, 1:10, None] * p_uni[:, None, :]).reshape(len(p_dec), 90)   # 10-99
    return p / np.clip(p.sum(1, keepdims=True), 1e-12, None)


def votar(probs: np.ndarray, umbral: float = 0.6, min_legibles: int = 3,
          min_cuota: float = 0.6) -> tuple[int | None, float, int]:
    """Dorsal de un track a partir de las probabilidades de sus fotogramas (N, 100).

    Solo votan los fotogramas "legibles" (probabilidad máxima >= umbral). Gana el
    dorsal con más probabilidad acumulada si tiene al menos min_cuota del total.
    Devuelve (dorsal o None, cuota del ganador, nº de fotogramas legibles).
    """
    probs = np.atleast_2d(probs)
    if probs.size == 0:
        return None, 0.0, 0
    legibles = probs.max(1) >= umbral
    n = int(legibles.sum())
    if n < min_legibles:
        return None, 0.0, n
    suma = probs[legibles].sum(0)
    ganador = int(suma.argmax())
    cuota = float(suma[ganador] / suma.sum())
    return (ganador if cuota >= min_cuota else None), round(cuota, 3), n


# ----------------------------------------------------------------------------- red
def crear_red(preentrenada: bool = True):
    """ResNet-18 con dos cabezas: decenas (11 clases) y unidades (10 clases)."""
    import torch.nn as nn
    import torchvision

    pesos = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if preentrenada else None
    base = torchvision.models.resnet18(weights=pesos)
    n = base.fc.in_features
    base.fc = nn.Identity()

    class RedDorsales(nn.Module):
        def __init__(self):
            super().__init__()
            self.base = base
            self.decenas = nn.Linear(n, 11)
            self.unidades = nn.Linear(n, 10)

        def forward(self, x):
            f = self.base(x)
            return self.decenas(f), self.unidades(f)

    return RedDorsales()


class LectorDorsales:
    """Carga models/dorsales.pt y devuelve, para una lista de recortes, P(dorsal) (N, 100)."""

    def __init__(self, ruta: str | Path = MODELO_DORSALES, device: str | None = None):
        import torch
        ruta = Path(ruta)
        if not ruta.exists():
            raise FileNotFoundError(f"No está {ruta}: entrénalo con tools/entrenar_dorsales.py")
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.red = crear_red(preentrenada=False)
        estado = torch.load(ruta, map_location="cpu", weights_only=True)
        self.red.load_state_dict(estado)
        self.red.eval().to(self.device)

    def __call__(self, recortes_bgr: list[np.ndarray], lote: int = 256) -> np.ndarray:
        if not recortes_bgr:
            return np.zeros((0, 100))
        salida = []
        with self.torch.no_grad():
            for i in range(0, len(recortes_bgr), lote):
                x = self.torch.from_numpy(a_tensor(recortes_bgr[i:i + lote])).to(self.device)
                d, u = self.red(x)
                salida.append(probs_numero(d.softmax(1).cpu().numpy(), u.softmax(1).cpu().numpy()))
        return np.concatenate(salida)


# ----------------------------------------------------------------------------- vídeo
def fotogramas(origen, frames: list[int]):
    """Genera (frame, imagen BGR) para los frames pedidos (ordenados), de un vídeo o de una carpeta de jpg.

    La carpeta es la de SoccerNet (img1/000001.jpg = frame 0).
    """
    origen = Path(origen)
    if origen.is_dir():
        for f in frames:
            im = cv2.imread(str(origen / f"{f + 1:06d}.jpg"))
            if im is not None:
                yield f, im
        return
    cap = cv2.VideoCapture(str(origen))
    if not frames:
        return
    cap.set(cv2.CAP_PROP_POS_FRAMES, frames[0])
    actual = frames[0]
    for f in frames:
        while actual < f:
            cap.grab(); actual += 1
        ok, im = cap.read(); actual += 1
        if not ok:
            break
        yield f, im
    cap.release()


def dorsales_por_track(origen, todos: pd.DataFrame, lector: LectorDorsales, cada: int = 2,
                       min_alto_px: int = 40, clases=("jugador", "portero"), progreso: bool = True,
                       **kw_voto) -> pd.DataFrame:
    """Lee el dorsal de cada track de posiciones_todos.csv.

    Mira 1 de cada `cada` fotogramas y solo cajas de al menos `min_alto_px` de alto
    (en las más pequeñas el número ocupa unos pocos píxeles). Devuelve una fila por
    track: track_id, dorsal (o vacío), cuota, legibles, mirados.
    """
    t = todos.reset_index(drop=True)
    if "clase" in t.columns:
        t = t[t.clase.isin(clases)]
    t = t[(t.y2 - t.y1 >= min_alto_px) & (t.frame % cada == 0)]
    por_frame = t.groupby("frame").indices
    filas_t = t.reset_index(drop=True)
    probs = np.zeros((len(filas_t), 100))
    hay = np.zeros(len(filas_t), bool)
    for k, (f, im) in enumerate(fotogramas(origen, sorted(por_frame))):
        idx = por_frame[f]
        recs, ok = [], []
        for i in idx:
            r = zona_dorsal(im, *filas_t.loc[i, ["x1", "y1", "x2", "y2"]].to_numpy(int))
            if r is not None:
                recs.append(r); ok.append(i)
        if recs:
            probs[ok] = lector(recs); hay[ok] = True
        if progreso and k % 200 == 0:
            print(f"  dorsales: fotograma {k}/{len(por_frame)}", flush=True)
    filas = []
    for tid, ix in filas_t[hay].groupby("track_id").indices.items():
        ix = filas_t[hay].index[ix]
        d, cuota, n = votar(probs[ix], **kw_voto)
        filas.append((int(tid), d, cuota, n, len(ix)))
    out = pd.DataFrame(filas, columns=["track_id", "dorsal", "cuota", "legibles", "mirados"])
    out["dorsal"] = out["dorsal"].astype("Int64")
    return out
