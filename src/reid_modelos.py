"""Extractores de huellas de apariencia intercambiables (re-identificación).

Hasta ahora la huella era una ResNet-18 de ImageNet + el color del torso: una red
que nunca ha aprendido a distinguir personas. Por sugerencia del profesor
comparamos con modelos hechos para re-identificar:

- resnet18          ResNet-18 de ImageNet (lo que teníamos). Clasifica objetos, no personas.
- osnet_msmt17      OSNet x1.0 (Zhou et al., ICCV 2019) entrenada para re-identificar
                    peatones en MSMT17 (cámaras de vigilancia).
- osnet_sportsmot   OSNet x1.0 ajustada con SportsMOT (baloncesto, voleibol, fútbol).
- osnet_soccernet   OSNet x1.0 ajustada con recortes de jugadores de SoccerNet.
- dinov2            DINOv2 ViT-S/14 (Meta, 2023): modelo fundacional general, entrenado
                    sin etiquetas con 142 M de imágenes. No es de re-identificación: sirve
                    para ver si un modelo fundacional genérico basta.

Los OSNet vienen de la librería `reid` de Roboflow (pip install reid==0.1.0); DINOv2,
de `timm`. Todos devuelven vectores de norma 1, y calcular_embeddings les puede
añadir el color del torso como antes.
"""
from __future__ import annotations

import numpy as np

MODELOS_REID = {
    "resnet18": "ResNet-18 ImageNet",
    "osnet_msmt17": "osnet_x1_0_msmt17_combineall",
    "osnet_sportsmot": "osnet_x1_0_sportsmot",
    "osnet_soccernet": "osnet_x1_0_soccernet",
    "dinov2": "vit_small_patch14_dinov2.lvd142m",
}


# ¿Se añade el color del torso a la huella para re-identificar? Decidido con la prueba 1 de
# tools/comparar_reid.py (SNGS-116 a 125, rank-1 entre compañeros): a las OSNet de deportes el color
# les empeora (87,5 -> 84,0 % con SoccerNet; 75,5 -> 72,5 % con SportsMOT) porque es igual para todo
# el equipo; a ResNet (42 -> 49 %), OSNet de peatones (49 -> 54 %) y DINOv2 (49 -> 52 %) les ayuda.
COLOR_EN_REID = {"resnet18": True, "osnet_msmt17": True, "osnet_sportsmot": False,
                 "osnet_soccernet": False, "dinov2": True}


def variante(modelo: str) -> str:
    """Nombre de la variante que usa el sistema: 'osnet_soccernet' o 'resnet18+color'."""
    return f"{modelo}+color" if COLOR_EN_REID.get(modelo, True) else modelo


def huella_reid(embs: np.ndarray, modelo: str) -> np.ndarray:
    """Huellas [red | color] -> las que usa la re-identificación con ese modelo (sin color si no ayuda).

    Las de equipos siguen usando red + color: ahí el color es justo lo que importa.
    """
    return embs if COLOR_EN_REID.get(modelo, True) else quitar_color(embs)


def quitar_color(embs: np.ndarray) -> np.ndarray:
    """[red | color (128)] -> solo la red, otra vez con norma 1."""
    x = np.asarray(embs[:, :-128], np.float32)
    return (x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-9, None)).astype(embs.dtype)


# Umbral tau de cada modelo (distancia a la galería por encima de la cual "no es él").
# Depende del modelo: se calibra con tools/comparar_reid.py y se guarda en models/tau_reid.json.
TAU_RESNET = 0.80
RUTA_TAUS = "models/tau_reid.json"
# tau con que SIGUE el seguidor (ajustado con tools/ajustar_seguidor.py en los 4 partidos de decidir;
# no es el de la prueba 1, que calibra "reconocer entre compañeros").
TAU_CONOCIDOS = {"resnet18+color": TAU_RESNET,    # FAR/FRR en 2e57b9_0 (notebook 09)
                 "osnet_sportsmot": 0.562,        # 0,9 x 0,625, con McByte (D27); con ByteTrack era 0,719
                 "osnet_soccernet": 0.621}        # 1,15 x 0,540

# Reglas del seguidor para cada modelo, elegidas con el seguidor entero en los 4 partidos de decidir
# (tools/ajustar_seguidor.py, 68 clips). Criterio fijado ANTES de ver los resultados: el que más tiempo
# sigue bien al jugador con menos de un 5 % de posiciones de otro jugador; a igualdad, OSNet deportes.
# - resnet18: prudente (E10). Su huella no separa compañeros: mejor no recuperar tras 0,5 s.
# - osnet_sportsmot (elegido), con el tracker McByte (D27): tau 0,562, recupera hasta 2 s perdido, confía en el
#   tracker -> 46,3 % bien, 4,8 % de otro (McByte solo: 44,5 % / 6,0 %).
#   Con ByteTrack (D25) eran tau 0,719 y 0,5 s -> 39,7 % / 4,4 %. Si se usa --tracker bytetrack, esas eran sus reglas.
# - osnet_soccernet: lo mismo con tau 0,621 -> 39,4 % / 4,6 % (empate; no sabemos con qué partidos se entrenó).
# Con el partido 7 solo había salido "sin límite de tiempo perdido"; con 4 partidos daba un 9-10 % de otro.
SEGUIDOR = {"resnet18": dict(max_hueco_s=0.5, confiar_tracker=False),
            "osnet_sportsmot": dict(max_hueco_s=2.0, confiar_tracker=True),
            "osnet_soccernet": dict(max_hueco_s=0.5, confiar_tracker=True)}
SEGUIDOR_POR_DEFECTO = dict(max_hueco_s=0.5, confiar_tracker=False)


def tau_de(modelo: str) -> float | None:
    """tau calibrado para la variante que usa el sistema (models/tau_reid.json).

    Si no está calibrado: 0.80 para resnet18 (el de siempre) y None para los demás.
    """
    import json
    from pathlib import Path
    clave = variante(modelo)
    if clave in TAU_CONOCIDOS:
        return TAU_CONOCIDOS[clave]
    if Path(RUTA_TAUS).exists():
        taus = json.loads(Path(RUTA_TAUS).read_text(encoding="utf-8"))
        if clave in taus:
            return float(taus[clave])
    return None


def reglas_seguidor(modelo: str, tau: float | None = None) -> dict:
    """tau y reglas de seguir_jugador para las huellas de `modelo` (ver SEGUIDOR)."""
    tau = tau if tau is not None else tau_de(modelo)
    if tau is None:
        raise ValueError(f"No hay tau para '{modelo}': calíbralo con tools/comparar_reid.py")
    # margen para cambiar de número en un cruce: 0,3 con tau 0,80 (ResNet), a la misma escala con otro modelo
    return dict(tau=tau, margen_cambio=0.3 * tau / TAU_RESNET, **SEGUIDOR.get(modelo, SEGUIDOR_POR_DEFECTO))


def _normalizar(e: np.ndarray) -> np.ndarray:
    e = np.asarray(e, np.float32)
    return e / np.clip(np.linalg.norm(e, axis=1, keepdims=True), 1e-9, None)


class _Resnet:
    def __init__(self, device, pesos=None):
        from .fase1_tracking import ExtractorApariencia
        self.red = ExtractorApariencia(device, pesos=pesos)
        self.dim = 512

    def de_cajas(self, frame_bgr, cajas):
        from .fase1_tracking import recortar
        return self.red([recortar(frame_bgr, *c) for c in cajas])


class _OSNet:
    """OSNet con los pesos de la librería `reid` de Roboflow."""

    def __init__(self, alias, device):
        import supervision as sv
        from reid import ReIDModel
        self.sv = sv
        self.red = ReIDModel.from_pretrained(alias, device=device)
        self.dim = 512

    def de_cajas(self, frame_bgr, cajas):
        det = self.sv.Detections(xyxy=np.asarray(cajas, np.float32).reshape(-1, 4))
        return _normalizar(self.red.extract_embeddings(det, frame_bgr))


class _DINOv2:
    """DINOv2 ViT-S/14 de timm, con entrada 224 x 112 (múltiplos de 14, como un recorte de persona)."""

    def __init__(self, nombre, device, alto=224, ancho=112):
        import timm
        import torch
        self.torch, self.device, self.tam = torch, device, (ancho, alto)
        self.red = timm.create_model(nombre, pretrained=True, num_classes=0,
                                     img_size=(alto, ancho)).eval().to(device)
        cfg = self.red.pretrained_cfg
        self.media = np.array(cfg.get("mean", (0.485, 0.456, 0.406)), np.float32)
        self.desv = np.array(cfg.get("std", (0.229, 0.224, 0.225)), np.float32)
        self.dim = self.red.num_features

    def de_cajas(self, frame_bgr, cajas):
        import cv2
        from .fase1_tracking import recortar
        x = np.stack([cv2.resize(recortar(frame_bgr, *c), self.tam) for c in cajas]).astype(np.float32) / 255
        x = ((x - self.media) / self.desv).transpose(0, 3, 1, 2)
        with self.torch.no_grad():
            e = self.red(self.torch.from_numpy(np.ascontiguousarray(x)).to(self.device))
        return _normalizar(e.cpu().numpy())


def crear_extractor(nombre: str = "resnet18", device: str = "cuda", pesos_resnet: str | None = None):
    """Devuelve un objeto con .de_cajas(frame_bgr, cajas_xyxy) -> (N, dim) y .dim."""
    if nombre not in MODELOS_REID:
        raise ValueError(f"Modelo de re-ID desconocido '{nombre}'. Opciones: {', '.join(MODELOS_REID)}")
    try:
        if nombre == "resnet18":
            ext = _Resnet(device, pesos_resnet)
        elif nombre == "dinov2":
            ext = _DINOv2(MODELOS_REID[nombre], device)
        else:
            ext = _OSNet(MODELOS_REID[nombre], device)
    except ImportError as e:
        paquete = "timm" if nombre == "dinov2" else "reid==0.1.0"
        raise ImportError(f"Para '{nombre}' hace falta: pip install {paquete}  ({e})") from e
    ext.nombre = nombre
    return ext
