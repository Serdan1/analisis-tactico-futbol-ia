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


# Umbral tau de cada modelo (distancia a la galería por encima de la cual "no es él").
# Depende del modelo: se calibra con tools/comparar_reid.py y se guarda en models/tau_reid.json.
TAU_RESNET = 0.80
RUTA_TAUS = "models/tau_reid.json"


def tau_de(modelo: str) -> float | None:
    """tau calibrado para un modelo (models/tau_reid.json), o 0.80 para resnet18. None si no hay."""
    import json
    from pathlib import Path
    if Path(RUTA_TAUS).exists():
        taus = json.loads(Path(RUTA_TAUS).read_text(encoding="utf-8"))
        if modelo in taus:
            return float(taus[modelo])
    return TAU_RESNET if modelo == "resnet18" else None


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
