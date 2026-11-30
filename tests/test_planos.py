"""Cortes de cámara y planos no tácticos (vídeos largos de televisión)."""
import numpy as np
import pandas as pd

from src.planos import DetectorCortes, clasificar_planos, quitar_planos_no_tacticos


def test_detector_de_cortes():
    verde = np.zeros((90, 160, 3), np.uint8); verde[:] = (40, 140, 40)
    publico = np.random.default_rng(0).integers(0, 255, (90, 160, 3), dtype=np.uint8)
    d = DetectorCortes()
    assert d(verde) == (False, 0.0)
    assert not d(verde)[0]
    assert d(publico)[0]


def test_planos_tacticos_y_quitar():
    # plano 0: cámara principal (jugadores de 60 px en 1080); plano 1: primer plano (400 px, sin homografía)
    diag = pd.DataFrame(dict(frame=range(100), valida=[1] * 60 + [0] * 40, plano=[0] * 60 + [1] * 40))
    todos = pd.DataFrame(dict(frame=list(range(100)), clase="jugador", y1=0,
                              y2=[60] * 60 + [400] * 40, x_m=50.0, y_m=30.0, valido=1))
    planos = clasificar_planos(diag, todos, alto_frame=1080)
    assert planos.tactico.tolist() == [True, False]
    t2, d2 = quitar_planos_no_tacticos(todos, diag, planos)
    assert t2.valido.sum() == 60 and t2.x_m.isna().sum() == 40
    assert d2.tactico.tolist() == [1] * 60 + [0] * 40
