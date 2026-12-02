"""Unir los trozos de un mismo jugador (punto 3)."""
import numpy as np
import pandas as pd

from src.unir_trozos import unir_trozos


def _escena():
    """Dos jugadores con huellas distintas; cada uno partido en dos trozos por un hueco de 2 s.

    Jugador A: trozo 1 (fotogramas 0-99, x de 10 a 20 m) y trozo 3 (150-249, sigue desde 25 m).
    Jugador B: trozo 2 (0-99, en x = 60 m) y trozo 4 (150-249, en x = 61 m).
    """
    rng = np.random.default_rng(0)
    hA, hB = rng.normal(size=16), rng.normal(size=16)
    filas, embs = [], []
    for tid, (f0, x0, vx, h) in {1: (0, 10, 0.1, hA), 3: (150, 25, 0.1, hA),
                                 2: (0, 60, 0.0, hB), 4: (150, 61, 0.0, hB)}.items():
        for k in range(100):
            filas.append(dict(frame=f0 + k, track_id=tid, clase="jugador", x_m=x0 + vx * k, y_m=30.0, valido=1))
            e = h + 0.05 * rng.normal(size=16)
            embs.append(e / np.linalg.norm(e))
    return pd.DataFrame(filas), np.array(embs, np.float32)


def test_une_cada_trozo_con_el_suyo():
    todos, embs = _escena()
    out, uniones = unir_trozos(todos, embs, tau=0.5, max_hueco_s=5)
    assert len(uniones) == 2
    ids = out.groupby("track_original").track_id.first()
    assert ids[1] == ids[3] and ids[2] == ids[4] and ids[1] != ids[2]


def test_no_une_si_no_le_da_tiempo_a_llegar():
    todos, embs = _escena()
    lejos = todos.track_id == 3
    todos.loc[lejos, "x_m"] += 60                      # 60 m más allá en 2 s: imposible
    out, _ = unir_trozos(todos, embs, tau=0.5, max_hueco_s=5)
    ids = out.groupby("track_original").track_id.first()
    assert ids[1] != ids[3]


def test_no_une_si_estan_a_la_vez_ni_si_el_hueco_es_largo():
    todos, embs = _escena()
    out, _ = unir_trozos(todos, embs, tau=0.5, max_hueco_s=1)       # hueco de 2 s > 1 s
    assert out.track_id.nunique() == 4
    out, _ = unir_trozos(todos, embs, tau=0.5, max_hueco_s=5)
    ids = out.groupby("track_original").track_id.first()
    assert ids[1] != ids[2]                            # 1 y 2 están a la vez: nunca se unen


def test_no_une_huellas_distintas():
    todos, embs = _escena()
    otro = np.random.default_rng(1).normal(size=16)
    embs[(todos.track_id == 3).to_numpy()] = otro / np.linalg.norm(otro)   # el trozo 3 parece otra persona
    out, _ = unir_trozos(todos, embs, tau=0.5, max_hueco_s=5)
    ids = out.groupby("track_original").track_id.first()
    assert ids[1] != ids[3] and ids[2] == ids[4]


def test_en_el_sistema_no_une_dos_veces_y_respeta_el_modelo():
    from src.unir_trozos import unir_en_pipeline
    todos, embs = _escena()
    todos["t_s"] = todos.frame / 25
    una, u1 = unir_en_pipeline(todos, embs, "osnet_sportsmot")
    dos, u2 = unir_en_pipeline(una, embs, "osnet_sportsmot")      # repetir la fase
    assert len(u1) == len(u2) and (una.track_id == dos.track_id).all()
    assert (dos.track_original == todos.track_id).all()
    nada, u = unir_en_pipeline(una, embs, "resnet18")
    assert u is None and (nada.track_id == todos.track_id).all()
