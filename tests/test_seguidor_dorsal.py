"""El dorsal permite recuperar al jugador tras perderlo mucho tiempo, y nunca aceptar otro dorsal."""
import numpy as np
import pandas as pd

from src.fase1_tracking import seguir_jugador


def _escena():
    """Track 1 (el jugador, dorsal 10) se ve en los fotogramas 0-49 y desaparece.
    En el 200 aparecen el track 2 (él otra vez, dorsal 10) y el track 3 (un compañero,
    dorsal 5) cuya huella se parece MÁS a la galería que la suya (misma camiseta)."""
    rng = np.random.default_rng(0)
    base = rng.normal(size=8); base /= np.linalg.norm(base)
    filas, embs = [], []
    def poner(f, tid, x, e):
        filas.append(dict(frame=f, t_s=f / 25, track_id=tid, clase="jugador", x_m=x, y_m=30.0, valido=1))
        embs.append(e)
    for f in range(0, 50):
        poner(f, 1, 50 + 0.1 * f, base + 0.01 * rng.normal(size=8))
    for f in range(50, 200):            # fotogramas sin él (sigue habiendo otros en la imagen)
        poner(f, 9, 20.0, -base)
    for f in range(200, 300):
        poner(f, 2, 60.0, base + 0.25 * rng.normal(size=8))   # él, con otra postura
        poner(f, 3, 62.0, base + 0.02 * rng.normal(size=8))   # compañero casi idéntico
    e = np.array(embs, np.float32)
    return pd.DataFrame(filas), e / np.linalg.norm(e, axis=1, keepdims=True)


def test_sin_dorsal_el_prudente_no_lo_recupera():
    todos, embs = _escena()
    seg = seguir_jugador(todos, embs, 1, tau=0.8)
    assert seg[seg.frame >= 200].valido.sum() == 0


def test_sin_dorsal_el_normal_coge_al_companero():
    todos, embs = _escena()
    seg = seguir_jugador(todos, embs, 1, tau=0.8, max_hueco_s=None, margen_cambio=0.0)
    assert (seg[(seg.frame >= 200) & (seg.valido == 1)].track_id == 3).all()


def test_con_dorsal_recupera_al_bueno_y_nunca_al_companero():
    todos, embs = _escena()
    seg = seguir_jugador(todos, embs, 1, tau=0.8, dorsales={1: 10, 2: 10, 3: 5, 9: 99})
    tras = seg[seg.frame >= 200]
    assert (tras.valido == 1).all() and (tras.track_id == 2).all()
    assert tras.por_dorsal.iloc[0] == 1
    assert 3 not in set(seg.track_id)


def test_confiar_tracker_no_suelta_su_numero_sin_conflicto():
    """El track 2 es él, pero su huella está lejos de la galería: sin confiar_tracker se pierden fotogramas."""
    todos, embs = _escena()
    solo = todos[todos.track_id.isin([1, 2])]          # sin el compañero: nadie cerca
    embs = embs[solo.index]
    solo = solo.reset_index(drop=True)
    seg = seguir_jugador(solo, embs, 2, tau=0.5, frame_inicio=200)
    seg_c = seguir_jugador(solo, embs, 2, tau=0.5, frame_inicio=200, confiar_tracker=True)
    assert seg_c.valido.sum() == 100 and seg.valido.sum() < 100
