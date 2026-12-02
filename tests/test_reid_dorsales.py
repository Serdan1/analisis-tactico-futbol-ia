"""Comparación de modelos de re-ID y lectura de dorsales: la lógica, sin redes (no hace falta GPU)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from comparar_reid import auc, pruebas_identificacion  # noqa: E402

from src.dorsales import NINGUNA, codificar, probs_numero, votar  # noqa: E402
from src.fase1_tracking import calcular_embeddings  # noqa: E402
from src.reid_modelos import crear_extractor, tau_de  # noqa: E402


def _escena(ruido_companero, n_frames=500, cada=5, seed=0):
    """6 jugadores (3 por equipo). Cada uno tiene una huella propia; los compañeros se parecen
    entre sí según `ruido_companero` (pequeño = indistinguibles, como con la ResNet)."""
    rng = np.random.default_rng(seed)
    equipo = {0: rng.normal(size=16), 1: rng.normal(size=16)}
    propia = {g: equipo[g % 2] + ruido_companero * rng.normal(size=16) for g in range(6)}
    filas, embs = [], []
    for f in range(0, n_frames, cada):
        for g in range(6):
            filas.append(dict(frame=f, gt_id=g, lado="left" if g % 2 == 0 else "right"))
            embs.append(propia[g] + 0.1 * rng.normal(size=16))
    e = np.array(embs, np.float32)
    return pd.DataFrame(filas), e / np.linalg.norm(e, axis=1, keepdims=True)


def test_identificacion_distingue_huellas_buenas_de_malas():
    v, e = _escena(ruido_companero=1.0)
    buena = pruebas_identificacion(v, e)
    v, e = _escena(ruido_companero=0.02)
    mala = pruebas_identificacion(v, e)
    assert len(buena) > 0 and buena.rank1_companeros.mean() > 0.95
    assert buena.rank1_todos.mean() > 0.95
    assert mala.rank1_companeros.mean() < 0.8          # compañeros casi iguales: se confunden
    assert (buena.n_companeros == 2).all()
    assert auc(buena.d_mismo, buena.d_companero) > auc(mala.d_mismo, mala.d_companero)


def test_auc():
    assert auc([0.1, 0.2], [0.8, 0.9]) == 1.0
    assert auc([0.8, 0.9], [0.1, 0.2]) == 0.0


def test_calcular_embeddings_con_extractor_de_cajas(tmp_path):
    import cv2
    carpeta = tmp_path / "img1"
    carpeta.mkdir()
    for f in range(3):
        cv2.imwrite(str(carpeta / f"{f + 1:06d}.jpg"), np.full((100, 200, 3), 60 * f, np.uint8))
    todos = pd.DataFrame(dict(frame=[0, 0, 1, 2], x1=[10, 50, 10, 10], y1=[10, 10, 10, 10],
                              x2=[30, 80, 30, 30], y2=[60, 70, 60, 60]))

    class Falso:
        dim = 4
        def de_cajas(self, frame, cajas):
            return np.tile([1, 0, 0, 0], (len(cajas), 1)).astype(np.float32)

    e = calcular_embeddings(carpeta, todos, Falso(), progreso=False)
    assert e.shape == (4, 4 + 128)
    assert np.allclose(np.linalg.norm(e, axis=1), 1, atol=1e-5)


def test_modelo_desconocido_y_tau():
    with pytest.raises(ValueError):
        crear_extractor("no_existe")
    assert tau_de("resnet18") == 0.80


def test_dorsales_codificar_y_probabilidades():
    assert codificar(23) == (2, 3) and codificar(7) == (NINGUNA, 7)
    p_dec = np.zeros(11); p_dec[2] = 1
    p_uni = np.zeros(10); p_uni[3] = 1
    p = probs_numero(p_dec, p_uni)
    assert p.shape == (1, 100) and p[0].argmax() == 23
    p_dec = np.zeros(11); p_dec[NINGUNA] = 1
    assert probs_numero(p_dec, p_uni)[0].argmax() == 3
    assert np.isclose(probs_numero(np.full(11, 1 / 11), np.full(10, .1)).sum(), 1)


def test_dorsales_voto():
    seguro = np.zeros(100); seguro[10] = 0.9; seguro[11] = 0.1
    duda = np.full(100, 0.01)
    assert votar(np.vstack([seguro] * 4 + [duda] * 20)) == (10, 0.9, 4)
    assert votar(np.vstack([seguro] * 2 + [duda] * 20))[0] is None     # pocos fotogramas legibles
    otro = np.zeros(100); otro[18] = 0.9; otro[11] = 0.1
    assert votar(np.vstack([seguro] * 3 + [otro] * 3))[0] is None      # empate: no se decide


def test_comparar_dorsales_con_verdad():
    from evaluar_dorsales import comparar_con_verdad
    cajas = dict(x1=[0, 100, 200], y1=[0, 0, 0], x2=[20, 120, 220], y2=[60, 60, 60])
    todos = pd.concat([pd.DataFrame(dict(frame=f, track_id=[1, 2, 3], **cajas)) for f in range(10)],
                      ignore_index=True)
    verdad = pd.concat([pd.DataFrame(dict(frame=f, gt_id=[7, 8, 9], dorsal=["10", "4", None], **cajas))
                        for f in range(10)], ignore_index=True)
    dors = pd.DataFrame(dict(track_id=[1, 2, 3], dorsal=pd.array([10, 5, None], dtype="Int64")))
    r = comparar_con_verdad(todos, verdad, dors)
    assert (r["tracks"], r["leidos"], r["bien"], r["mal"]) == (2, 2, 1, 1)
    assert r["tiempo_con_dorsal_bien_pct"] == 50.0


def test_variante_color_y_tau(tmp_path, monkeypatch):
    import json
    from src import reid_modelos as R
    assert R.variante("resnet18") == "resnet18+color" and R.variante("osnet_soccernet") == "osnet_soccernet"
    e = np.random.default_rng(0).normal(size=(4, 512 + 128)).astype(np.float16)
    assert R.huella_reid(e, "resnet18") is e
    sin = R.huella_reid(e, "osnet_soccernet")
    assert sin.shape == (4, 512) and np.allclose(np.linalg.norm(sin.astype(np.float32), axis=1), 1, atol=1e-2)
    ruta = tmp_path / "tau.json"
    ruta.write_text(json.dumps({"osnet_soccernet": 0.5, "osnet_msmt17+color": 0.637, "osnet_msmt17": 0.651}))
    monkeypatch.setattr(R, "RUTA_TAUS", str(ruta))
    assert R.tau_de("osnet_soccernet") == 0.621          # el ajustado para seguir manda sobre el calibrado
    assert R.tau_de("osnet_msmt17") == 0.637             # sin ajustar: el calibrado de su variante (con color)
    assert R.tau_de("dinov2") is None and R.tau_de("resnet18") == 0.80
    reglas = R.reglas_seguidor("osnet_sportsmot")
    assert reglas["tau"] == 0.562 and reglas["max_hueco_s"] == 2.0 and reglas["confiar_tracker"]   # D27


def test_conjuntos_separados_por_partido(tmp_path):
    import json
    from src.evaluacion_soccernet import clips_del_conjunto
    partidos = {"SNGS-060": "1", "SNGS-021": "2", "SNGS-022": "3", "SNGS-116": "7", "SNGS-126": "7",
                "SNGS-127": "8", "SNGS-190": "11"}
    s = {"train": [{"name": "SNGS-060"}], "validation": [{"name": "SNGS-021"}, {"name": "SNGS-022"}],
         "test": [{"name": c} for c in ("SNGS-116", "SNGS-126", "SNGS-127", "SNGS-190")]}
    (tmp_path / "sequences_info.json").write_text(json.dumps(s))
    for c, g in partidos.items():
        (tmp_path / c).mkdir()
        (tmp_path / c / "Labels-GameState.json").write_text(json.dumps({"info": {"game_id": g}, "annotations": []}))
    assert clips_del_conjunto("decidir", tmp_path) == ["SNGS-021", "SNGS-022", "SNGS-116"]
    assert clips_del_conjunto("test_independiente", tmp_path) == ["SNGS-127", "SNGS-190"]   # sin el partido 7
    assert clips_del_conjunto("test_final", tmp_path) == ["SNGS-126", "SNGS-127", "SNGS-190"]
