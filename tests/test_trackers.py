"""Repetir el seguimiento con otros trackers a partir de las detecciones guardadas (#16)."""
import numpy as np
import pandas as pd
import pytest
import supervision as sv

pytest.importorskip("trackers")
from src.trackers_mot import TRACKERS, CacheDetecciones, cargar_cache, rehacer_seguimiento  # noqa: E402


def _cache(tmp_path, hueco=(100, 140)):
    """3 jugadores que cruzan la imagen; el 0 desaparece 40 fotogramas (1,6 s) y vuelve."""
    c = CacheDetecciones()
    H = np.array([[5.0, 0, 0], [0, 5.0, 0], [0, 0, 1.0]])   # 1 px = 5 cm
    for f in range(200):
        cajas, conf = [], []
        for j in range(3):
            if j == 0 and hueco[0] <= f < hueco[1]:
                continue
            x = 100 + 300 * j + 2 * f
            cajas.append([x, 300, x + 40, 400]); conf.append(0.9)
        d = sv.Detections(xyxy=np.array(cajas, np.float32), confidence=np.array(conf, np.float32),
                          class_id=np.full(len(cajas), 2))
        c.anadir(f, d, H, 0)
    ruta = tmp_path / "detecciones.npz"
    c.guardar(ruta, 25.0, 105.0, 68.0)
    return cargar_cache(ruta)


def test_cache_y_bytetrack(tmp_path):
    cache = _cache(tmp_path)
    assert len(cache["det"]) == 200 * 3 - 40 and len(cache["H"]) == 200
    t = rehacer_seguimiento(cache, "bytetrack")
    assert {"frame", "track_id", "x_m", "y_m", "valido", "i_det"} <= set(t.columns)
    assert (t.i_det >= 0).all()
    # cada fila apunta a su detección de origen
    d = cache["det"].loc[t.i_det]
    assert np.allclose(d.x1.to_numpy(), t.x1.to_numpy(), atol=1)


def test_memoria_larga_no_cambia_el_numero_tras_un_hueco(tmp_path):
    cache = _cache(tmp_path)
    corto = rehacer_seguimiento(cache, "bytetrack")
    largo = rehacer_seguimiento(cache, "bytetrack_90")
    def jugador0(t):                         # el jugador 0 está en x = 100 + 2·frame
        return t[(t.x1 - (100 + 2 * t.frame)).abs() < 10]
    assert jugador0(corto).track_id.nunique() == 2      # 1,6 s perdido > 1,2 s de memoria: número nuevo
    assert jugador0(largo).track_id.nunique() == 1      # con 3,6 s de memoria conserva su número


@pytest.mark.parametrize("nombre", [n for n in TRACKERS if n not in ("botsort", "mcbyte")])
def test_todos_los_trackers_sin_fotogramas(tmp_path, nombre):
    t = rehacer_seguimiento(_cache(tmp_path), nombre)
    assert len(t) > 400 and t.track_id.nunique() >= 3


def test_trackers_con_camara_usan_los_fotogramas(tmp_path):
    """BoT-SORT y McByte compensan el movimiento de la cámara: leen las imágenes (aquí, jpg de SoccerNet)."""
    import cv2
    cache = _cache(tmp_path)
    img = tmp_path / "img1"; img.mkdir()
    rng = np.random.default_rng(0)
    fondo = rng.integers(0, 255, (480, 1280, 3), np.uint8)       # con textura: hay algo que seguir
    for f in range(200):
        cv2.imwrite(str(img / f"{f + 1:06d}.jpg"), fondo)
    for nombre in ("botsort", "mcbyte"):
        t = rehacer_seguimiento(cache, nombre, video=img)
        assert len(t) > 400 and t.track_id.nunique() >= 3
    with pytest.raises(ValueError):
        rehacer_seguimiento(cache, "botsort")
