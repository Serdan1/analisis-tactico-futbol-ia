"""El color del torso no debe cambiar al pasar de sol a sombra (partido 3: K-Means separaba la luz)."""
import numpy as np

from src.fase1_tracking import color_torso


def _escena(camiseta_bgr, luz):
    """Fotograma con césped y un jugador; `luz` multiplica todo (1 = sol, 0,45 = sombra)."""
    im = np.zeros((200, 200, 3), np.float32)
    im[:] = (60, 150, 70)                      # césped
    im[40:160, 80:120] = camiseta_bgr          # jugador
    return np.clip(im * luz, 0, 255).astype(np.uint8)


def _dist(a, b):
    return float(np.linalg.norm(a - b))


def test_vonkries_y_hs_no_cambian_con_la_sombra():
    caja = (80, 40, 120, 160)
    amarillo = (40, 210, 230)
    for modo in ("hs", "vonkries"):
        sol = color_torso(_escena(amarillo, 1.0), *caja, modo=modo)
        sombra = color_torso(_escena(amarillo, 0.45), *caja, modo=modo)
        assert _dist(sol, sombra) < 0.3, modo
    # el original sí cambia mucho
    assert _dist(color_torso(_escena(amarillo, 1.0), *caja, modo="hsv"),
                 color_torso(_escena(amarillo, 0.45), *caja, modo="hsv")) > 0.8


def test_vonkries_distingue_negro_de_blanco_y_hs_no():
    caja = (80, 40, 120, 160)
    blanco, negro = (235, 235, 235), (25, 25, 25)
    d_vk = _dist(color_torso(_escena(blanco, 1.0), *caja, modo="vonkries"),
                 color_torso(_escena(negro, 1.0), *caja, modo="vonkries"))
    d_hs = _dist(color_torso(_escena(blanco, 1.0), *caja, modo="hs"),
                 color_torso(_escena(negro, 1.0), *caja, modo="hs"))
    assert d_vk > 0.8 and d_hs < 0.3
