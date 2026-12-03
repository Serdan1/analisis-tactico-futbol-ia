"""La regla de selección de E20/E21 aplicada en la validación cruzada por partidos."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from validacion_cruzada_partidos import elegir, logo  # noqa: E402


def _tabla(filas):
    """filas: (candidato, partido, bien, otro, sin_dato)."""
    return pd.DataFrame([dict(cand=c, partido=p, x_bien=b, x_otro=o, x_sin_dato=s) for c, p, b, o, s in filas])


def test_elige_el_mejor_con_pocos_errores_y_si_mejora_en_la_mayoria():
    d = _tabla([("ref", 1, 40, 4, 56), ("ref", 2, 40, 4, 56), ("ref", 3, 40, 4, 56),
                ("bueno", 1, 45, 4, 51), ("bueno", 2, 44, 4, 52), ("bueno", 3, 39, 4, 57),
                ("con_errores", 1, 60, 9, 31), ("con_errores", 2, 60, 9, 31), ("con_errores", 3, 60, 9, 31)])
    # "con_errores" tiene más % bien pero pasa del 5 % de otro: no cuenta
    assert elegir(d, "cand", "x", "ref", [1, 2, 3], lambda g: 0) == "bueno"


def test_se_queda_la_referencia_si_la_mejora_es_pequena():
    d = _tabla([("ref", 1, 40, 4, 56), ("ref", 2, 40, 4, 56),
                ("casi", 1, 40.5, 4, 55.5), ("casi", 2, 40.5, 4, 55.5)])
    assert elegir(d, "cand", "x", "ref", [1, 2], lambda g: 0) == "ref"


def test_desempate_y_partido_apartado():
    d = _tabla([("ref", p, 40, 4, 56) for p in (1, 2, 3)]
               + [("a", p, 45, 4, 51) for p in (1, 2, 3)]
               + [("b", p, 45.5, 4, 50.5) for p in (1, 2, 3)])
    # a y b empatan (menos de 1 punto): gana el de mejor desempate
    assert elegir(d, "cand", "x", "ref", [1, 2, 3], lambda g: 1 if g.cand.iloc[0] == "a" else 0) == "a"
    t = logo(d, "cand", "x", "ref", lambda g: 0, "prueba")
    assert len(t) == 3 and (t.ganancia_puntos > 0).all()
