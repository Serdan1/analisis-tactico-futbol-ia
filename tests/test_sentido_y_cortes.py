"""Sentido de ataque coherente y umbral de cortes (paso 5)."""
import sys
from pathlib import Path

import pandas as pd

from src.fase1_equipos import sentido_de_ataque

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from ajustar_cortes import resumen  # noqa: E402


def _equipos(x_a, n_a, x_b, n_b):
    filas = [dict(equipo="A", es_portero=True, valido=1, x_m=x_a) for _ in range(n_a)]
    filas += [dict(equipo="B", es_portero=True, valido=1, x_m=x_b) for _ in range(n_b)]
    filas += [dict(equipo=e, es_portero=False, valido=1, x_m=50.0) for e in "AB" for _ in range(5)]
    return pd.DataFrame(filas)


def test_nunca_atacan_los_dos_hacia_el_mismo_lado():
    s = sentido_de_ataque(_equipos(96, 40, 97, 10))           # los dos porteros a la derecha
    assert s["A"]["ataca"] != s["B"]["ataca"]
    assert s["A"]["metodo"] == "portero" and "poco fiable" in s["B"]["metodo"]


def test_porteros_normales():
    s = sentido_de_ataque(_equipos(5, 30, 100, 30))
    assert s["A"]["ataca"] == "derecha" and s["B"]["ataca"] == "izquierda"


def test_resumen_de_un_umbral():
    df = pd.DataFrame(dict(tipo=["corte"] * 3 + ["dentro"] * 4, d=[0.8, 0.3, 0.2, 0.1, 0.05, 0.25, 0.0]))
    r = resumen(df, 0.22)
    assert r["detectados"] == 2 and r["cortes_falsos"] == 1 and r["recall_pct"] == 66.7
