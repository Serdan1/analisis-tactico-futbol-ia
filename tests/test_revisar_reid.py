"""Hoja de revisión de la re-identificación (E26)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import revisar_reid as R  # noqa: E402


def _seg():
    filas = []
    for f in range(0, 300):
        if 100 <= f < 200:                       # 4 s sin verlo
            filas.append(dict(frame=f, t_s=f / 25, track_id=-1, x_m=np.nan, y_m=np.nan, valido=0,
                              distancia=np.nan, hueco_s=np.nan, d_segundo=np.nan))
            continue
        tid = 7 if f < 50 else (9 if f < 100 else 12)      # cruce en 50, recuperación en 200
        filas.append(dict(frame=f, t_s=f / 25, track_id=tid, x_m=10 + f * 0.1, y_m=30.0, valido=1,
                          distancia=0.4, hueco_s=4.04 if f == 200 else 0.04,
                          d_segundo=0.6 if f == 200 else np.nan))
    return pd.DataFrame(filas)


def test_eventos_cruce_y_recuperacion():
    ev, primer = R.eventos(_seg())
    assert primer == 50
    assert ev.tipo.tolist() == ["cruce", "recuperación"]
    assert ev.fotogramas.tolist() == [50, 100]
    assert ev.margen.iloc[1] == 0.2
    assert ev.vel_ms.iloc[1] < 9                       # 10 m en 4 s: posible


def test_wilson():
    lo, hi = R.wilson(9, 10)
    assert 0.55 < lo < 0.6 and 0.98 < hi < 0.99
