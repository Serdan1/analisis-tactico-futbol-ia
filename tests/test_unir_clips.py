"""Unir clips en un vídeo largo (paso 5)."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from unir_clips import unir  # noqa: E402


def test_une_clips_y_apunta_los_segmentos(tmp_path):
    carpetas = []
    for k, (n, color) in enumerate([(10, 40), (7, 200)]):
        c = tmp_path / f"SNGS-00{k}" / "img1"
        c.mkdir(parents=True)
        for i in range(n):
            cv2.imwrite(str(c / f"{i + 1:06d}.jpg"), np.full((48, 64, 3), color, np.uint8))
        carpetas.append(c)
    seg = unir(carpetas, tmp_path / "largo.mp4")
    assert seg[["frame_inicio", "frame_fin"]].values.tolist() == [[0, 9], [10, 16]]
    assert seg["clip"].tolist() == ["SNGS-000", "SNGS-001"]
    v = cv2.VideoCapture(str(tmp_path / "largo.mp4"))
    assert int(v.get(cv2.CAP_PROP_FRAME_COUNT)) == 17
