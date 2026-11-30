"""Todos los módulos de src/ se pueden importar (un error de sintaxis saltaría aquí y no en mitad de main.py)."""
import importlib
from pathlib import Path

import pytest

MODULOS = sorted(p.stem for p in (Path(__file__).resolve().parents[1] / "src").glob("*.py") if p.stem != "__init__")


@pytest.mark.parametrize("modulo", MODULOS)
def test_se_puede_importar(modulo):
    importlib.import_module(f"src.{modulo}")
