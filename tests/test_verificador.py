"""Verificador de cifras del informe (Pablo)."""
from src.fase3_informe import normalizar_numeros, verificar_cifras

METRICAS = {"distancia_m": 86.07, "vel_max_kmh": 30.5, "frames_validos_pct": 99.33, "entradas_area": 0}


def test_articulos_no_son_cifras():
    texto = "El análisis de un clip con un 99,33 % de frames válidos; uno de los datos es una distancia de 86,07 m."
    assert verificar_cifras(texto, METRICAS) == []


def test_cifras_con_letra_se_siguen_leyendo():
    assert 25.0 in normalizar_numeros("superó los veinticinco km/h")
    assert verificar_cifras("hizo veinticinco sprints", METRICAS) == [25.0]


def test_cifra_inventada_se_detecta():
    assert verificar_cifras("Recorrió 120 m a 30,5 km/h.", METRICAS) == [120.0]


def test_criterio_de_sprint_esta_respaldado():
    """El umbral del sprint va en metricas.json, así que citarlo no es una cifra inventada."""
    from src.fase2_metricas import DURACION_MIN_SPRINT_S, UMBRAL_SPRINT_KMH
    m = dict(METRICAS, sprints=[], criterio_sprint={"vel_min_kmh": UMBRAL_SPRINT_KMH,
                                                    "duracion_min_s": DURACION_MIN_SPRINT_S})
    texto = "Sprints: 0 (ninguna carrera de más de 25 km/h durante 1 segundo)"
    assert verificar_cifras(texto, m) == []
