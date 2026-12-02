"""Comprobaciones de metodología: ¿están separados los datos? ¿cuánto nos podemos fiar de cada cifra?

    python tools/comprobar_metodologia.py

1. PARTIDOS. Cada clip de SoccerNet es un trozo de 30 s de un partido (game_id). Dos clips del
   mismo partido comparten estadio, cámara, equipaciones y jugadores: si uno está en
   entrenamiento y otro en evaluación, la evaluación es más fácil de lo que parece (fuga de datos).
   Se comprueba:
     - partidos de entrenamiento (train + validation de SoccerNet) frente a los de evaluación (test);
     - nuestra validación (SNGS-116 a 125, con la que decidimos) frente a nuestro test final (39 clips).
2. INCERTIDUMBRE. Los clips de un mismo partido no son independientes. Los intervalos de
   confianza se calculan remuestreando PARTIDOS, no clips (bootstrap por grupos), para cada
   tabla de resultados por clip que haya en outputs/.

Salida: outputs/metodologia_partidos.csv y outputs/metodologia_intervalos.csv
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ORIGEN = Path("data/soccernet/SN-GSR-2025")
VALIDACION = {f"SNGS-{n}" for n in range(116, 126)}


def info_clip(ruta: Path) -> dict:
    """Lee solo la cabecera "info" del json (los ficheros pesan ~20 MB)."""
    with open(ruta, encoding="utf-8") as f:
        inicio = f.read(4000)
    m = re.search(r'"info"\s*:\s*(\{[^{}]*\})', inicio)
    if m:
        return json.loads(m.group(1))
    return json.load(open(ruta, encoding="utf-8"))["info"]


def partidos() -> pd.DataFrame:
    s = json.load(open(ORIGEN / "sequences_info.json"))
    filas = []
    for split in ("train", "validation", "test"):
        for c in s.get(split, []):
            ruta = ORIGEN / c["name"] / "Labels-GameState.json"
            if not ruta.exists():
                continue
            i = info_clip(ruta)
            uso = {"train": "entrenamiento", "validation": "entrenamiento (E18)"}.get(split)
            if split == "test":
                uso = "nuestra validación" if c["name"] in VALIDACION else "nuestro test final"
            filas.append(dict(clip=c["name"], split=split, uso=uso, partido=str(i.get("game_id")),
                              tiempo=i.get("game_time_start"), accion=i.get("action_class")))
    return pd.DataFrame(filas)


def bootstrap_por_partido(valores: pd.Series, grupos: pd.Series, n=5000, seed=0, estad=np.median):
    """Intervalo del 95 % remuestreando partidos enteros."""
    rng = np.random.default_rng(seed)
    por_grupo = {g: valores[grupos == g].to_numpy() for g in grupos.unique()}
    claves = list(por_grupo)
    res = []
    for _ in range(n):
        elegidos = rng.choice(claves, size=len(claves), replace=True)
        res.append(estad(np.concatenate([por_grupo[g] for g in elegidos])))
    return np.percentile(res, [2.5, 97.5])


def main():
    if not (ORIGEN / "sequences_info.json").exists():
        print(f"✗ No está {ORIGEN}"); return 1
    p = partidos()
    Path("outputs").mkdir(exist_ok=True)
    p.to_csv("outputs/metodologia_partidos.csv", index=False)
    print("1. PARTIDOS DE CADA CONJUNTO")
    print(p.groupby("uso").agg(clips=("clip", "size"), partidos=("partido", "nunique")).to_string())
    for uso in ("nuestra validación", "nuestro test final"):
        print(f"\n  {uso}: " + ", ".join(f"partido {g}: {n} clips" for g, n in
                                        p[p.uso == uso].partido.value_counts().sort_index().items()))
    ent = set(p[p.uso.str.startswith("entrenamiento")].partido)
    val = set(p[p.uso == "nuestra validación"].partido)
    test = set(p[p.uso == "nuestro test final"].partido)
    print("\n  ¿Partidos de entrenamiento que también están en la evaluación?", sorted(ent & (val | test)) or "ninguno ✅")
    comunes = sorted(val & test)
    print("  ¿Partidos de nuestra validación que también están en nuestro test final?",
          comunes or "ninguno ✅")
    if comunes:
        malos = p[(p.uso == "nuestro test final") & p.partido.isin(comunes)]["clip"].tolist()
        print(f"   ⚠ {len(malos)} clips del test final son de partidos con los que decidimos: {', '.join(malos)}")
        print("     El test independiente de verdad son los partidos", sorted(test - val))

    val_yolo = sorted({f.stem.rsplit("_", 1)[0] for f in Path("data/puntos_campo/images/val").glob("*.jpg")})
    if val_yolo:
        pv = set(p[p["clip"].isin(val_yolo)].partido)
        pe = set(p[p.uso.str.startswith("entrenamiento") & ~p["clip"].isin(val_yolo)].partido)
        print(f"\n  Validación interna de YOLO (curvas de pérdida): {len(val_yolo)} clips, partidos {sorted(pv)}")
        print("  ¿Comparten partido con los clips de entrenamiento de YOLO?", sorted(pv & pe) or "no ✅",
              "(si comparten, la curva de validación es optimista)")

    print("\n2. RESULTADOS POR PARTIDO (los clips de un partido no son independientes)")
    grupo = dict(zip(p["clip"], p.partido))
    filas = []
    tablas = {"outputs/homografia_comparacion_por_clip.csv": ("modelo", ["mediana_m"]),
              "outputs/soccernet_resultados_desde10.csv": (None, ["error_mediana_m", "reid_bien_pct", "reid_otro_pct"]),
              "outputs/soccernet_resultados_desde10_osnet_soccernet.csv":
                  (None, ["error_mediana_m", "reid_bien_pct", "reid_otro_pct", "tracker_bien_pct"]),
              "outputs/puntos_congelado_v2_mi4/soccernet_resultados.csv":
                  (None, ["error_mediana_m", "reid_bien_pct", "reid_otro_pct", "tracker_bien_pct"]),
              # medición final (E22): sistema congelado, solo partidos que no se usaron para decidir
              "outputs/soccernet_resultados_test_independiente_final.csv":
                  (None, ["error_mediana_m", "reid_bien_pct", "reid_otro_pct", "tracker_bien_pct",
                          "tracker_otro_pct", "cambios_por_jugador", "equipos_acierto_pct"])}
    for ruta, (columna_modelo, medidas) in tablas.items():
        if not Path(ruta).exists():
            continue
        d = pd.read_csv(ruta)
        if "min_inliers" in d.columns:
            d = d[d.min_inliers == 4]
        d["partido"] = d["clip"].map(grupo)
        d = d.dropna(subset=["partido"])
        d["conjunto"] = np.where(d["clip"].isin(VALIDACION), "validación", "test final")
        claves = [columna_modelo, "conjunto"] if columna_modelo else ["conjunto"]
        for clave, g in d.groupby(claves):
            for med in medidas:
                if med not in g or g[med].isna().all():
                    continue
                v = g[med].dropna()
                estad = np.median if med.endswith("_m") else np.mean
                n_part = g.loc[v.index, "partido"].nunique()
                # con menos de 5 partidos un intervalo por bootstrap no significa nada: se da el rango por partido
                if n_part >= 5:
                    lo, hi = bootstrap_por_partido(v, g.loc[v.index, "partido"], estad=estad)
                else:
                    por_p = g.loc[v.index].groupby("partido")[med].agg(estad)
                    lo, hi = por_p.min(), por_p.max()
                fila = dict(tabla=Path(ruta).name, grupo=" · ".join(map(str, np.atleast_1d(clave))),
                            medida=med, estadistico="mediana" if estad is np.median else "media",
                            valor=round(float(estad(v)), 2),
                            rango=("IC95 " if n_part >= 5 else "por partido ") + f"{lo:.2f}-{hi:.2f}",
                            clips=len(v), partidos=n_part)
                for part, gg in g.loc[v.index].groupby("partido"):
                    fila[f"partido_{part}"] = round(float(estad(gg[med])), 2)
                filas.append(fila)
    if filas:
        r = pd.DataFrame(filas)
        r.to_csv("outputs/metodologia_intervalos.csv", index=False)
        pd.set_option("display.width", 200)
        print(r.to_string(index=False))
    print("\nGuardado en outputs/metodologia_partidos.csv y outputs/metodologia_intervalos.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
