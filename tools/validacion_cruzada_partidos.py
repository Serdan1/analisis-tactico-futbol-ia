"""Validación cruzada por partidos (Leave-One-Group-Out, Tema 5 de ML) de dos decisiones: D26 y D28.

    python tools/validacion_cruzada_partidos.py

Pregunta: ¿la REGLA con la que elegimos (criterio fijado antes) habría elegido bien en un partido que no
participó en la elección? Para cada uno de los 4 partidos de "decidir":
  1. se aplica la misma regla de selección con los otros 3 partidos (los "folds de entrenamiento");
  2. se mide lo elegido en el partido apartado y se compara con la referencia (ByteTrack / sin unir).
No se entrena nada: lo que se "ajusta" en cada iteración es solo la elección. Usa las tablas por clip que ya
dejaron tools/comparar_trackers.py y tools/ajustar_union.py (no repite ningún cálculo pesado).

Adaptación del criterio a 3 partidos: "mejor en al menos 3 de 4" pasa a "mejor en al menos 2 de 3".
Salida: tabla por partido apartado, media y desviación de la ganancia (s_k y σ_CV) y docs/datos/logo_*.csv.
"""
import argparse
from pathlib import Path

import pandas as pd

LIMITE_OTRO = 5.0          # % de posiciones de otro jugador (criterio fijado en E20 y E21)
MIN_GANANCIA = 1.0         # puntos que hay que sacar a la referencia
EMPATE = 1.0               # menos de 1 punto entre dos candidatos = empate


def porcentajes(g: pd.DataFrame, pref: str) -> tuple[float, float]:
    tot = (g[f"{pref}_bien"] + g[f"{pref}_otro"] + g[f"{pref}_sin_dato"]).sum()
    return 100 * g[f"{pref}_bien"].sum() / tot, 100 * g[f"{pref}_otro"].sum() / tot


def elegir(df, clave, pref, referencia, partidos, desempate):
    """La regla de E20/E21 aplicada solo con `partidos`. Devuelve el candidato elegido."""
    d = df[df.partido.isin(partidos)]
    filas = []
    for cand, g in d.groupby(clave, sort=False):
        bien, otro = porcentajes(g, pref)
        por_partido = {p: porcentajes(gg, pref)[0] for p, gg in g.groupby("partido")}
        filas.append(dict(cand=cand, bien=bien, otro=otro, por_partido=por_partido, desempate=desempate(g)))
    t = pd.DataFrame(filas).set_index("cand")
    ref = t.loc[referencia]
    validos = t[t.otro < LIMITE_OTRO]
    if validos.empty:
        return referencia
    mejor_bien = validos.bien.max()
    empatados = validos[validos.bien > mejor_bien - EMPATE]
    ganador = empatados.desempate.idxmax()
    g = t.loc[ganador]
    mejor_en = sum(g.por_partido[p] > ref.por_partido[p] for p in partidos)
    if ganador != referencia and (g.bien - ref.bien >= MIN_GANANCIA) and mejor_en >= len(partidos) - 1:
        return ganador
    return referencia


def logo(df, clave, pref, referencia, desempate, nombre):
    partidos = sorted(df.partido.unique())
    filas = []
    for apartado in partidos:
        resto = [p for p in partidos if p != apartado]
        elegido = elegir(df, clave, pref, referencia, resto, desempate)
        fuera = df[df.partido == apartado]
        b_e, o_e = porcentajes(fuera[fuera[clave] == elegido], pref)
        b_r, o_r = porcentajes(fuera[fuera[clave] == referencia], pref)
        filas.append(dict(decision=nombre, partido_apartado=apartado, elegido_con_los_otros_3=elegido,
                          bien_elegido=round(b_e, 1), otro_elegido=round(o_e, 1),
                          bien_referencia=round(b_r, 1), otro_referencia=round(o_r, 1),
                          ganancia_puntos=round(b_e - b_r, 1)))
    return pd.DataFrame(filas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="outputs", help="carpeta outputs/ (con trackers/ y reid/mcbyte/)")
    ap.add_argument("--guardar", default="docs/datos", help="dónde guardar las tablas (solo números nuestros)")
    a = ap.parse_args()
    base = Path(a.base)

    tr = pd.read_csv(base / "trackers" / "comparacion_clips_decidir.csv")
    partido = dict(zip(tr["clip"], tr["partido"]))   # tr.clip es un método de pandas

    # D26: ¿qué tracker? Desempate: menos cambios de número por jugador.
    t26 = logo(tr, "tracker", "reid", "bytetrack",
               lambda g: -g.cambios.sum() / max(g.jugadores_reales.sum(), 1), "D26 tracker")

    # D28: ¿unir trozos, y con qué tau y hueco? Desempate: más uniones bien hechas.
    un = pd.read_csv(base / "reid" / "mcbyte" / "union_clips.csv")
    un["partido"] = un["clip"].map(partido)
    un["config"] = un.tau_union.astype(str) + " · " + un.max_hueco_s.astype(str)
    t28 = logo(un, "config", "seguidor", "sin unir · sin límite", lambda g: g.uniones_bien.sum(), "D28 unión")

    pd.set_option("display.width", 200)
    for t in (t26, t28):
        print(f"\n{t.decision.iloc[0]} · Leave-One-Group-Out con los 4 partidos de decidir")
        print(t.drop(columns="decision").to_string(index=False))
        s = t.ganancia_puntos
        print(f"  ganancia en el partido apartado: media {s.mean():+.1f} puntos · σ_CV {s.std(ddof=0):.1f} · "
              f"positiva en {int((s > 0).sum())} de {len(s)} · elegido siempre lo mismo: "
              f"{'sí' if t.elegido_con_los_otros_3.nunique() == 1 else 'no'}")
    if a.guardar:
        Path(a.guardar).mkdir(parents=True, exist_ok=True)
        pd.concat([t26, t28]).to_csv(Path(a.guardar) / "logo_decisiones.csv", index=False)
        print(f"\nGuardado en {Path(a.guardar) / 'logo_decisiones.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
