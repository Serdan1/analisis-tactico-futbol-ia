"""Experimento: ¿qué modelo de re-identificación distingue mejor a los jugadores?

    python tools/comparar_reid.py                                  # los 5 modelos, SNGS-116 a 125
    python tools/comparar_reid.py --modelos resnet18 osnet_soccernet --seguimiento

Compara ResNet-18 de ImageNet (lo que teníamos) con OSNet (red hecha para
re-identificar personas, con pesos de peatones, de deportes y de SoccerNet) y
con DINOv2 (modelo fundacional general). Cada uno solo y con el color del torso.

Prueba 1 (siempre): con las cajas REALES de SoccerNet, sin nuestro detector ni
tracker, para medir solo la huella. Para cada jugador y momento t:
  - galería de cada candidato = 5 recortes suyos de entre 2 y 10 s antes;
  - distancia a un candidato = la mínima a su galería (igual que el seguidor);
  - ¿el más cercano es él? Entre TODOS los jugadores y entre SUS COMPAÑEROS
    (misma camiseta: el caso difícil, donde la ResNet fallaba).
  Y el tau de cada modelo (mínimo de (FAR + FRR) / 2, como en la práctica).
  Azar entre compañeros: ~1 de cada 10-11.

Prueba 2 (--seguimiento): el sistema entero. Recalcula las huellas de nuestras
cajas con cada modelo y repite la evaluación del seguidor (normal y prudente)
con el tau calibrado. Necesita outputs/<base>/SNGS-XXX/ de recalcular_con_modelo.py.

Salida: outputs/reid/comparacion_identificacion.csv, comparacion_seguimiento.csv
y models/tau_reid.json (los tau calibrados, que usa main.py).
Los clips 116-125 son los de decidir (validación), no el test final.
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dorsales import fotogramas  # noqa: E402
from src.evaluacion_soccernet import cargar_verdad, evaluar_clip  # noqa: E402
from src.fase1_tracking import calibrar_umbral, color_torso  # noqa: E402
from src.reid_modelos import MODELOS_REID, RUTA_TAUS, crear_extractor  # noqa: E402

ORIGEN = Path("data/soccernet/SN-GSR-2025")
SALIDA = Path("outputs/reid")
FPS = 25


def huellas_verdad(clip: str, extractores: dict, cada: int, min_alto: int):
    """Huellas de las cajas reales (jugadores y porteros) de 1 de cada `cada` fotogramas."""
    v = cargar_verdad(ORIGEN / clip / "Labels-GameState.json")
    v = v[v.rol.isin(["jugador", "portero"]) & (v.y2 - v.y1 >= min_alto) & (v.frame % cada == 0)]
    v = v.reset_index(drop=True)
    embs = {n: None for n in extractores}
    color = np.zeros((len(v), 128), np.float32)
    por_frame = v.groupby("frame").indices
    for f, im in fotogramas(ORIGEN / clip / "img1", sorted(por_frame)):
        ix = por_frame[f]
        cajas = v.loc[ix, ["x1", "y1", "x2", "y2"]].to_numpy(int)
        color[ix] = np.stack([color_torso(im, *c) for c in cajas])
        for n, ext in extractores.items():
            e = ext.de_cajas(im, cajas)
            if embs[n] is None:
                embs[n] = np.zeros((len(v), e.shape[1]), np.float32)
            embs[n][ix] = e
    return v, embs, color


def combinar(e, color, con_color):
    return np.hstack([e, color]) / np.sqrt(2) if con_color else e


def pruebas_identificacion(v: pd.DataFrame, e: np.ndarray, n_gal=5, antes=(2, 10), paso_s=1.0):
    """Para cada (jugador, t): distancia a su galería y a la de los demás. Devuelve una fila por consulta."""
    filas = []
    lo, hi = int(antes[0] * FPS), int(antes[1] * FPS)
    frames = np.sort(v.frame.unique())
    paso = max(1, round(paso_s * FPS / max(1, np.median(np.diff(frames)))))
    por_id = {g: d for g, d in v.groupby("gt_id")}
    lado = v.groupby("gt_id").lado.agg(lambda s: s.mode().iloc[0] if s.notna().any() else None).to_dict()
    for t in frames[frames >= hi][::paso]:
        en_t = v[v.frame == t]
        galerias = {}
        for g, d in por_id.items():
            ventana = d[(d.frame >= t - hi) & (d.frame <= t - lo)]
            if len(ventana) >= 2:
                ix = ventana.index[np.linspace(0, len(ventana) - 1, min(n_gal, len(ventana))).astype(int)]
                galerias[g] = e[ix]
        for i, q in en_t.iterrows():
            if q.gt_id not in galerias or lado.get(q.gt_id) is None:
                continue
            d = {g: float(np.linalg.norm(gal - e[i], axis=1).min()) for g, gal in galerias.items()}
            comp = {g: x for g, x in d.items() if g != q.gt_id and lado.get(g) == lado[q.gt_id]}
            riv = {g: x for g, x in d.items() if g != q.gt_id and lado.get(g) != lado[q.gt_id]}
            if not comp:
                continue
            filas.append(dict(gt_id=q.gt_id, frame=t, d_mismo=d[q.gt_id], d_companero=min(comp.values()),
                              d_rival=min(riv.values()) if riv else np.nan,
                              rank1_todos=d[q.gt_id] < min(x for g, x in d.items() if g != q.gt_id),
                              rank1_companeros=d[q.gt_id] < min(comp.values()),
                              n_companeros=len(comp)))
    return pd.DataFrame(filas)


def auc(pos, neg):
    """P(distancia de un compañero > distancia del mismo): 0,5 = azar, 1 = perfecto."""
    pos, neg = np.asarray(pos), np.asarray(neg)
    orden = np.argsort(np.concatenate([pos, neg]))
    r = np.empty(len(orden)); r[orden] = np.arange(1, len(orden) + 1)
    return float((r[len(pos):].sum() - len(neg) * (len(neg) + 1) / 2) / (len(pos) * len(neg)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelos", nargs="+", default=list(MODELOS_REID), choices=list(MODELOS_REID))
    ap.add_argument("--clips", nargs="+", default=[f"SNGS-{n}" for n in range(116, 126)])
    ap.add_argument("--conjunto", choices=["decidir", "test_independiente", "test_final", "validation", "test"],
                    help="clips de un conjunto separado por partido (ver src.evaluacion_soccernet.clips_del_conjunto)")
    ap.add_argument("--etiqueta", default="", help="subcarpeta de outputs/reid/ para no pisar resultados anteriores")
    ap.add_argument("--cada", type=int, default=5, help="1 de cada N fotogramas en la prueba 1")
    ap.add_argument("--min_alto", type=int, default=20)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seguimiento", action="store_true", help="prueba 2: el seguidor entero con cada modelo")
    ap.add_argument("--repetir", action="store_true", help="con --seguimiento, repetir también la prueba 1")
    ap.add_argument("--base", nargs="+", default=["outputs/puntos_congelado_mi4", "outputs"],
                    help="carpetas con los SNGS-XXX/ de nuestro sistema (cajas, tracker, equipos); "
                         "para cada clip se usa la primera que lo tenga")
    a = ap.parse_args()

    global SALIDA
    SALIDA = Path("outputs/reid") / a.etiqueta if a.etiqueta else Path("outputs/reid")
    if a.conjunto:
        from src.evaluacion_soccernet import clips_del_conjunto
        a.clips = clips_del_conjunto(a.conjunto)
    clips = [c for c in a.clips if (ORIGEN / c / "Labels-GameState.json").exists()]
    if not clips:
        print(f"✗ No están los clips en {ORIGEN}"); return 1
    SALIDA.mkdir(parents=True, exist_ok=True)
    print("Cargando modelos:", ", ".join(a.modelos))
    extractores = {}
    for n in a.modelos:
        try:
            extractores[n] = crear_extractor(n, a.device)
        except Exception as e:          # p. ej. falta un paquete: seguir con el resto
            print(f"  ⚠ {n}: {e}")
    if not extractores:
        return 1

    # ---------------------------------------------------------------- prueba 1
    ruta_p1 = SALIDA / "comparacion_identificacion.csv"
    if a.seguimiento and ruta_p1.exists() and not a.repetir:
        print(f"Prueba 1: uso la ya guardada en {ruta_p1} (--repetir para volver a hacerla)")
        tabla = pd.read_csv(ruta_p1)
    else:
        tabla = prueba_1(clips, extractores, a)
        tabla.to_csv(ruta_p1, index=False)
    pd.set_option("display.width", 200)
    print("\nPrueba 1 · ¿el más parecido es él? (cajas reales, galería de 2-10 s antes)")
    print(tabla[["modelo", "rank1_todos_pct", "rank1_companeros_pct", "azar_companeros_pct",
                 "auc_vs_companero", "auc_vs_rival", "tau"]].to_string(index=False))

    taus = dict(zip(tabla.modelo, tabla.tau))           # una por variante: "osnet_soccernet", "...+color"
    ruta_taus = Path(RUTA_TAUS)
    previos = json.loads(ruta_taus.read_text(encoding="utf-8")) if ruta_taus.exists() else {}
    previos = {k: v for k, v in previos.items() if k in taus or "+" in k}   # quitar claves del formato viejo
    previos.update({k: float(v) for k, v in taus.items()})
    ruta_taus.parent.mkdir(exist_ok=True)
    ruta_taus.write_text(json.dumps(previos, indent=2), encoding="utf-8")
    print(f"\n  tau de cada variante guardados en {ruta_taus}")

    # ---------------------------------------------------------------- prueba 2
    if not a.seguimiento:
        print("\n  Para medir el seguidor entero: añade --seguimiento")
        return 0
    from src.fase1_equipos import equipos_automaticos
    from src.fase1_tracking import calcular_embeddings
    res = []
    for n, ext in extractores.items():
        for clip in clips:
            orig = next((Path(b) / clip for b in a.base if (Path(b) / clip / "posiciones_todos.csv").exists()), None)
            if orig is None:
                print(f"  ⚠ falta {clip}/posiciones_todos.csv en {a.base} (ejecuta evaluar_soccernet.py)"); continue
            dest = SALIDA / n / clip
            dest.mkdir(parents=True, exist_ok=True)
            for f in ["posiciones_todos.csv", "equipos.csv", "equipos.json", "homografia.csv"]:
                if (orig / f).exists():
                    shutil.copy(orig / f, dest / f)
            todos = pd.read_csv(dest / "posiciones_todos.csv")
            if not (dest / "embeddings.npy").exists():
                np.save(dest / "embeddings.npy",
                        calcular_embeddings(ORIGEN / clip / "img1", todos, ext, progreso=False))
            embs = np.load(dest / "embeddings.npy")
            # Equipos con las huellas de este modelo (red + color), si está el vídeo del clip
            video = Path("data/clips") / f"{clip}.mp4"
            if video.exists():
                eq, sentido, _ = equipos_automaticos(video, todos, embs)
                eq[["frame", "track_id", "clase", "equipo", "es_portero", "prob"]].to_csv(dest / "equipos.csv",
                                                                                        index=False)
                json.dump({"sentido": sentido}, open(dest / "equipos.json", "w", encoding="utf-8"),
                          ensure_ascii=False, indent=2)
            for con_color in (False, True):
                clave = f"{n}+color" if con_color else n
                tau = float(taus[clave])
                for modo, kw in [("normal", dict(max_hueco_s=None, margen_cambio=0.0)),
                                 ("prudente", dict(max_hueco_s=0.5, margen_cambio=0.3 * tau / 0.80))]:
                    r = evaluar_clip(dest, ORIGEN / clip / "Labels-GameState.json", tau=tau, seguir_kw=kw,
                                     usar_color=con_color)
                    s = r.get("seguimiento", {})
                    if "reid" in s:
                        res.append(dict(modelo=clave, modo=modo, clip=clip,
                                        bien_pct=s["reid"]["bien_pct"], otro_pct=s["reid"]["otro_pct"],
                                        tracker_bien_pct=s["solo_tracker"]["bien_pct"],
                                        tracker_otro_pct=s["solo_tracker"]["otro_pct"],
                                        equipos_pct=r.get("equipos", {}).get("acierto_pct")))
            print(f"  {n} · {clip} listo", flush=True)
    if res:
        df = pd.DataFrame(res)
        df.to_csv(SALIDA / "comparacion_seguimiento_por_clip.csv", index=False)
        t = df.groupby(["modelo", "modo"])[["bien_pct", "otro_pct", "tracker_bien_pct", "tracker_otro_pct",
                                            "equipos_pct"]].mean()
        t["precision_pct"] = 100 * t.bien_pct / (t.bien_pct + t.otro_pct)
        t = t.round(1).reset_index().sort_values(["modo", "bien_pct"], ascending=[True, False])
        t.to_csv(SALIDA / "comparacion_seguimiento.csv", index=False)
        print("\nPrueba 2 · seguidor entero (media de los clips)")
        print(t.to_string(index=False))
    return 0


def prueba_1(clips, extractores, a) -> pd.DataFrame:
    consultas = {}
    for k, clip in enumerate(clips, 1):
        t0 = time.time()
        v, embs, color = huellas_verdad(clip, extractores, a.cada, a.min_alto)
        for n in extractores:
            for con_color in (False, True):
                clave = f"{n}+color" if con_color else n
                c = pruebas_identificacion(v, combinar(embs[n], color, con_color))
                c["clip"] = clip
                consultas.setdefault(clave, []).append(c)
        print(f"  [{k}/{len(clips)}] {clip}: {len(v)} recortes ({time.time() - t0:.0f} s)", flush=True)
    filas = []
    for clave, lista in consultas.items():
        c = pd.concat(lista)
        tau, _ = calibrar_umbral(c.d_mismo, pd.concat([c.d_companero, c.d_rival.dropna()]))
        filas.append(dict(modelo=clave, consultas=len(c),
                          rank1_todos_pct=round(100 * c.rank1_todos.mean(), 1),
                          rank1_companeros_pct=round(100 * c.rank1_companeros.mean(), 1),
                          azar_companeros_pct=round(100 * (1 / (c.n_companeros + 1)).mean(), 1),
                          auc_vs_companero=round(auc(c.d_mismo, c.d_companero), 3),
                          auc_vs_rival=round(auc(c.d_mismo, c.d_rival.dropna()), 3),
                          d_mismo_mediana=round(c.d_mismo.median(), 3),
                          d_companero_mediana=round(c.d_companero.median(), 3),
                          d_rival_mediana=round(c.d_rival.median(), 3),
                          tau=round(tau, 3), acepta_companero_pct=round(100 * (c.d_companero <= tau).mean(), 1)))
    return pd.DataFrame(filas).sort_values("rank1_companeros_pct", ascending=False)


if __name__ == "__main__":
    raise SystemExit(main())
