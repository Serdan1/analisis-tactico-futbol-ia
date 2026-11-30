"""Entrenar el lector de dorsales (mejora A) con los recortes de tools/recortes_dorsales.py.

    python tools/entrenar_dorsales.py                 # 8 épocas, lote 128 (cabe en 4 GB)

ResNet-18 de ImageNet con dos cabezas (decenas y unidades), fine-tuning completo
(Tema 5). Sin volteo horizontal en el aumento de datos: un 21 volteado no es un 21.

Cada época se mide en la parte "val" (clips que no se entrenan):
  - por recorte: ¿acierta el número? (muchos recortes no lo dejan ver: el techo es bajo)
  - por jugador: el voto de src.dorsales.votar sobre todos sus recortes. Es lo que importa.
Se guarda la época con más jugadores bien leídos en models/dorsales.pt, y al final
se mide una vez en "eval" (SNGS-116 a 125).
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dorsales import (DESV, MEDIA, MODELO_DORSALES, a_tensor, codificar, crear_red,  # noqa: E402
                          probs_numero, votar)

DATOS = Path("data/dorsales")


def cargar(df: pd.DataFrame) -> np.ndarray:
    return np.stack([cv2.imread(str(DATOS / r)) for r in df.ruta])


def predecir(red, x_bgr: np.ndarray, torch, device, lote=512) -> np.ndarray:
    red.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x_bgr), lote):
            x = torch.from_numpy(a_tensor(list(x_bgr[i:i + lote]))).to(device)
            d, u = red(x)
            out.append(probs_numero(d.softmax(1).cpu().numpy(), u.softmax(1).cpu().numpy()))
    return np.concatenate(out)


def medir(df: pd.DataFrame, probs: np.ndarray) -> dict:
    pred = probs.argmax(1)
    seguro = probs.max(1) >= 0.6
    res = dict(recortes=len(df), acierto_recorte_pct=round(100 * (pred == df.dorsal.values).mean(), 1),
               legibles_pct=round(100 * seguro.mean(), 1),
               acierto_legibles_pct=round(100 * (pred[seguro] == df.dorsal.values[seguro]).mean(), 1)
               if seguro.any() else 0.0)
    bien = mal = nada = 0
    for (_, _), ix in df.reset_index(drop=True).groupby(["clip", "gt_id"]).indices.items():
        d, _, _ = votar(probs[ix])
        verdad = int(df.dorsal.values[ix[0]])
        if d is None:
            nada += 1
        elif d == verdad:
            bien += 1
        else:
            mal += 1
    tot = bien + mal + nada
    res.update(jugadores=tot, jug_bien_pct=round(100 * bien / tot, 1), jug_mal_pct=round(100 * mal / tot, 1),
               jug_sin_leer_pct=round(100 * nada / tot, 1))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epocas", type=int, default=8)
    ap.add_argument("--lote", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    import torch
    import torch.nn.functional as F
    import torchvision.transforms.v2 as T

    df = pd.read_csv(DATOS / "etiquetas.csv")
    tr, va, ev = (df[df.parte == p].reset_index(drop=True) for p in ("train", "val", "eval"))
    print(f"Recortes: train {len(tr)}, val {len(va)}, eval {len(ev)}. Cargando en memoria...", flush=True)
    x_tr, x_va = cargar(tr), cargar(va)
    cod = np.array([codificar(d) for d in tr.dorsal])
    y_dec, y_uni = torch.from_numpy(cod[:, 0]), torch.from_numpy(cod[:, 1])

    device = a.device if torch.cuda.is_available() else "cpu"
    red = crear_red(preentrenada=True).to(device)
    opt = torch.optim.AdamW(red.parameters(), lr=a.lr, weight_decay=1e-4)
    pasos = a.epocas * int(np.ceil(len(tr) / a.lote))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=pasos)
    escala = torch.amp.GradScaler(enabled=device == "cuda")
    aumento = T.Compose([T.RandomAffine(degrees=6, translate=(0.06, 0.06), scale=(0.9, 1.1)),
                         T.ColorJitter(0.4, 0.4, 0.4, 0.05), T.RandomGrayscale(0.1)])
    media = torch.tensor(MEDIA, device=device).view(1, 3, 1, 1)
    desv = torch.tensor(DESV, device=device).view(1, 3, 1, 1)

    mejor, historia = -1.0, []
    Path(MODELO_DORSALES).parent.mkdir(exist_ok=True)
    for ep in range(1, a.epocas + 1):
        red.train()
        t0, perdida, n = time.time(), 0.0, 0
        orden = np.random.permutation(len(tr))
        for i in range(0, len(orden), a.lote):
            ix = orden[i:i + a.lote]
            # BGR uint8 -> RGB [0, 1] -> aumento de datos -> normalización de ImageNet
            x = torch.from_numpy(np.ascontiguousarray(x_tr[ix][..., ::-1])).to(device)
            x = aumento(x.permute(0, 3, 1, 2).float() / 255.0)
            x = (x - media) / desv
            with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", enabled=device == "cuda"):
                d, u = red(x)
                loss = (F.cross_entropy(d, y_dec[ix].to(device), label_smoothing=0.1)
                        + F.cross_entropy(u, y_uni[ix].to(device), label_smoothing=0.1))
            opt.zero_grad(set_to_none=True)
            escala.scale(loss).backward()
            escala.step(opt); escala.update(); sched.step()
            perdida += float(loss) * len(ix); n += len(ix)
        r = medir(va, predecir(red, x_va, torch, device))
        r.update(epoca=ep, perdida=round(perdida / n, 4), segundos=round(time.time() - t0))
        historia.append(r)
        print(f"  época {ep}: pérdida {r['perdida']} · val: recorte {r['acierto_recorte_pct']} % "
              f"(legibles {r['legibles_pct']} %, {r['acierto_legibles_pct']} % bien) · "
              f"jugadores bien {r['jug_bien_pct']} % / mal {r['jug_mal_pct']} % ({r['segundos']} s)", flush=True)
        if r["jug_bien_pct"] - r["jug_mal_pct"] > mejor:
            mejor = r["jug_bien_pct"] - r["jug_mal_pct"]
            torch.save(red.state_dict(), MODELO_DORSALES)
    pd.DataFrame(historia).to_csv(DATOS / "historia.csv", index=False)
    print(f"\n✓ Mejor modelo en {MODELO_DORSALES}")

    if len(ev):
        red.load_state_dict(torch.load(MODELO_DORSALES, map_location=device, weights_only=True))
        r = medir(ev, predecir(red, cargar(ev), torch, device))
        print(f"  Eval (SNGS-116 a 125, cajas reales): jugadores bien {r['jug_bien_pct']} %, mal {r['jug_mal_pct']} %, "
              f"sin leer {r['jug_sin_leer_pct']} % · recortes legibles {r['legibles_pct']} % "
              f"({r['acierto_legibles_pct']} % bien)")
        pd.DataFrame([r]).to_csv(DATOS / "eval.csv", index=False)
    print("  Siguiente: python tools/evaluar_dorsales.py (con nuestras cajas y tracks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
