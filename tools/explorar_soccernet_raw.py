"""Buscar un vídeo largo de UNA sola cámara (sin cortes) en SoccerNet-Tracking RAW.

SoccerNet publica los vídeos de cámara única de SoccerNet-Tracking en Hugging Face
(SoccerNet/SoccerNet-Tracking-RAW-Video, un único single_camera_games_public.zip).
Este script NO descarga el zip entero: lo abre a distancia y solo baja lo que se pida.

    python tools/explorar_soccernet_raw.py                      # 1. qué hay y cuánto ocupa (no descarga nada)
    python tools/explorar_soccernet_raw.py --extraer NOMBRE      # 2. bajar SOLO ese archivo del zip
    python tools/explorar_soccernet_raw.py --cortar data/videos/X.mkv --desde_min 5 --minutos 10
                                                                # 3. quedarse con 10 minutos

⚠ Es material de SoccerNet (NDA/licencia): se queda en data/ (ignorado por git), nunca en el
  repositorio ni en las diapositivas. Si el dataset pide aceptar condiciones, acéptalas tú en la
  web de Hugging Face; la sesión de Hugging Face es la que ya usaste para SN-GSR-2025.
"""
import argparse
import shutil
import sys
import zipfile
from pathlib import Path

REPO = "SoccerNet/SoccerNet-Tracking-RAW-Video"
ZIP = "single_camera_games_public.zip"
DESTINO = Path("data/videos")


def _gb(n):
    return f"{n / 1e9:.2f} GB"


def abrir_zip():
    from huggingface_hub import HfApi, HfFileSystem
    try:
        info = list(HfApi().list_repo_tree(REPO, repo_type="dataset"))
    except Exception as e:
        print(f"✗ No se puede ver {REPO}: {type(e).__name__}: {e}")
        print(f"  Si es un dataset con acceso restringido: entra en https://huggingface.co/datasets/{REPO},")
        print("  lee las condiciones y, si las aceptas, pide acceso con tu cuenta. Luego vuelve a ejecutar esto.")
        sys.exit(1)
    print(f"Archivos en {REPO}:")
    for f in info:
        print(f"  {f.path:45s} {_gb(getattr(f, 'size', 0) or 0)}")
    fs = HfFileSystem()
    try:
        return zipfile.ZipFile(fs.open(f"datasets/{REPO}/{ZIP}", "rb", block_size=8 * 2**20))
    except Exception as e:      # GatedRepoError llega envuelto en BadZipFile
        causa = e.__context__ or e
        print(f"\n✗ Se ve la lista, pero no se puede leer el zip ({type(causa).__name__}).")
        print("  El dataset tiene acceso restringido. Hacen falta dos cosas:")
        print(f"  1. En https://huggingface.co/datasets/{REPO} lee las condiciones y, si las aceptas, pide acceso.")
        print("  2. Inicia sesión en este ordenador con tu cuenta:  hf auth login   (el token lo pegas tú).")
        sys.exit(1)


def explorar():
    z = abrir_zip()
    miembros = [i for i in z.infolist() if not i.is_dir()]
    cifrado = any(i.flag_bits & 0x1 for i in miembros)
    print(f"\nDentro de {ZIP}: {len(miembros)} archivos" + ("  (⚠ protegidos con contraseña)" if cifrado else ""))
    videos = [i for i in miembros if i.filename.lower().endswith((".mp4", ".mkv", ".avi", ".mov"))]
    for i in sorted(videos or miembros, key=lambda i: -i.file_size)[:40]:
        print(f"  {i.filename:70s} {_gb(i.file_size)}")
    if not videos:
        print("\n(No hay archivos de vídeo sueltos: arriba van los 40 archivos más grandes.)")
    print("\nPara bajar uno:  python tools/explorar_soccernet_raw.py --extraer \"NOMBRE\"")


def extraer(nombre):
    z = abrir_zip()
    info = z.getinfo(nombre)
    DESTINO.mkdir(parents=True, exist_ok=True)
    libre = shutil.disk_usage(DESTINO).free
    if info.file_size * 1.2 > libre:
        print(f"✗ Ocupa {_gb(info.file_size)} y solo hay {_gb(libre)} libres.")
        sys.exit(1)
    if info.flag_bits & 0x1:
        import getpass
        z.setpassword(getpass.getpass("Contraseña del zip (no se guarda): ").encode())
    destino = DESTINO / ("sn_raw_" + "_".join(Path(nombre).parts[-2:]))   # single_camera/9/2.mkv -> sn_raw_9_2.mkv
    print(f"Bajando {nombre} ({_gb(info.file_size)}) → {destino}")
    hecho = 0
    with z.open(info) as src, open(destino, "wb") as dst:
        while bloque := src.read(16 * 2**20):
            dst.write(bloque)
            hecho += len(bloque)
            print(f"\r  {100 * hecho / max(info.file_size, 1):5.1f} %", end="", flush=True)
    print(f"\n✓ Guardado en {destino}")


def cortar(video, desde_min, minutos):
    import cv2
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps / 60
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"{video}: {total:.1f} min · {w}x{h} · {fps:.0f} fps")
    destino = Path(video).with_name(f"{Path(video).stem}_{minutos:g}min.mp4")      # 1.0 -> "1min"
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(desde_min * 60 * fps))
    out = cv2.VideoWriter(str(destino), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    n = int(minutos * 60 * fps)
    for k in range(n):
        ok, frame = cap.read()
        if not ok:
            break
        out.write(frame)
        if k % int(30 * fps) == 0:
            print(f"\r  {100 * k / n:5.1f} %", end="", flush=True)
    out.release()
    print(f"\n✓ {destino}  (procésalo con: python main.py --video {destino.as_posix()} --desde video --hasta equipos --rapido)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extraer", help="ruta de un archivo DENTRO del zip (cópiala de la lista)")
    ap.add_argument("--cortar", help="vídeo ya bajado del que quedarse con un trozo")
    ap.add_argument("--desde_min", type=float, default=0)
    ap.add_argument("--minutos", type=float, default=10)
    a = ap.parse_args()
    if a.cortar:
        cortar(a.cortar, a.desde_min, a.minutos)
    elif a.extraer:
        extraer(a.extraer)
    else:
        explorar()


if __name__ == "__main__":
    main()
