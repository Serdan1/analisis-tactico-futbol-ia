"""Comprueba en unos segundos que un vídeo nuevo se puede procesar (p. ej. el que trae el profesor).

No usa la GPU ni modelos: solo abre el vídeo con OpenCV, lo lee entero y dice si algo va a fallar
antes de lanzar main.py.

    python tools/comprobar_video.py --video data/clips/profesor.mp4
"""
import argparse
import sys
import time
from pathlib import Path

import cv2

# lo que esperamos (como el clip de desarrollo 2e57b9_0)
ANCHO, ALTO, FPS = 1920, 1080, 25
SEG_POR_SEG_DE_VIDEO = 153 / 30  # fases 1-3 con --rapido en la RTX 3050 Ti (E25)


def comprobar(ruta: Path) -> list[str]:
    problemas = []
    if not ruta.exists():
        return [f"No existe {ruta}"]
    if " " in ruta.name or not ruta.name.isascii():
        problemas.append(f"El nombre «{ruta.name}» tiene espacios o tildes: cámbialo a algo como profesor.mp4")

    cap = cv2.VideoCapture(str(ruta))
    if not cap.isOpened():
        return problemas + ["OpenCV no puede abrir el vídeo (¿códec H.265/HEVC?). "
                            "Conviértelo: ffmpeg -i entrada -c:v libx264 -crf 18 profesor.mp4"]
    codigo = int(cap.get(cv2.CAP_PROP_FOURCC))
    codec = "".join(chr((codigo >> 8 * i) & 0xFF) for i in range(4)).strip("\x00") or "?"
    ancho, alto = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    t0, leidos = time.time(), 0
    while True:
        ok, _ = cap.read()
        if not ok:
            break
        leidos += 1
    cap.release()

    dur = leidos / fps if fps else 0
    print(f"Vídeo:        {ruta}")
    print(f"Códec:        {codec}")
    print(f"Tamaño:       {ancho} x {alto}")
    print(f"Fotogramas/s: {fps:.2f}")
    print(f"Fotogramas:   {leidos} leídos de {total} anunciados ({dur:.1f} s), lectura en {time.time() - t0:.1f} s")
    print(f"Parte lenta estimada (--hasta equipos --rapido): ~{dur * SEG_POR_SEG_DE_VIDEO / 60:.1f} min")

    if leidos == 0:
        problemas.append("No se ha podido leer ningún fotograma")
    elif total and leidos < 0.98 * total:
        problemas.append(f"Solo se leen {leidos} de {total} fotogramas: el vídeo puede estar dañado")
    if (ancho, alto) != (ANCHO, ALTO):
        problemas.append(f"Tamaño {ancho}x{alto} distinto de {ANCHO}x{ALTO}: funciona, pero no es lo probado")
    if abs(fps - FPS) > 0.5:
        problemas.append(f"{fps:.2f} fotogramas/s en vez de {FPS}: funciona, pero no es lo probado")
    return problemas


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    problemas = comprobar(Path(ap.parse_args().video))
    if problemas:
        print("\n⚠ Revisa antes de lanzar main.py:")
        for p in problemas:
            print("  -", p)
        sys.exit(1)
    print("\n✓ Listo para: python main.py --video <vídeo> --desde video --hasta equipos --rapido")


if __name__ == "__main__":
    main()
