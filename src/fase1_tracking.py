"""Fase 1: elegir al jugador y no perderlo (tarea #9).

Responsable: Serdan1

El tracker (McByte por defecto; antes ByteTrack) solo mira POSICIONES: si dos jugadores se cruzan y uno
tapa al otro, puede intercambiarles el número (lo vimos en 2e57b9_0.mp4 con
el delantero 7 y el defensa 21). Para evitarlo usamos el mismo método que la
práctica de Face Recognition, pero con el cuerpo entero en lugar de la cara
(en un plano general la cara ocupa unos pocos píxeles):

1. Huella de apariencia (embedding) de cada recorte de jugador:
   - ResNet-18 preentrenada en ImageNet como extractor fijo (Tema 5): sin la
     última capa, en eval() y con no_grad() -> 512 valores.
   - Histograma de color del torso (HSV): los jugadores miden ~20 x 50 píxeles
     y ResNet sola apenas distingue el blanco del oscuro; el color de la
     camiseta sí. Comprobado en el cruce del 7 y el 21: distancia a la
     galería 0,65 (delantero) frente a 0,66 (defensa) solo con ResNet, y
     0,64 frente a 0,93 con ResNet + color.
   Las dos partes se normalizan y se concatenan.
2. Galería: al elegir al jugador se guardan varios embeddings suyos.
3. En cada fotograma se confía en el tracker mientras no haya conflicto. La
   apariencia decide solo cuando otro jugador está pegado al nuestro (posible
   cambio de número) o cuando su número desaparece. A esa distancia y
   resolución dos compañeros con la misma camiseta son indistinguibles, pero
   un rival no. Si ningún candidato baja del umbral tau, la respuesta es
   "desconocido": mejor no dar posición que dar la de otro.
4. tau se elige como en la práctica: barriendo umbrales y minimizando la
   media de FAR (falsas aceptaciones) y FRR (falsos rechazos).
"""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

MEDIA_IMAGENET = np.array([0.485, 0.456, 0.406], np.float32)
STD_IMAGENET = np.array([0.229, 0.224, 0.225], np.float32)
ALTO, ANCHO = 224, 112          # recortes de jugador: más altos que anchos


# --------------------------------------------------------------- 1. extractor
class ExtractorApariencia:
    """ResNet-18 de ImageNet como extractor fijo de embeddings (Tema 5)."""

    def __init__(self, device="cuda", pesos=None):
        import torch
        import torchvision
        self.torch = torch
        self.device = device
        if pesos:   # ruta a un .pth local (por si no hay internet)
            modelo = torchvision.models.resnet18()
            modelo.load_state_dict(torch.load(pesos, map_location="cpu"))
        else:
            modelo = torchvision.models.resnet18(weights="IMAGENET1K_V1")
        modelo.fc = torch.nn.Identity()   # quitar el clasificador -> vector de 512
        self.modelo = modelo.eval().to(device)

    def __call__(self, recortes_rgb: list[np.ndarray], lote: int = 64) -> np.ndarray:
        """Lista de recortes RGB (uint8) -> (N, 512) embeddings de norma 1."""
        torch = self.torch
        if len(recortes_rgb) == 0:
            return np.empty((0, 512), np.float32)
        salida = []
        for i in range(0, len(recortes_rgb), lote):
            x = np.stack([cv2.resize(r, (ANCHO, ALTO)) for r in recortes_rgb[i:i + lote]])
            x = (x.astype(np.float32) / 255.0 - MEDIA_IMAGENET) / STD_IMAGENET
            x = torch.from_numpy(x).permute(0, 3, 1, 2).to(self.device)
            with torch.no_grad():
                e = self.modelo(x)
                e = torch.nn.functional.normalize(e, dim=1)
            salida.append(e.cpu().numpy())
        return np.concatenate(salida)


def recortar(frame_bgr: np.ndarray, x1, y1, x2, y2, margen: float = 0.0) -> np.ndarray:
    """Recorte RGB de un jugador (OpenCV lee en BGR: se convierte aquí)."""
    h, w = frame_bgr.shape[:2]
    dx, dy = (x2 - x1) * margen, (y2 - y1) * margen
    x1, x2 = int(max(0, x1 - dx)), int(min(w, x2 + dx))
    y1, y2 = int(max(0, y1 - dy)), int(min(h, y2 + dy))
    return cv2.cvtColor(frame_bgr[y1:max(y2, y1 + 1), x1:max(x2, x1 + 1)], cv2.COLOR_BGR2RGB)


# Cómo se mide el color del torso (128 valores en todos los modos):
#   hsv      histograma HSV 8 x 4 x 4 (el original). El brillo V pesa mucho: con sol y sombra en el mismo
#            campo, K-Means separa sol/sombra en vez de equipos (partido 3: 53 % de acierto).
#   hs       solo tono y saturación (16 x 8). Inmune al brillo, pero no distingue negro de blanco.
#   vonkries corrige la luz del recorte con el color del césped junto a los pies (como si todo estuviera
#            bajo la misma luz) y después HSV 8 x 4 x 4. Mantiene el brillo y quita el efecto sol/sombra.
# Elegido con tools/comparar_color_equipos.py en los 4 partidos de decidir, criterio fijado antes (mejor
# acierto en el PEOR partido): hs 92,5 % frente a hsv 86,2 % y vonkries 81,7 % (bitácora E19, D24).
# Límite conocido de hs: no distinguiría un equipo de negro de uno de blanco (no pasa en esos partidos).
COLOR_MODO = "hs"
COLOR_MODOS = ("hsv", "hs", "vonkries")
CESPED_REF = np.array([60, 140, 60], np.float32)      # BGR de un césped "medio" de referencia


def _hist(hsv, canales, bins, rangos, mascara=None):
    hist = cv2.calcHist([hsv], canales, mascara, bins, rangos).ravel()
    hist = np.sqrt(hist / max(hist.sum(), 1))          # raíz: compara mejor histogramas
    return (hist / (np.linalg.norm(hist) + 1e-9)).astype(np.float32)


def color_cesped(frame_bgr: np.ndarray, x1, y1, x2, y2) -> np.ndarray | None:
    """Color medio (BGR) del césped junto a los pies de la caja, o None si no se ve césped."""
    H, W = frame_bgr.shape[:2]
    w = x2 - x1
    anillo = frame_bgr[max(0, y2 - 5):min(H, y2 + 8), max(0, x1 - w):min(W, x2 + w)].reshape(-1, 3)
    if len(anillo) == 0:
        return None
    hsv = cv2.cvtColor(anillo.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    verde = anillo[(hsv[:, 0] > 25) & (hsv[:, 0] < 95) & (hsv[:, 1] > 40)]
    return np.median(verde, 0).astype(np.float32) if len(verde) > 5 else None


def color_torso(frame_bgr: np.ndarray, x1, y1, x2, y2, modo: str | None = None) -> np.ndarray:
    """Histograma de color (128 valores, norma 1) de la zona del torso. Ver COLOR_MODO."""
    modo = modo or COLOR_MODO
    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
    h, w = y2 - y1, x2 - x1
    zona = frame_bgr[y1 + int(.15 * h):y1 + int(.55 * h), x1 + int(.15 * w):max(x2 - int(.15 * w), x1 + int(.15 * w) + 1)]
    if zona.size == 0:
        return np.zeros(128, np.float32)
    if modo == "hs":
        return _hist(cv2.cvtColor(zona, cv2.COLOR_BGR2HSV), [0, 1], [16, 8], [0, 180, 0, 256])
    if modo == "vonkries":
        cesped = color_cesped(frame_bgr, x1, y1, x2, y2)
        if cesped is not None:
            zona = np.clip(zona.astype(np.float32) * (CESPED_REF / np.clip(cesped, 1, None)), 0, 255).astype(np.uint8)
    elif modo != "hsv":
        raise ValueError(f"modo de color desconocido: {modo}")
    return _hist(cv2.cvtColor(zona, cv2.COLOR_BGR2HSV), [0, 1, 2], [8, 4, 4], [0, 180, 0, 256, 0, 256])


def calcular_embeddings(video, todos: pd.DataFrame, extractor,
                        con_color: bool = True, progreso: bool = True) -> np.ndarray:
    """Huella de cada fila de posiciones_todos.csv (necesita las columnas x1, y1, x2, y2).

    Devuelve (len(todos), D + 128) = red (D: 512 con ResNet-18 u OSNet) + color del
    torso (128), en el mismo orden que las filas, con norma 1. Con con_color=False,
    solo la red. `video` puede ser un .mp4 o una carpeta de jpg (SoccerNet).
    `extractor`: ExtractorApariencia o uno de src/reid_modelos.crear_extractor().
    Sirve para la re-identificación (#9) y para separar equipos (#10).
    """
    from .dorsales import fotogramas
    if not {"x1", "y1", "x2", "y2"} <= set(todos.columns):
        raise ValueError("posiciones_todos.csv no tiene las cajas: vuelve a ejecutar procesar_video")
    dim = getattr(extractor, "dim", 512)
    # float16: la mitad de memoria (15 min de vídeo ~ 500.000 huellas); de sobra para comparar distancias
    embs = np.zeros((len(todos), dim + 128 if con_color else dim), np.float16)
    por_frame = todos.reset_index(drop=True).groupby("frame").indices
    frames = sorted(por_frame)
    for k, (f, frame) in enumerate(fotogramas(video, frames)):
        filas = por_frame[f]
        cajas = todos.iloc[filas][["x1", "y1", "x2", "y2"]].to_numpy()
        if hasattr(extractor, "de_cajas"):
            e = extractor.de_cajas(frame, cajas)
        else:
            e = extractor([recortar(frame, *c) for c in cajas])
        if con_color:
            col = np.stack([color_torso(frame, *c) for c in cajas])
            e = np.hstack([e, col]) / np.sqrt(2)       # las dos partes pesan lo mismo
        embs[filas] = e
        if progreso and k % 100 == 0:
            print(f"  embeddings: fotograma {k}/{len(frames)}", flush=True)
    return embs


# --------------------------------------------------------------- 2. elegir al jugador
def elegir_jugador_con_clic(video, todos: pd.DataFrame, frame: int | None = None) -> int:
    """Abre una ventana con el fotograma y devuelve el track_id del jugador elegido.

    Clic sobre el jugador (se marca en verde; se puede cambiar con otro clic),
    después Enter o espacio para confirmar. Esc o cerrar la ventana cancela.
    Por defecto se usa, de los primeros 2 s, el fotograma con más jugadores.
    """
    if frame is None:
        inicio = todos[todos.frame < todos.frame.min() + 50]
        frame = int(inicio.groupby("frame").size().idxmax())
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
    ok, base = cap.read(); cap.release()
    if not ok:
        raise ValueError(f"No se pudo leer el fotograma {frame}")
    filas = todos[todos.frame == frame].reset_index(drop=True)
    for _, r in filas.iterrows():
        cv2.rectangle(base, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), (255, 255, 255), 2)
        cv2.putText(base, str(r.track_id), (int(r.x1), int(r.y1) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.rectangle(base, (0, 0), (base.shape[1], 50), (0, 0, 0), -1)
    cv2.putText(base, f"Fotograma {frame}: clic sobre el jugador, luego ENTER para confirmar (ESC cancela)",
                (15, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    img = base.copy()
    elegido = {}
    titulo = "Elegir jugador"

    def clic(evento, x, y, *_):
        nonlocal img
        if evento != cv2.EVENT_LBUTTONDOWN or filas.empty:
            return
        # la caja que contiene el clic o, si no, la más cercana (los jugadores son pequeños)
        cx, cy = (filas.x1 + filas.x2) / 2, (filas.y1 + filas.y2) / 2
        dentro = (filas.x1 <= x) & (x <= filas.x2) & (filas.y1 <= y) & (y <= filas.y2)
        dist = np.hypot(cx - x, cy - y)
        k = int(dist[dentro].idxmin()) if dentro.any() else int(dist.idxmin())
        if not dentro.any() and dist[k] > 60:
            return
        r = filas.loc[k]
        elegido["id"] = int(r.track_id)
        img = base.copy()
        cv2.rectangle(img, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), (0, 255, 0), 4)
        cv2.putText(img, f"Elegido: {r.track_id} (ENTER para confirmar)", (int(r.x1), int(r.y2) + 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.namedWindow(titulo, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(titulo, 1280, 720)
    cv2.setWindowProperty(titulo, cv2.WND_PROP_TOPMOST, 1)    # delante de VS Code
    cv2.setMouseCallback(titulo, clic)
    print("  Se ha abierto una ventana: haz clic sobre el jugador y pulsa ENTER.", flush=True)
    confirmado = False
    while True:
        cv2.imshow(titulo, img)
        tecla = cv2.waitKey(30) & 0xFF
        if tecla in (13, 32) and "id" in elegido:          # Enter o espacio
            confirmado = True
            break
        if tecla == 27 or cv2.getWindowProperty(titulo, cv2.WND_PROP_VISIBLE) < 1:   # Esc o cerrar
            break
    cv2.destroyAllWindows()
    if not confirmado:
        raise ValueError("No se ha elegido ningún jugador")
    return elegido["id"]


# --------------------------------------------------------------- 3. seguirlo
def seguir_jugador(todos: pd.DataFrame, embs: np.ndarray, track_id: int, tau: float,
                   frame_inicio: int | None = None, n_galeria: int = 5, sep_galeria: int = 5,
                   vel_max_ms: float = 10.0, margen_m: float = 3.0, radio_conflicto_m: float = 2.0,
                   fps: float = 25.0, margen_cambio: float = 0.3,
                   max_hueco_s: float | None = 0.5, dorsales: dict | None = None,
                   confiar_tracker: bool = False, equipo_track: dict | None = None) -> pd.DataFrame:
    """Sigue a UN jugador fotograma a fotograma usando su galería de apariencia.

    - Galería: huellas de los primeros `n_galeria` fotogramas del track elegido,
      separados `sep_galeria` fotogramas (posturas distintas).
    - Candidatos: jugadores a menos de vel_max * tiempo + margen metros de su
      última posición conocida (nadie corre a más de ~10 m/s).
    - Si su número sigue ahí, sin nadie a menos de `radio_conflicto_m` y con
      d <= tau: se mantiene (confiamos en el tracker).
    - Si hay otro jugador pegado (posible cambio de número): solo se cambia de
      número si el otro es CLARAMENTE más parecido (por `margen_cambio`). Con
      un rival (otra camiseta) la diferencia es grande (0,64 frente a 0,93 en
      el cruce del 7 y el 21); con un compañero es casi nula y cambiar sería
      tirar una moneda: en SoccerNet era la causa de la mitad de los errores.
    - Si su número ha desaparecido: gana el candidato más parecido, si d <= tau.
      Si lleva perdido más de `max_hueco_s` no se recupera (modo prudente):
      en 10 clips de SoccerNet la posición de otro jugador baja del 37,6 % al
      4,3 % con casi la misma cobertura correcta (36 %). Con un compañero de
      la misma camiseta, esperar y no dar dato es mejor que dar el de otro.
      En 2e57b9_0 el cruce del 7 y el 21 se sigue corrigiendo (fotograma 293).
      Valores elegidos con SNGS-116..125: el test limpio son los demás clips.
    - Si ninguno baja de tau: "desconocido" en ese fotograma.
    - Con confiar_tracker=True, si su número sigue ahí y nadie está pegado a él se
      mantiene aunque su huella de ese fotograma pase de tau (postura rara, borroso):
      el tracker solo casi nunca se equivoca en ese caso (2,1 % en SoccerNet).
    - Al recuperarlo tras perder su número, NO valen los números que estuvieron
      en la imagen a la vez que él: son otras personas. Sin esta regla, en
      SoccerNet (cámara cerrada, números que se pierden a menudo) el seguidor
      cogía a un compañero con la misma camiseta en el mismo fotograma en que
      el jugador perdía su número, antes de que el tracker le diera uno nuevo.

    - Con `dorsales` ({track_id: dorsal}, de src.dorsales.dorsales_por_track):
      * un track con un dorsal leído DISTINTO al del jugador nunca se acepta;
      * un track con SU dorsal se acepta aunque lleve mucho tiempo perdido o haya
        habido un corte de cámara (la apariencia sola no basta para eso). Es lo
        que permite seguirlo en un vídeo largo.
      El dorsal del jugador es el leído en el track elegido al principio.

    - Con `equipo_track` ({track_id: equipo}, opción experimental --recuperar): al
      recuperarlo tras perder su número solo valen jugadores de SU equipo.

    Devuelve una fila por fotograma: frame, t_s, track_id seguido (o -1),
    x_m, y_m, valido, distancia a la galería, si hubo cambio de número, si
    hubo conflicto y si se recuperó por el dorsal.
    """
    todos = todos.reset_index(drop=True)
    propio = todos[todos.track_id == track_id]
    if frame_inicio is not None:
        propio = propio[propio.frame >= frame_inicio]
    idx_gal = propio.index[::sep_galeria][:n_galeria]
    if len(idx_gal) == 0:
        raise ValueError(f"El track {track_id} no aparece")
    galeria = embs[idx_gal].astype(np.float32)

    def dist_galeria(ix):
        return np.linalg.norm(embs[ix].astype(np.float32)[:, None, :] - galeria[None, :, :], axis=2).min(axis=1)

    dorsales = {int(k): int(v) for k, v in (dorsales or {}).items() if v is not None and not pd.isna(v)}
    mi_dorsal = dorsales.get(int(track_id))

    def dorsal_de(ids):
        return np.array([dorsales.get(int(i), -1) for i in ids])

    equipo_track = equipo_track or {}
    mi_equipo = equipo_track.get(int(track_id))

    actual, ultima_pos, ultimo_frame = track_id, None, None
    a_la_vez = set()          # números que han coincidido en la imagen con el jugador
    filas = []
    for f, grupo in todos[todos.frame >= propio.frame.min()].groupby("frame"):
        t_s = grupo.t_s.iloc[0]
        cand = grupo[grupo.valido == 1]
        if ultima_pos is not None and len(cand):
            radio = vel_max_ms * (f - ultimo_frame) / fps + margen_m
            cand = cand[np.hypot(cand.x_m - ultima_pos[0], cand.y_m - ultima_pos[1]) <= radio]
        elegido, d_elegido, cambio, conflicto, por_dorsal, sigue = None, np.nan, False, False, False, False
        d_segundo = np.nan        # al recuperarlo: distancia del segundo candidato (cuanto más lejos, más claro)
        if len(cand) and mi_dorsal is not None:
            dd = dorsal_de(cand.track_id)
            cand = cand[(dd == -1) | (dd == mi_dorsal) | (cand.track_id.to_numpy() == actual)]
        if len(cand):
            d = dist_galeria(cand.index.to_numpy())
            ids = cand.track_id.to_numpy()
            suyo = (dorsal_de(ids) == mi_dorsal) if mi_dorsal is not None else np.zeros(len(ids), bool)
            mio = np.flatnonzero(ids == actual)
            if len(mio):
                m = mio[0]
                cerca = np.hypot(cand.x_m - cand.x_m.iloc[m], cand.y_m - cand.y_m.iloc[m]).to_numpy()
                grupo_conf = np.flatnonzero(cerca <= radio_conflicto_m)   # incluye al propio
                conflicto = len(grupo_conf) > 1
                k = m
                sigue = confiar_tracker and not conflicto
                if conflicto:
                    mejor = grupo_conf[np.argmin(d[grupo_conf])]
                    if d[mejor] < d[m] - margen_cambio:
                        k = mejor
            else:
                libres = ~np.isin(ids, list(a_la_vez))
                if mi_equipo is not None:
                    eq_c = np.array([equipo_track.get(int(i)) for i in ids], dtype=object)
                    libres &= (eq_c == mi_equipo) | (eq_c == None)  # noqa: E711
                con_dorsal = np.flatnonzero(libres & suyo)
                if len(con_dorsal):     # su dorsal: se recupera aunque haya pasado tiempo o un corte
                    k = int(con_dorsal[np.argmin(d[con_dorsal])])
                    por_dorsal = True
                elif max_hueco_s is not None and ultimo_frame is not None and (f - ultimo_frame) > max_hueco_s * fps:
                    k = None          # perdido demasiado tiempo: mejor sin dato que el de otro
                else:
                    libres = np.flatnonzero(libres)
                    k = int(libres[np.argmin(d[libres])]) if len(libres) else None
                    if len(libres) > 1:
                        d_segundo = float(np.sort(d[libres])[1])
            if k is not None and (d[k] <= tau or suyo[k] or sigue):   # con su dorsal no hace falta parecerse
                elegido, d_elegido = cand.iloc[k], float(d[k])
                cambio = int(elegido.track_id) != actual
                actual = int(elegido.track_id)
            elif k is not None:
                d_elegido = float(d[k])
        if elegido is not None:
            a_la_vez.update(int(t) for t in grupo.track_id if int(t) != actual)
            hueco_s = (f - ultimo_frame) / fps if ultimo_frame is not None else 0.0
            ultima_pos, ultimo_frame = (elegido.x_m, elegido.y_m), f
            filas.append(dict(frame=f, t_s=t_s, track_id=actual, x_m=elegido.x_m, y_m=elegido.y_m,
                              valido=1, distancia=round(d_elegido, 4), cambio_id=int(cambio),
                              conflicto=int(conflicto), por_dorsal=int(por_dorsal),
                              hueco_s=round(hueco_s, 2),
                              d_segundo=round(d_segundo, 4) if np.isfinite(d_segundo) else np.nan))
        else:
            filas.append(dict(frame=f, t_s=t_s, track_id=-1, x_m=np.nan, y_m=np.nan, valido=0,
                              distancia=round(d_elegido, 4) if np.isfinite(d_elegido) else np.nan,
                              cambio_id=0, conflicto=int(conflicto), por_dorsal=0))
    return pd.DataFrame(filas)


# --------------------------------------------------------------- 4. elegir tau
def calibrar_umbral(d_mismo: np.ndarray, d_otro: np.ndarray, n: int = 400):
    """Como en la práctica de Face Recognition: barrer umbrales y elegir el que
    minimiza la media de FAR y FRR.

    d_mismo : distancias a la galería de recortes del MISMO jugador (deben aceptarse).
    d_otro  : distancias de OTROS jugadores (deben rechazarse).
    Devuelve (tau, tabla con FAR y FRR para cada umbral).
    """
    d_mismo, d_otro = np.asarray(d_mismo), np.asarray(d_otro)
    umbrales = np.linspace(0, max(d_mismo.max(), d_otro.max()), n)
    far = np.array([(d_otro <= u).mean() for u in umbrales])    # otros aceptados por error
    frr = np.array([(d_mismo > u).mean() for u in umbrales])    # él rechazado por error
    tabla = pd.DataFrame({"tau": umbrales, "FAR": far, "FRR": frr, "media": (far + frr) / 2})
    # Si varios umbrales empatan en el mínimo, el del centro: deja margen a ambos lados
    mejores = tabla.tau[np.isclose(tabla.media, tabla.media.min())]
    return float(mejores.iloc[len(mejores) // 2]), tabla
