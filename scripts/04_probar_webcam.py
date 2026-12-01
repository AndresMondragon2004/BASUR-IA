"""
04_probar_webcam.py — Proyecto BASUR-IA
Prueba en vivo el modelo entrenado (best.pt o best.onnx) usando la webcam de tu PC.
Incluye control de brillo/gamma, filtro anti-brillo (CLAHE) y Top-3 en pantalla.

Controles en vivo:
  - / +   : Bajar / subir brillo (correccion gamma, ideal si la webcam quema los blancos)
  e / E   : Bajar / subir exposicion fisica de la webcam (si tu camara lo soporta)
  c       : Activar / desactivar filtro anti-brillo (CLAHE)
  espacio : Guardar captura del recuadro central para diagnosticar o reentrenar
  q       : Salir
"""

import json
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
MODELOS_DIR = ROOT / "modelos"
MAPEO_PATH = ROOT / "datasets" / "04_procesado" / "mapeo_botes.json"
CAPTURAS_DIR = ROOT / "datasets" / "03_raw_propio" / "_capturas_webcam"

UMBRAL_CONFIANZA = 0.65

COLORES_BOTE = {
    "PET": (255, 180, 0),         # Azul claro (BGR)
    "Latas": (180, 180, 180),     # Gris metalico
    "Papel": (230, 140, 40),      # Azul
    "Organica": (60, 180, 60),    # Verde
    "Inorganica": (50, 120, 230), # Naranja
    "Otros": (60, 60, 220),       # Rojo
}


def find_model() -> Path:
    for name in ("best.pt", "best.onnx"):
        p = MODELOS_DIR / name
        if p.exists():
            return p
    raise FileNotFoundError(
        f"No encontre best.pt ni best.onnx en {MODELOS_DIR}. "
        "Descargalo desde Google Drive y copialo ahi."
    )


def apply_gamma(img: np.ndarray, gamma: float) -> np.ndarray:
    if abs(gamma - 1.0) < 0.02:
        return img
    table = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)], dtype="uint8")
    return cv2.LUT(img, table)


def apply_antiglare_clahe(img: np.ndarray) -> np.ndarray:
    """Reduce reflejos quemados y realza textura local en papel/PET usando LAB+CLAHE."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    merged = cv2.merge((l_eq, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def main():
    model_path = find_model()
    with open(MAPEO_PATH, "r", encoding="utf-8") as f:
        mapeo_botes = json.load(f)

    print(f"Cargando modelo: {model_path.name} ...")
    model = YOLO(str(model_path), task="classify")

    # CAP_DSHOW en Windows suele permitir ajustar exposicion manual mejor que el backend default
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("No se pudo abrir la webcam (indice 0).")

    gamma = 1.25          # >1.0 oscurece un poco para evitar blancos quemados
    use_clahe = True      # Filtro anti-brillo activado por defecto
    exposure = -6.0       # Valor tipico inicial en Windows DirectShow

    print("Controles: [-/+] brillo gamma | [e/E] exposicion | [c] anti-brillo | [espacio] guardar foto | [q] salir")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        h, w = frame.shape[:2]
        side = int(min(h, w) * 0.72)
        x1 = (w - side) // 2
        y1 = (h - side) // 2
        roi = frame[y1 : y1 + side, x1 : x1 + side]

        # Aplicar correccion de brillo/anti-brillo al ROI que ve la IA
        roi_proc = apply_gamma(roi, gamma)
        if use_clahe:
            roi_proc = apply_antiglare_clahe(roi_proc)

        # Mostrar el ROI ya corregido dentro del recuadro para ver exactamente lo que ve la IA
        frame[y1 : y1 + side, x1 : x1 + side] = roi_proc

        t0 = time.perf_counter()
        res = model.predict(roi_proc, imgsz=224, verbose=False)[0]
        ms = (time.perf_counter() - t0) * 1000.0

        top5_idx = res.probs.top5[:3]
        top5_conf = res.probs.top5conf[:3]
        subclase = res.names[int(top5_idx[0])]
        conf = float(top5_conf[0])

        if conf < UMBRAL_CONFIANZA:
            bote = "Otros"
            etiqueta_extra = " (Baja conf.)"
        else:
            bote = mapeo_botes.get(subclase, "Otros")
            etiqueta_extra = ""

        color = COLORES_BOTE.get(bote, (255, 255, 255))

        # Banner superior
        cv2.rectangle(frame, (x1, y1), (x1 + side, y1 + side), color, 3)
        cv2.rectangle(frame, (0, 0), (w, 108), (22, 22, 22), -1)
        cv2.putText(frame, f"BOTE: {bote.upper()}{etiqueta_extra}", (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.95, color, 2)
        cv2.putText(
            frame,
            f"1) {subclase} ({conf*100:.1f}%) | {ms:.0f}ms | Gamma:{gamma:.2f} | AntiBrillo:{'ON' if use_clahe else 'OFF'}",
            (12, 62),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (235, 235, 235),
            1,
        )
        top23 = "  ".join(f"{i+1}) {res.names[int(top5_idx[i])]} {float(top5_conf[i])*100:.0f}%" for i in range(1, min(3, len(top5_idx))))
        cv2.putText(frame, f"Tambien: {top23}", (12, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 180, 180), 1)
        cv2.putText(frame, "[-/+] Brillo  [e/E] Expos  [c] AntiBrillo  [ESP] Capturar  [q] Salir", (12, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (220, 220, 220), 1)

        cv2.imshow("BASUR-IA - Prueba en Vivo", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key in (ord("-"), ord("_")):
            gamma = min(3.0, gamma + 0.15)  # Mas oscuro
        elif key in (ord("+"), ord("=")):
            gamma = max(0.3, gamma - 0.15)  # Mas claro
        elif key == ord("c"):
            use_clahe = not use_clahe
        elif key == ord("e"):
            exposure = max(-13.0, exposure - 1.0)
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
            cap.set(cv2.CAP_PROP_EXPOSURE, exposure)
        elif key == ord("E"):
            exposure = min(-1.0, exposure + 1.0)
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
            cap.set(cv2.CAP_PROP_EXPOSURE, exposure)
        elif key == ord(" "):
            CAPTURAS_DIR.mkdir(parents=True, exist_ok=True)
            fname = CAPTURAS_DIR / f"cap_{int(time.time())}_{subclase}.jpg"
            cv2.imwrite(str(fname), roi_proc)
            print(f"Captura guardada: {fname}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
