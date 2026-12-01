"""
05_demo_arduino.py — Proyecto BASUR-IA
Conecta la webcam + modelo YOLO11s-cls + Arduino Uno por USB Serial.

Flujo:
  1. Disparo automatico cuando el sensor IR del Arduino envia 'OBJETO',
     O disparo manual presionando [ENTER] o [ESPACIO].
  2. Toma 3 frames seguidos (~0.25 s) y decide el bote por votacion de mayoria
     (si la confianza promedio < 65% -> envia a Bote 6 'Otros').
  3. Envia el numero de bote ('1'..'6') al Arduino para mover los servos.
  4. Registra cada clasificacion en docs/registro_clasificaciones.csv.

Uso:
  python scripts/05_demo_arduino.py
  python scripts/05_demo_arduino.py --port COM3
  python scripts/05_demo_arduino.py --simular   (sin Arduino conectado)
"""

import argparse
import csv
import json
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import serial
import serial.tools.list_ports
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
MODELOS_DIR = ROOT / "modelos"
MAPEO_PATH = ROOT / "datasets" / "04_procesado" / "mapeo_botes.json"
CSV_LOG_PATH = ROOT / "docs" / "registro_clasificaciones.csv"

UMBRAL_CONFIANZA = 0.65
VOTOS_FRAMES = 3

BOTE_A_ID = {
    "PET": 1,
    "Latas": 2,
    "Papel": 3,
    "Organica": 4,
    "Inorganica": 5,
    "Otros": 6,
}

COLORES_BOTE = {
    "PET": (255, 180, 0),
    "Latas": (180, 180, 180),
    "Papel": (230, 140, 40),
    "Organica": (60, 180, 60),
    "Inorganica": (50, 120, 230),
    "Otros": (60, 60, 220),
}


def find_model() -> Path:
    for name in ("best.pt", "best.onnx"):
        p = MODELOS_DIR / name
        if p.exists():
            return p
    raise FileNotFoundError(f"No encontre best.pt ni best.onnx en {MODELOS_DIR}")


def auto_find_arduino_port() -> str | None:
    ports = list(serial.tools.list_ports.comports())
    for p in ports:
        desc = (p.description or "").lower()
        if any(k in desc for k in ("arduino", "ch340", "cp210", "usb serial", "usb-serial")):
            return p.device
    return ports[0].device if ports else None


def apply_gamma(img: np.ndarray, gamma: float) -> np.ndarray:
    if abs(gamma - 1.0) < 0.02:
        return img
    table = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)], dtype="uint8")
    return cv2.LUT(img, table)


def apply_antiglare_clahe(img: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    return cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


def log_classification(subclase: str, bote: str, conf: float, ms: float) -> None:
    CSV_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    is_new = not CSV_LOG_PATH.exists()
    with open(CSV_LOG_PATH, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if is_new:
            w.writerow(["timestamp", "subclase", "bote", "confianza", "ms"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), subclase, bote, f"{conf:.4f}", f"{ms:.1f}"])


def classify_with_voting(cap, model, mapeo_botes, gamma, use_clahe, n_votes=VOTOS_FRAMES):
    """Toma n_votes frames y decide por votacion de mayoria."""
    votos_bote = []
    votos_sub = []
    confs = []
    t_total = 0.0

    for _ in range(n_votes):
        ok, frame = cap.read()
        if not ok:
            continue
        h, w = frame.shape[:2]
        side = int(min(h, w) * 0.72)
        x1, y1 = (w - side) // 2, (h - side) // 2
        roi = apply_gamma(frame[y1 : y1 + side, x1 : x1 + side], gamma)
        if use_clahe:
            roi = apply_antiglare_clahe(roi)

        t0 = time.perf_counter()
        res = model.predict(roi, imgsz=224, verbose=False)[0]
        t_total += (time.perf_counter() - t0) * 1000.0

        idx = int(res.probs.top1)
        conf = float(res.probs.top1conf)
        sub = res.names[idx]
        bote = "Otros" if conf < UMBRAL_CONFIANZA else mapeo_botes.get(sub, "Otros")

        votos_bote.append(bote)
        votos_sub.append(sub)
        confs.append(conf)
        time.sleep(0.06)

    if not votos_bote:
        return "Otros", "desconocido", 0.0, 0.0

    bote_ganador = Counter(votos_bote).most_common(1)[0][0]
    sub_ganadora = Counter(votos_sub).most_common(1)[0][0]
    conf_prom = sum(confs) / len(confs)
    ms_prom = t_total / len(votos_bote)
    return bote_ganador, sub_ganadora, conf_prom, ms_prom


def main():
    parser = argparse.ArgumentParser(description="Demo BASUR-IA conectada a Arduino Uno")
    parser.add_argument("--port", type=str, default=None, help="Puerto COM del Arduino (ej. COM3)")
    parser.add_argument("--simular", action="store_true", help="Correr sin Arduino conectado")
    args = parser.parse_args()

    model_path = find_model()
    with open(MAPEO_PATH, "r", encoding="utf-8") as f:
        mapeo_botes = json.load(f)

    print(f"Cargando modelo: {model_path.name} ...")
    model = YOLO(str(model_path), task="classify")

    ser = None
    if not args.simular:
        port = args.port or auto_find_arduino_port()
        if port:
            try:
                print(f"Conectando a Arduino en {port} (115200 baud)...")
                ser = serial.Serial(port, 115200, timeout=0.05)
                time.sleep(2.0)  # Arduino Uno se reinicia al abrir el puerto serial
                print("Arduino conectado correctamente.")
            except Exception as e:
                print(f"[Aviso] No se pudo abrir {port}: {e}. Continuando en modo simulacion.")
                ser = None
        else:
            print("[Aviso] No se detecto ningun puerto COM. Continuando en modo simulacion.")

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("No se pudo abrir la webcam.")

    gamma = 1.25
    use_clahe = False
    exposure = -6.0
    ultimo_estado = "LISTO - Presiona [ESPACIO] o activa sensor IR"
    ultimo_bote = "Otros"

    print("\nControles:")
    print("  [ESPACIO / ENTER] : Clasificar (3 frames) y mover servos del Arduino")
    print("  [t]               : Probar movimiento de servos (TEST)")
    print("  [- / +]           : Brillo gamma | [e/E] Exposicion | [c] Anti-brillo | [q] Salir\n")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        h, w = frame.shape[:2]
        side = int(min(h, w) * 0.72)
        x1, y1 = (w - side) // 2, (h - side) // 2
        roi = apply_gamma(frame[y1 : y1 + side, x1 : x1 + side], gamma)
        if use_clahe:
            roi = apply_antiglare_clahe(roi)
        frame[y1 : y1 + side, x1 : x1 + side] = roi

        # Revisar si el Arduino envio 'OBJETO' (sensor IR) o 'DONE'
        disparar = False
        if ser is not None and ser.in_waiting > 0:
            line = ser.readline().decode("utf-8", errors="ignore").strip()
            if line == "OBJETO":
                print("[IR] Objeto detectado -> esperando 0.4s para estabilizar...")
                time.sleep(0.4)
                disparar = True
            elif line.startswith("DONE:"):
                ultimo_estado = f"LISTO (ultimo deposito OK: Bote {line.split(':')[1]})"
            elif line:
                print(f"[Arduino] {line}")

        color = COLORES_BOTE.get(ultimo_bote, (220, 220, 220))
        cv2.rectangle(frame, (x1, y1), (x1 + side, y1 + side), color, 3)
        cv2.rectangle(frame, (0, 0), (w, 85), (22, 22, 22), -1)
        modo_txt = f"ARDUINO: {ser.port}" if ser else "MODO SIMULACION"
        cv2.putText(frame, f"BASUR-IA | {modo_txt}", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2)
        cv2.putText(frame, ultimo_estado[:68], (12, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.56, color, 2)
        cv2.putText(frame, "[ESP] Clasificar  [t] Test servos  [-/+] Brillo  [c] AntiBrillo  [q] Salir", (12, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (220, 220, 220), 1)

        cv2.imshow("BASUR-IA - Demo con Arduino", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        elif key in (ord(" "), 13):  # Espacio o Enter
            disparar = True
        elif key == ord("t") and ser is not None:
            ser.write(b"T")
            ultimo_estado = "Ejecutando prueba de servos..."
        elif key in (ord("-"), ord("_")):
            gamma = min(3.0, gamma + 0.15)
        elif key in (ord("+"), ord("=")):
            gamma = max(0.3, gamma - 0.15)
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

        if disparar:
            bote, sub, conf, ms = classify_with_voting(cap, model, mapeo_botes, gamma, use_clahe)
            bote_id = BOTE_A_ID[bote]
            ultimo_bote = bote
            ultimo_estado = f"BOTE {bote_id}: {bote.upper()} ({sub}, {conf*100:.1f}%, {ms:.0f}ms)"
            print(f"[IA] {ultimo_estado}")
            log_classification(sub, bote, conf, ms)

            if ser is not None:
                ser.write(str(bote_id).encode("ascii"))

    if ser is not None:
        ser.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
