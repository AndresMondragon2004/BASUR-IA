"""
servidor.py — Dashboard Web + Motor IA (Etapa 1 OpenCV + Etapa 2 YOLO11s-cls)
Proyecto BASUR-IA

Uso:
  python app/servidor.py
  Luego abre en tu navegador: http://127.0.0.1:8000
"""

import csv
import json
import sys
import threading
import time
from collections import Counter, deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel
from ultralytics import YOLO

try:
    import serial
    import serial.tools.list_ports
except ImportError:
    serial = None

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
from detector_cabina import DetectorCabina

MODELOS_DIR = ROOT / "modelos"
MAPEO_PATH = ROOT / "datasets" / "04_procesado" / "mapeo_botes.json"
CSV_LOG_PATH = ROOT / "docs" / "registro_clasificaciones.csv"
REVISION_DIR = ROOT / "datasets" / "03_raw_propio" / "_pendientes_revision"
STATIC_DIR = ROOT / "app" / "static"

BOTE_A_ID = {
    "PET": 1,
    "Latas": 2,
    "Papel": 3,
    "Organica": 4,
    "Inorganica": 5,
    "Otros": 6,
}

# Gramos aprox. de CO2 evitados por residuo correctamente separado (estimacion educativa)
CO2_GRAMOS_POR_BOTE = {
    "PET": 82,
    "Latas": 170,
    "Papel": 40,
    "Organica": 25,
    "Inorganica": 0,
    "Otros": 0,
}

CONSEJOS_BOTE = {
    "PET": "¡Excelente! Aplastar y vaciar tu botella PET facilita su reciclaje.",
    "Latas": "¡Muy bien! El aluminio es 100% reciclable infinitas veces.",
    "Papel": "Recuerda: solo papel y cartón secos y limpios van aquí.",
    "Organica": "¡Genial! Estos residuos pueden convertirse en composta.",
    "Inorganica": "Residuo no reciclable o sanitario. ¡Gracias por no contaminar el reciclaje!",
    "Otros": "Enviado a respaldo/revisión por baja confianza o residuo especial (e-waste/aerosol).",
}


def find_model() -> Path:
    for name in ("best.pt", "best.onnx"):
        p = MODELOS_DIR / name
        if p.exists():
            return p
    raise FileNotFoundError(f"No encontre best.pt ni best.onnx en {MODELOS_DIR}")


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


class BasurIAEngine:
    def __init__(self):
        self.lock = threading.Lock()
        self.running = True
        self.detector = DetectorCabina(min_area_ratio=0.015, diff_thresh=26)

        with open(MAPEO_PATH, "r", encoding="utf-8") as f:
            self.mapeo_botes = json.load(f)

        model_path = find_model()
        print(f"[IA] Cargando modelo {model_path.name} ...")
        self.model = YOLO(str(model_path), task="classify")

        # Ajustes de camara y modelo
        self.gamma = 1.25
        self.use_clahe = False
        self.umbral = 0.65

        # Estado en vivo
        self.latest_frame_jpeg: bytes | None = None
        self.latest_roi: np.ndarray | None = None
        self.cabina_estado = "SIN_CALIBRAR"
        self.num_objetos = 0

        # Estadisticas
        self.conteo_botes = {k: 0 for k in BOTE_A_ID.keys()}
        self.co2_gramos = 0
        self.historial = deque(maxlen=12)
        self.ultima_clasificacion = None
        self.arduino_port = None
        self.ser = None

        self._load_existing_csv()
        self._try_connect_arduino()

        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            print("[Aviso] No se pudo abrir la webcam (indice 0).")

        self.thread = threading.Thread(target=self._camera_loop, daemon=True)
        self.thread.start()

    def _load_existing_csv(self):
        if not CSV_LOG_PATH.exists():
            return
        try:
            with open(CSV_LOG_PATH, "r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    bote = row.get("bote", "")
                    if bote in self.conteo_botes:
                        self.conteo_botes[bote] += 1
                        self.co2_gramos += CO2_GRAMOS_POR_BOTE.get(bote, 0)
        except Exception:
            pass

    def _try_connect_arduino(self):
        if serial is None:
            return
        ports = list(serial.tools.list_ports.comports())
        for p in ports:
            desc = (p.description or "").lower()
            if any(k in desc for k in ("arduino", "ch340", "cp210", "usb serial")):
                try:
                    self.ser = serial.Serial(p.device, 115200, timeout=0.05)
                    time.sleep(1.5)
                    self.arduino_port = p.device
                    print(f"[Arduino] Conectado en {p.device}")
                    return
                except Exception:
                    self.ser = None

    def _camera_loop(self):
        while self.running:
            if not self.cap or not self.cap.isOpened():
                time.sleep(0.2)
                continue
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.05)
                continue

            h, w = frame.shape[:2]
            side = int(min(h, w) * 0.78)
            x1, y1 = (w - side) // 2, (h - side) // 2
            roi = apply_gamma(frame[y1 : y1 + side, x1 : x1 + side], self.gamma)
            if self.use_clahe:
                roi = apply_antiglare_clahe(roi)

            res_cab = self.detector.analizar(roi)
            frame_vis = frame.copy()
            frame_vis[y1 : y1 + side, x1 : x1 + side] = roi

            # Dibujar estado de cabina y cajas detectadas
            if res_cab.estado == "VACIO":
                border_color = (140, 140, 140)
            elif res_cab.estado == "UN_OBJETO":
                border_color = (60, 210, 90)
                bx, by, bw, bh = res_cab.boxes[0]
                cv2.rectangle(frame_vis, (x1 + bx, y1 + by), (x1 + bx + bw, y1 + by + bh), (60, 230, 90), 2)
            elif res_cab.estado == "MULTIPLES":
                border_color = (50, 70, 240)
                for bx, by, bw, bh in res_cab.boxes:
                    cv2.rectangle(frame_vis, (x1 + bx, y1 + by), (x1 + bx + bw, y1 + by + bh), (50, 70, 240), 2)
            else:
                border_color = (240, 180, 40)

            cv2.rectangle(frame_vis, (x1, y1), (x1 + side, y1 + side), border_color, 3)

            ok_enc, buf = cv2.imencode(".jpg", frame_vis, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if ok_enc:
                with self.lock:
                    self.latest_frame_jpeg = buf.tobytes()
                    self.latest_roi = roi
                    self.cabina_estado = res_cab.estado
                    self.num_objetos = res_cab.num_objetos

            time.sleep(0.03)

    def calibrar_fondo(self) -> dict:
        with self.lock:
            roi = None if self.latest_roi is None else self.latest_roi.copy()
        if roi is None:
            return {"ok": False, "mensaje": "Sin imagen de cámara todavía."}
        self.detector.calibrar(roi)
        return {"ok": True, "mensaje": "Fondo vacío calibrado correctamente."}

    def reset_calibracion(self) -> dict:
        self.detector.reset()
        return {"ok": True, "mensaje": "Calibración limpiada (modo recuadro completo)."}

    def clasificar_ahora(self) -> dict:
        votos_bote, votos_sub, confs = [], [], []
        t_total = 0.0
        ultimo_crop = None

        for _ in range(3):
            with self.lock:
                roi = None if self.latest_roi is None else self.latest_roi.copy()
            if roi is None:
                return {"ok": False, "mensaje": "Cámara no disponible."}

            res_cab = self.detector.analizar(roi)
            if res_cab.estado == "VACIO":
                return {"ok": False, "estado_cabina": "VACIO", "mensaje": "Cabina vacía: coloca un residuo primero."}
            if res_cab.estado == "MULTIPLES":
                return {
                    "ok": False,
                    "estado_cabina": "MULTIPLES",
                    "mensaje": f"Se detectaron {res_cab.num_objetos} objetos a la vez. Coloca solo 1 residuo.",
                }

            crop = res_cab.crop
            ultimo_crop = crop
            t0 = time.perf_counter()
            pred = self.model.predict(crop, imgsz=224, verbose=False)[0]
            t_total += (time.perf_counter() - t0) * 1000.0

            idx = int(pred.probs.top1)
            conf = float(pred.probs.top1conf)
            sub = pred.names[idx]
            bote = "Otros" if conf < self.umbral else self.mapeo_botes.get(sub, "Otros")

            votos_bote.append(bote)
            votos_sub.append(sub)
            confs.append(conf)
            time.sleep(0.05)

        bote_ganador = Counter(votos_bote).most_common(1)[0][0]
        sub_ganadora = Counter(votos_sub).most_common(1)[0][0]
        conf_prom = sum(confs) / len(confs)
        ms_prom = t_total / len(votos_bote)
        baja_conf = conf_prom < self.umbral

        # Human-in-the-Loop: guardar foto dudosa para revision y futuro reentrenamiento
        guardada_revision = False
        if baja_conf and ultimo_crop is not None:
            REVISION_DIR.mkdir(parents=True, exist_ok=True)
            fname = REVISION_DIR / f"rev_{int(time.time())}_{sub_ganadora}_{int(conf_prom*100)}.jpg"
            cv2.imwrite(str(fname), ultimo_crop)
            guardada_revision = True

        # Actualizar estadisticas y CSV
        self.conteo_botes[bote_ganador] += 1
        self.co2_gramos += CO2_GRAMOS_POR_BOTE.get(bote_ganador, 0)
        self._log_csv(sub_ganadora, bote_ganador, conf_prom, ms_prom)

        # Enviar al Arduino si esta conectado
        if self.ser is not None:
            try:
                self.ser.write(str(BOTE_A_ID[bote_ganador]).encode("ascii"))
            except Exception:
                pass

        registro = {
            "hora": datetime.now().strftime("%H:%M:%S"),
            "bote": bote_ganador,
            "bote_id": BOTE_A_ID[bote_ganador],
            "subclase": sub_ganadora,
            "confianza": round(conf_prom * 100, 1),
            "ms": round(ms_prom, 1),
            "baja_confianza": baja_conf,
            "guardada_revision": guardada_revision,
            "consejo": CONSEJOS_BOTE.get(bote_ganador, ""),
            "uso_autorecorte": self.detector.bg_lab is not None,
        }
        self.ultima_clasificacion = registro
        self.historial.appendleft(registro)
        return {"ok": True, "resultado": registro}

    def _log_csv(self, subclase: str, bote: str, conf: float, ms: float):
        CSV_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        is_new = not CSV_LOG_PATH.exists()
        with open(CSV_LOG_PATH, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if is_new:
                w.writerow(["timestamp", "subclase", "bote", "confianza", "ms"])
            w.writerow([datetime.now().isoformat(timespec="seconds"), subclase, bote, f"{conf:.4f}", f"{ms:.1f}"])


app = FastAPI(title="BASUR-IA Dashboard")
engine: BasurIAEngine | None = None


class AjustesPayload(BaseModel):
    gamma: float | None = None
    use_clahe: bool | None = None
    umbral: float | None = None


@app.on_event("startup")
def on_startup():
    global engine
    engine = BasurIAEngine()


@app.get("/")
def home():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/video_feed")
def video_feed():
    def gen():
        while True:
            if engine is not None and engine.latest_frame_jpeg is not None:
                with engine.lock:
                    jpg = engine.latest_frame_jpeg
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            time.sleep(0.04)

    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/estado")
def api_estado():
    return JSONResponse({
        "cabina_estado": engine.cabina_estado,
        "num_objetos": engine.num_objetos,
        "calibrado": engine.detector.bg_lab is not None,
        "arduino_port": engine.arduino_port,
        "conteo_botes": engine.conteo_botes,
        "total_objetos": sum(engine.conteo_botes.values()),
        "co2_gramos": engine.co2_gramos,
        "ultima": engine.ultima_clasificacion,
        "historial": list(engine.historial),
        "ajustes": {
            "gamma": engine.gamma,
            "use_clahe": engine.use_clahe,
            "umbral": engine.umbral,
        },
    })


@app.post("/api/calibrar")
def api_calibrar():
    return JSONResponse(engine.calibrar_fondo())


@app.post("/api/reset_calibracion")
def api_reset_calibracion():
    return JSONResponse(engine.reset_calibracion())


@app.post("/api/clasificar")
def api_clasificar():
    return JSONResponse(engine.clasificar_ahora())


@app.post("/api/ajustes")
def api_ajustes(payload: AjustesPayload):
    if payload.gamma is not None:
        engine.gamma = max(0.3, min(3.0, payload.gamma))
    if payload.use_clahe is not None:
        engine.use_clahe = payload.use_clahe
    if payload.umbral is not None:
        engine.umbral = max(0.3, min(0.95, payload.umbral))
    return JSONResponse({"ok": True, "gamma": engine.gamma, "use_clahe": engine.use_clahe, "umbral": engine.umbral})


if __name__ == "__main__":
    print("=== Iniciando Dashboard BASUR-IA en http://127.0.0.1:8000 ===")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")
